"""Score untouched validation images; resolution bands defined on reviewed GT only."""
import csv
from pathlib import Path
from predict import read_model,probability,predict
from experiment import ROOT, ART, RUN, n, cv2, np, c, torch
from geometry import profile,sections,skeleton
PREV=ROOT/'artifacts/d_fusion5_20261217/validation'
OLD=ROOT/'runs/d_fusion5_20261217/gated'
PRIMARY='thin_115_s20261217'


def write_table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a,b):
    return float(a/b) if b else None


def labels(folder,fm):
    return np.stack([cv2.imread(str(folder/(fid+'.png')),0) for fid in fm])


def stats(pred,y,names,prof):
    general=c.metrics(pred,y)
    res=dict(miou=general['miou'],line=general['iou'][0],net=general['iou'][1],pit=general['iou'][2],
             precision=general['precision'][0],recall=general['recall'][0],dice=general['dice'][0])
    rows=[]
    errors=[]
    for k,(label,gt,values) in enumerate(zip(pred==1,y==1,prof)):
        sk,points,normal,widths=values
        xy=tuple(points.T[::-1])
        covered=label[xy]
        near=cv2.dilate(label.astype('uint8'),np.ones((3,3),np.uint8))[xy]>0
        estimated=sections(label,points,normal)
        matched=np.isfinite(estimated)
        errors.extend((estimated[matched]-widths[matched]).tolist())
        skpr=skeleton(label)
        narrow=widths<3
        zone=np.zeros_like(gt,dtype=np.uint8)
        zone[xy]=narrow.astype('uint8')
        zone=cv2.dilate(zone,np.ones((9,9),np.uint8))>0
        rows.append(dict(image=names[k],line_gt=int(gt.sum()),pred=int(label.sum()),inter=int((gt&label).sum()),
                         union=int((gt|label).sum()),gt_skel=int(sk.sum()),hit_skel=int((label&sk).sum()),
                         pred_skel=int(skpr.sum()),good_skel=int((skpr&gt).sum()),
                         narrow=int(narrow.sum()),hit=int((covered&narrow).sum()),near1=int((near&narrow).sum()),
                         zone_inter=int((zone&gt&label).sum()),zone_union=int((zone&(gt|label)).sum()),
                         regular=int((~narrow).sum()),hit_regular=int((~narrow&covered).sum()),
                         sections=len(points),paired=int(matched.sum()),
                         abs_error_sum=float(abs(estimated[matched]-widths[matched]).sum())))
    total=lambda key:sum(r[key] for r in rows)
    tprec=ratio(total('good_skel'),total('pred_skel')) or 0
    trec=ratio(total('hit_skel'),total('gt_skel')) or 0
    per=[r['hit']/r['narrow'] for r in rows if r['narrow']]
    res.update(cldice=ratio(2*tprec*trec,tprec+trec),thin_recall=ratio(total('hit'),total('narrow')),
               thin_macro=float(np.mean(per)),thin_near1=ratio(total('near1'),total('narrow')),
               thin_local_iou=ratio(total('zone_inter'),total('zone_union')),
               normal_recall=ratio(total('hit_regular'),total('regular')),
               paired_fraction=ratio(total('paired'),total('sections')),
               paired=total('paired'),width_mae=float(np.mean(np.abs(errors))),
               bias=float(np.mean(errors)),p90=float(np.percentile(np.abs(errors),90)),
               thin_points=total('narrow'),thin_images=len(per),all_points=total('sections'),
               fp=total('pred')-total('inter'),fn=total('line_gt')-total('inter'))
    return res,rows


def analyze():
    c.seed()
    x,y,info=c.dataset('val')
    fm=c.read(PREV/'frame_map.json')
    names=list(fm.values())
    assert names==[a['image'] for a in info]
    assert np.array_equal(y,labels(PREV/'gated/val_batch/gt',fm))
    prof=[profile(im==1) for im in y]
    models={}
    frames=[]
    raw={}
    out=ART/'predictions'
    out.mkdir(exist_ok=True,parents=True)
    def add(k,pred):
        assert pred.shape==y.shape and pred.dtype==np.uint8 and pred.max()<=3
        res,details=stats(pred,y,names,prof)
        models[k]=res
        frames.extend(dict(model=k,**r) for r in details)
        raw[k]=details
        np.save(out/(k+'.npy'),pred,allow_pickle=False)
        print(k,*[round(res[f],4) for f in ['miou','line','precision','thin_recall','thin_local_iou','cldice','width_mae']],flush=True)
    for k in ['blackhat','five','gated','gated_yolo']:
        add(k,labels(PREV/k/'val_batch/labels',fm))
    # YOLO mask for offline paired comparison is fixed, from the identical 20 frames.
    yolo=np.load(out/'gated_yolo.npy')==3
    def merged(pred):
        return np.where(yolo,3,np.where(pred==3,0,pred)).astype('uint8')
    sizes=[]
    train_images={}
    for folder in sorted(RUN.glob('*_s*')):
        if not (folder/'last.pt').is_file():
            raise FileNotFoundError(f'Incomplete training {folder}')
        key=folder.name
        records=c.read(folder/'manifest.json')
        assert records['val']==info
        tr=records['train']
        train_images[key]=set(it['image'] for it in tr)
        masks=[]
        for it in tr:
            path=c.DATA/'masks/train'/Path(it['image']).with_suffix('.png')
            assert c.sha(path)==it['mask_sha256']
            masks.append(cv2.imread(str(path),0))
        m=np.stack(masks)
        counter=np.stack([(m==i).sum((1,2)) for i in [1,2,3]],axis=1)
        best=c.read(folder/'best.json')
        cfg=c.read(folder/'config.json')
        history=c.read(folder/'history.json')
        sizes.append(dict(name=key,n=len(m),counts=(counter>0).sum(0).tolist(),negatives=int((counter.sum(1)==0).sum()),
                          pixels=counter.sum(0).tolist(),biggest_pit_share=float(counter[:,2].max()/counter[:,2].sum()),
                          seed=cfg['seed'],params=cfg['params'],best_epoch=best['epoch'],steps=history[-1]['steps'],
                          last5_miou=float(np.mean([h['miou'] for h in history[-5:]])),last5_line=float(np.mean([h['iou'][0] for h in history[-5:]])),
                          sha256=c.sha(folder/'best.pt')))
        add(key,np.load(folder/'val.npy',allow_pickle=False))
        add(key+'_last',np.load(folder/'last_val.npy',allow_pickle=False))
        assert abs(models[key]['miou']-best['miou'])<1e-10
    assert train_images['thin_29_s20261217']<train_images['thin_58_s20261217']<train_images[PRIMARY]
    assert train_images[PRIMARY]==train_images['control_115_s20261218']==train_images['thin_115_s20261218']
    base_keys=['gated',PRIMARY,'control_115_s20261218','thin_115_s20261218']
    for key in base_keys+[k+'_last' for k in base_keys]:
        base=key.removesuffix('_last')
        w=(OLD if base=='gated' else RUN/base)/('last.pt' if base!=key else 'best.pt')
        net,cfg,epoch=read_model(w)
        for mirror in [False,True]:
            scores=np.concatenate([probability(net,cfg,x[j:j+4],mirror) for j in range(0,len(x),4)])
            p=scores.argmax(1).astype('uint8')
            name=key+('_flip4' if mirror else '')
            if mirror or key=='gated_last':
                add(name,p)
            else:
                if not np.array_equal(p,np.load(out/(key+'.npy'))):
                    raise ValueError(f'Reload differs: {key}')
            if key!='gated' or mirror:
                add(name+'_yolo',merged(p))
        del net
    c.write(ART/'scores.json',models)
    c.write(ART/'subsets.json',sizes)
    c.write(ART/'frame_map.json',fm)
    write_table(ART/'scores.csv',[dict(model=k,**m) for k,m in models.items()])
    write_table(ART/'by_image.csv',frames)
    same=[]
    for ref,new in [('gated',PRIMARY),('gated',PRIMARY+'_flip4'),('gated_flip4',PRIMARY+'_flip4'),
                    ('control_115_s20261218','thin_115_s20261218'),
                    ('gated_last_flip4',PRIMARY+'_last_flip4'),
                    ('control_115_s20261218_last_flip4','thin_115_s20261218_last_flip4')]:
        def diffs(k):
            p=np.load(out/(k+'.npy'))
            return np.concatenate([sections(im==1,xy,normal)-width for im,(_,xy,normal,width) in zip(p,prof)])
        a,b=diffs(ref),diffs(new)
        valid=np.isfinite(a)&np.isfinite(b)
        same.append(dict(ref=ref,new=new,total=len(a),both=int(valid.sum()),
                         old_mae=float(abs(a[valid]).mean()),new_mae=float(abs(b[valid]).mean())))
    write_table(ART/'common_width.csv',same)
    pairs=[]
    for ref,new in [('gated',PRIMARY),('control_115_s20261218','thin_115_s20261218'),
                    ('gated',PRIMARY+'_flip4'),('gated_flip4',PRIMARY+'_flip4'),
                    ('control_115_s20261218_flip4','thin_115_s20261218_flip4')]:
        for num,den in [('hit','narrow'),('inter','union'),('zone_inter','zone_union')]:
            def rate(key,omit):
                sub=[r for j,r in enumerate(raw[key]) if j!=omit]
                return sum(r[num] for r in sub)/sum(r[den] for r in sub)
            diffs=[100*(rate(new,j)-rate(ref,j)) for j in range(20)]
            pairs.append(dict(ref=ref,model=new,metric=num,delta_pp=100*(rate(new,-1)-rate(ref,-1)),
                             min_loo=min(diffs),max_loo=max(diffs),loo_positive=sum(v>0 for v in diffs)))
    write_table(ART/'paired.csv',pairs)


if __name__=='__main__':
    analyze()
