"""Replay checkpoints on exactly the same 20 images and independently check exported masks."""
from network import *
from infer import export,load_pred,pred_labelmap
import csv, shutil, subprocess, re

def per_image_matrix(z,g):
    assert z.shape==g.shape and z.dtype==np.uint8 and z.max()<=3
    return np.stack([np.bincount((x*4+y).ravel(),minlength=16).reshape(4,4) for x,y in zip(g,z)])

def leave_one_out(m):
    rest=m.sum(0)-m
    tp=rest.diagonal(axis1=1,axis2=2)[:,1:]
    union=rest.sum(1)[:,1:]+rest.sum(2)[:,1:]-tp
    assert np.all(union>0)
    return (tp/union).mean(1)

def evaluate(dest,previous,keys):
    c.seed()
    x,y,info=c.dataset('val')
    frame_map=c.read(c.REF/'clean/val_batch/frame_map.json')
    ids=list(frame_map)
    assert [p['image'] for p in info]==list(frame_map.values())
    old_art=ROOT/'artifacts/d_repro_20261217/validation'
    with np.load(old_art/'maps.npz') as f:
        assert np.array_equal(f['gt'],y)
        preds={'rgb':f['segformer'],'hybrid':f['hybrid']}
    assert c.metrics(preds['rgb'],y)['cm']==c.read(BASE/'best.json')['cm']
    assert c.read(BASE/'manifest.json')['val']==info
    logs={'rgb':c.read(BASE/'history.json')}
    if previous is not None:
        assert c.read(previous/'manifest.json')['images']==info
        assert c.read(previous/'runs/edge_dark/manifest.json')==c.read(BASE/'manifest.json')
        with np.load(previous/'matched.npz') as f:preds['enhanced']=f['segformer_matched']
        assert c.metrics(preds['enhanced'],y)['cm']==c.read(previous/'runs/edge_dark/best.json')['cm']
        logs['enhanced']=c.read(previous/'runs/edge_dark/history.json')
        with np.load(previous/'fixed.npz') as f:
            assert np.array_equal(f['gt'],y)
            mix=preds['rgb'].copy()
            mix[mix==3]=0
            mix[f['yolo_edge_dark']==3]=3
            assert c.metrics(mix,y)['cm']==c.read(previous/'metrics.json')['hybrid_yolo_edge_dark']['cm']
            preds['hybrid_enhanced']=mix
    dest.mkdir(parents=True,exist_ok=False)
    c.write(dest/'frame_map.json',frame_map)
    probe={}
    checks={}
    # Optional reference for the fixed, two-model inference rule.
    if previous is not None:
        from potholes import DEFAULT_YOLO,detector,detect,combine
        assert c.sha(DEFAULT_YOLO)==c.read(previous/'manifest.json')['yolo']
        prior=detect(detector(DEFAULT_YOLO),x)
        with np.load(previous/'fixed.npz') as f:assert np.array_equal(prior[0],f['yolo_edge_dark'])
    def dump_batch(model_key,z,q,cfg,ck,epoch,yolo=None):
        batch=dest/model_key/'val_batch'
        (batch/'frames').mkdir(parents=True)
        (batch/'gt').mkdir()
        c.write(batch/'frame_map.json',frame_map)
        paths=[]
        for fid,name in frame_map.items():
            path=batch/'frames'/(fid+'.jpg')
            shutil.copyfile(c.DATA/'images/val'/name,path)
            shutil.copyfile(c.DATA/'masks/val'/Path(name).with_suffix('.png'),batch/'gt'/(fid+'.png'))
            paths.append(path)
        export(batch,paths,ids,z,q,cfg,ck,epoch,yolo)
        restored=np.stack([pred_labelmap(batch,f,512,512) for f in load_pred(batch)['frames']])
        assert np.array_equal(restored,z)
        md=batch.parent/'iou_table.md'
        subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'src/vision/eval_iou.py'),'--batch',str(batch),
                        '--gt',str(batch/'gt'),'--classes','0,1,2','--out',str(md)],check=True)
        project_miou=float(re.search(r'mIoU = ([\d.]+)',md.read_text('utf8')).group(1))
        assert abs(project_miou-c.metrics(z,y)['miou'])<.000051
        checks[model_key]=dict(sha256=c.sha(ck),epoch=epoch,model_input=cfg['channels'],parameters=cfg['parameters'],
                         yolo_sha256=c.sha(yolo) if yolo else None,project_miou=project_miou,export_pixel_mismatches=int((restored!=z).sum()))
    for key in keys:
        root=RUN/key
        ck=root/'best.pt'
        model,cfg,epoch=load_checkpoint(ck)
        assert c.read(root/'manifest.json')==c.read(BASE/'manifest.json')
        log=c.read(root/'history.json')
        assert len(log)==cfg['epochs'] and epoch==max(log,key=lambda r:r['miou'])['epoch']
        logs[key]=log
        feat=extract(x,cfg['mode'])
        prob=infer(model,feat,cfg['stats'])
        z=prob.argmax(1).astype('uint8')
        m=c.metrics(z,y)
        assert m['cm']==c.read(root/'best.json')['cm']
        preds[key]=z
        print('reload OK',key,epoch,round(m['miou'],6),flush=True)
        if cfg['mode'] in ('five','gated'):
            for label,pos in [('no_edge',(0,)),('no_blackhat',(1,)),('no_aux',(0,1))]:
                changed=infer(model,feat,cfg['stats'],pos).argmax(1).astype('uint8')
                result=c.metrics(changed,y)
                probe[key+'_'+label]=dict(**result,changed_pixels=int((z!=changed).sum()),delta_pp=(result['miou']-m['miou'])*100)
                print(key,label,'changed pixels',int((z!=changed).sum()),'mIoU',round(result['miou'],5),flush=True)
        q=prob.max(1)
        dump_batch(key,z,q,cfg,ck,epoch)
        if previous is not None and key in ('five','gated'):
            combined,mixed_conf=combine(z,q,prior)
            preds[key+'_yolo']=combined
            dump_batch(key+'_yolo',combined,mixed_conf,cfg,ck,epoch,DEFAULT_YOLO)
        del model,prob
    metrics={}
    base=c.metrics(preds['rgb'],y)
    base_loo=leave_one_out(per_image_matrix(preds['rgb'],y))
    detail=[]
    for key,p in preds.items():
        m=c.metrics(p,y)
        if key in logs:
            history=logs[key]
            m.update(epoch=max(history,key=lambda t:t['miou'])['epoch'],last=history[-1]['miou'],
                     tail5=float(np.mean([e['miou'] for e in history[-5:]])))
        cm=per_image_matrix(p,y)
        delta=100*(leave_one_out(cm)-base_loo)
        m.update(delta_vs_rgb=100*(m['miou']-base['miou']),loo_min=float(delta.min()),loo_max=float(delta.max()))
        metrics[key]=m
        for i,(fid,name) in enumerate(frame_map.items()):
            for j,cat in enumerate(['线裂','网裂','坑槽'],1):
                t=int(cm[i,j,j]);fp=int(cm[i,:,j].sum())-t;fn=int(cm[i,j,:].sum())-t
                detail.append([fid,name,key,cat,t,fp,fn,t/(t+fp+fn) if t+fp+fn else ''])
        print(key,'IoU',np.round(m['iou'],4),'mean',round(m['miou'],5),'vs RGB pp',np.round([m['delta_vs_rgb'],delta.min(),delta.max()],3),flush=True)
    with (dest/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('模型,最佳轮,线裂IoU,网裂IoU,坑槽IoU,三类mIoU,比RGB提升百分点,逐张剔除最小提升,逐张剔除最大提升,末轮mIoU,末五轮平均mIoU,线裂Dice,网裂Dice,坑槽Dice,线裂精确率,网裂精确率,坑槽精确率,线裂召回率,网裂召回率,坑槽召回率'.split(','))
        for k,m in metrics.items():wr.writerow([k,m.get('epoch',''),*m['iou'],m['miou'],m['delta_vs_rgb'],m['loo_min'],m['loo_max'],m.get('last',''),m.get('tail5',''),*m['dice'],*m['precision'],*m['recall']])
    with (dest/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['帧','文件','模型','类别','TP','FP','FN','IoU']);wr.writerows(detail)
    c.write(dest/'metrics.json',metrics)
    assert set(keys)<=set(checks) and set(checks)<=set(metrics)
    c.write(dest/'checks.json',checks)
    c.write(dest/'ablation.json',probe)
    c.write(dest/'histories.json',logs)
    np.savez_compressed(dest/'maps.npz',gt=y,**preds)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ART/'validation')
    ap.add_argument('--previous',type=Path,help='Optional D_preprocess experiment directory')
    ap.add_argument('--keys',nargs='+',default=['five','gated','edge','blackhat'])
    opt=ap.parse_args()
    evaluate(opt.out,opt.previous,opt.keys)
