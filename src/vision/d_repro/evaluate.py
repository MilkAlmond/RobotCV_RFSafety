"""Validate by reloading saved checkpoints, then round-trip the project format."""
import argparse, csv, shutil, subprocess, re
from common import *
from predict import MODELS,ref_maps,export,combine,ct_infer,make_ct
from eval_iou import load_pred,pred_labelmap

def evaluate(dest):
    seed()
    mapping=read(REF/'clean/val_batch/frame_map.json')
    ids=list(mapping)
    x,y,manifest=dataset('val')
    dest.mkdir(exist_ok=False,parents=True)
    scores={}
    results={}
    for baseline in ['clean','flip']:
        folder=REF/baseline/'val_batch'
        assert read(folder/'frame_map.json')==mapping
        for i,(fid,name) in enumerate(mapping.items()):
            assert sha(folder/'frames'/f'{fid}.jpg')==manifest[i]['sha256']
            assert np.array_equal(cv2.imread(str(folder/'gt'/f'{fid}.png'),0),y[i])
        prior=ref_maps(folder,ids)
        if baseline=='clean':yolo=prior
        results[baseline]=prior[0]
        scores[baseline]=metrics(prior[0],y)
        assert np.allclose(scores[baseline]['iou'],read(REF/baseline/'eval.json')['ious'])
    outputs={}
    for key in ['segformer_ce','segformer','ct']:
        folder=RUN/key
        assert read(folder/'manifest.json')['val']==manifest
        assert read(folder/'history.json')[-1]['epoch']==read(folder/'config.json')['epochs']
        weight=folder/'best.pt'
        if key=='ct':
            ct=ct_infer(make_ct(weight),x)
            outputs[key]=combine(key,ct=ct)
        else:
            prob=seg_infer(make_seg(weight),x)
            outputs[key]=combine(key,prob)
        expected=read(folder/'best.json')
        m=metrics(outputs[key][0],y,key=='ct')
        assert m['cm']==expected['cm'],(key,m,expected)
        print(key,'reloaded and reproduced',m['iou'],flush=True)
    outputs['dual']=combine('dual',prob,ct)
    outputs['hybrid']=combine('hybrid',prob,prior=yolo)
    for mode,(pred,confidence) in outputs.items():
        batch=dest/mode/'val_batch'
        (batch/'frames').mkdir(parents=True)
        (batch/'gt').mkdir()
        write(batch/'frame_map.json',mapping)
        paths=[]
        for fid,name in mapping.items():
            path=batch/'frames'/f'{fid}.jpg'
            shutil.copyfile(DATA/'images/val'/name,path)
            shutil.copyfile(DATA/'masks/val'/Path(name).with_suffix('.png'),batch/'gt'/f'{fid}.png')
            paths.append(path)
        export(batch,ids,paths,mode,pred,confidence)
        frames=load_pred(batch)['frames']
        restored=np.stack([pred_labelmap(batch,f,512,512) for f in frames])
        assert np.array_equal(pred,restored)
        results[mode]=pred
        scores[mode]=metrics(pred,y,mode=='ct')
        if mode in ['segformer','segformer_ce','ct']:
            scores[mode].update(epoch=read(RUN/mode/'best.json')['epoch'],sha256=sha(RUN/mode/'best.pt'))
        write(batch.parent/'eval.json',scores[mode])
        md=batch.parent/'iou_table.md'
        subprocess.run([sys.executable,'-X','utf8',str(ROOT/'src/vision/eval_iou.py'),'--batch',str(batch),
                        '--gt',str(batch/'gt'),'--classes','0' if mode=='ct' else '0,1,2','--out',str(md)],check=True)
        got=float(re.search(r'mIoU = ([\d.]+)',md.read_text('utf8')).group(1))
        assert abs(got-scores[mode]['miou'])<=.000051
    write(dest/'metrics.json',scores)
    np.savez_compressed(dest/'maps.npz',gt=y,**results)
    with (dest/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f)
        wr.writerow(['model','best_epoch','line_IoU','net_IoU','pothole_IoU','3_class_mIoU','line_Dice','net_Dice','pothole_Dice'])
        for k,m in scores.items():
            extra=['',''] if k=='ct' else []
            wr.writerow([k,m.get('epoch',''),*m['iou'],*extra,'' if k=='ct' else m['miou'],*m['dice'],*extra])
    with (dest/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f)
        wr.writerow(['frame','image','model','class','gt_pixels','pred_pixels','TP','FP','FN','IoU'])
        for i,(fid,name) in enumerate(mapping.items()):
            for key,labels in results.items():
                for c in range(1,2 if key=='ct' else 4):
                    a,b=labels[i]==c,y[i]==c
                    tp,fp,fn=[int(z.sum()) for z in [a&b,a&~b,~a&b]]
                    wr.writerow([fid,name,key,CLASSES[c],tp+fn,tp+fp,tp,fp,fn,tp/(tp+fp+fn) if tp+fp+fn else ''])
    for k,m in scores.items():print(k,np.round(m['iou'],5),round(m['miou'],5))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ART/'validation')
    evaluate(ap.parse_args().out)
