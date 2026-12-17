"""Replay deployment paths on a fresh copy of the validation batch, and original-size demo frames."""
from pathlib import Path
import sys,subprocess,shutil,tempfile,time
from predict import predict,probability,read_model,prepare,undo
from measure import PREV,PRIMARY,OLD,labels
from experiment import ART,RUN,ROOT,torch,cv2,np,c,DEVICE

YOLO=ROOT/'runs/d_seg_20261217/clean/weights/best.pt'


def test():
    c.seed()
    fm=c.read(ART/'frame_map.json')
    base=PREV/'gated/val_batch'
    output={}
    def call(script,*args):
        ret=subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/script),*map(str,args)],
                           cwd=ROOT,encoding='utf8',capture_output=True)
        if ret.returncode!=0:
            raise RuntimeError(ret.stderr+' '+ret.stdout)
        return ret.stdout
    with tempfile.TemporaryDirectory(dir=ART) as tmp:
        demo=Path(tmp)/'demo'
        call('tools/make_demo.py','--out',demo)
        fresh=Path(tmp)/'fresh'
        shutil.copytree(demo/'frames',fresh/'frames')
        shutil.copyfile(demo/'frames_meta.csv',fresh/'frames_meta.csv')
        predict(fresh,RUN/PRIMARY/'best.pt')
        shapes=[cv2.imread(str(fresh/'labels'/(fr['frame_id']+'.png')),0).shape for fr in c.read(fresh/'pred.json')['frames']]
        assert shapes==[(160,200)]*3
        output['demo_shapes']=shapes
        for h,w in [(512,512),(160,200),(641,359),(480,853)]:
            im=np.zeros((h,w,3),np.uint8)
            im[h//4:3*h//4,w//4:3*w//4]=255
            a,t=prepare(im)
            back,_=undo((a[:,:,0]>127).astype('uint8'),a[:,:,0],t)
            assert np.sum((im[:,:,0]>0)&(back>0))/np.sum((im[:,:,0]>0)|(back>0))>.98
        for key,stem,name in [(PRIMARY,'best','validation'),('thin_115_s20261218','last','validation_last18')]:
            target=ART/name
            if target.exists() and set(p.name for p in target.iterdir())!={'frames'}:
                target=Path(tmp)/name
            if not target.exists():
                shutil.copytree(base/'frames',target/'frames')
            else:
                for f in (base/'frames').iterdir():
                    assert c.sha(f)==c.sha(target/'frames'/f.name)
            t=time.perf_counter()
            predict(target,RUN/key/(stem+'.pt'),True,YOLO)
            elapsed=time.perf_counter()-t
            result=labels(target/'labels',fm)
            ref=key+('_last' if stem=='last' else '')+'_flip4_yolo'
            reference=np.load(ART/'predictions'/(ref+'.npy'),allow_pickle=False)
            diff=int(np.sum(result!=reference))
            if diff:
                raise ValueError(f'{ref} changed {diff} pixels')
            call('src/vision/eval_iou.py','--batch',target,'--gt',base/'gt','--out',ART/(name+'_iou.md'))
            call('src/calib/quantify.py','--batch',target,'--out',Path(tmp)/'quant.json')
            inst=c.read(Path(tmp)/'quant.json')['instances']
            objs=[obj for f in c.read(target/'pred.json')['frames'] for obj in f['predictions']]
            assert {i['inst_id'] for i in inst}=={p['inst_id'] for p in objs}
            assert all(round(obj['conf'],3)==obj['conf'] for obj in objs)
            diag=c.read(target/'width_px.json')['instances']
            assert all(not row['physical_valid'] for row in diag)
            output[ref]=dict(frames=len(result),changed_pixels=diff,components=len(objs),
                             line_components=len(diag),unflagged=sum(not v['flags'] for v in diag),
                             seconds_with_model_loading=elapsed,physical_valid=False)
    c.write(ART/'verification.json',output)
    print(output,flush=True)


def latency():
    import potholes
    potholes.ART=ART
    c.seed()
    x,_,_=c.dataset('val')
    report={}
    for name,weights,mirror,pit in [('gated',OLD/'best.pt',False,False),
                              ('thin',RUN/PRIMARY/'best.pt',False,False),
                              ('thin_flip4',RUN/PRIMARY/'best.pt',True,False),
                              ('thin_flip4_yolo',RUN/PRIMARY/'best.pt',True,True)]:
        model,cfg,_=read_model(weights)
        if pit:
            det=potholes.detector(YOLO)
        def once(rgb):
            p=probability(model,cfg,rgb,mirror)
            a,q=p.argmax(1).astype('uint8'),p.max(1)
            if pit:
                return potholes.combine(a,q,potholes.detect(det,rgb))
            return a,q
        times=[]
        for i in range(6):
            once(x[i:i+1])
        for j in range(3):
            for i in range(len(x)):
                if DEVICE=='cuda':
                    torch.cuda.synchronize()
                start=time.perf_counter()
                once(x[i:i+1])
                if DEVICE=='cuda':
                    torch.cuda.synchronize()
                times.append(1000*(time.perf_counter()-start))
        report[name]=dict(mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                          batch=1,n=len(times),device=torch.cuda.get_device_name() if DEVICE=='cuda' else DEVICE)
        print(name,report[name],flush=True)
        del model
    c.write(ART/'latency.json',report)


if __name__=='__main__':
    test()
    latency()
