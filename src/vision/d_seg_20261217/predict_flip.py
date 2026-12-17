"""Four-view binary mask fusion for the D vision batch format."""
from pathlib import Path
import sys,argparse,os
import numpy as np
from PIL import Image
from datetime import date
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_vision import mask_bbox,save_mask,write_pred,load_class_keys,load_meta,resolve_image

def fuse(candidates):
    """Match by mask IoU across different views. Each view votes at most once."""
    groups=[]
    for cls,score,view,mask in sorted(candidates,key=lambda p:-p[1]):
        best=None
        overlap=.20
        for group in groups:
            if cls!=group[0][0] or any(p[2]==view for p in group):continue
            anchor=group[0][3]
            iou=(mask&anchor).sum()/max(1,(mask|anchor).sum())
            if iou>overlap:overlap,best=iou,group
        if best is None:best=[];groups.append(best)
        best.append((cls,score,view,mask))
    ret=[]
    for group in groups:
        if len(group)==1 and group[0][1]<.5:continue
        weights=np.array([p[1] for p in group])
        avg=np.average(np.stack([p[3] for p in group]),axis=0,weights=weights)
        mask=avg>=.5
        if mask.any():ret.append((group[0][0],float(weights.mean()),mask))
    return sorted(ret,key=lambda p:-p[1])

def predict(batch,weights,device='0'):
    from ultralytics import YOLO
    model=YOLO(weights)
    names=load_class_keys()
    assert all(model.names[i]==names[i] for i in range(3))
    frames=[]
    ids=list(load_meta(batch)) or sorted(f.stem for f in (batch/'frames').iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not ids:raise ValueError('No frames')
    axes=[(),(1,),(0,),(0,1)]
    for fid in ids:
        f=resolve_image(batch,fid,load_meta(batch))
        with Image.open(f) as im:raw=np.asarray(im.convert('RGB'))[:,:,::-1]
        x=[np.ascontiguousarray(np.flip(raw,axis=ax)) for ax in axes]
        results=model.predict(x,imgsz=512,conf=.25,iou=.5,device=device,retina_masks=True,verbose=False)
        candidates=[]
        for view,r in enumerate(results):
            if r.masks is None:continue
            for c,s,m in zip(r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.masks.data.cpu().numpy()):
                mask=np.flip(m>0.5,axis=axes[view])
                if mask.any():candidates.append((int(c),s,view,mask))
        preds=[]
        for k,(c,s,m) in enumerate(fuse(candidates)):
            rel=f'masks/{fid}_{k:02d}.png'
            save_mask(batch/rel,m)
            preds.append(dict(inst_id=f'f{fid}_i{k:02d}',class_id=c,class_key=names[c],conf=round(s,3),bbox_xyxy=mask_bbox(m),mask_path=rel))
        frames.append(dict(frame_id=fid,image_path=f.relative_to(batch).as_posix(),predictions=preds))
    return dict(schema_version='1.0',model=dict(name='d_seg_clean_flip',backbone='yolov8n-seg',weights=weights.name,date=date.today().isoformat()),thresholds=dict(conf=.25,iou=.5),frames=frames)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--device',default='0')
    opt=parser.parse_args()
    if (opt.batch/'pred.json').exists():raise SystemExit('请使用新的批次目录，已有 pred.json。')
    write_pred(opt.batch,predict(opt.batch,opt.weights,opt.device))
