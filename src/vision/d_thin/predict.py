"""Run original or new model with optional flip averaging. Preserves source resolution."""
from pathlib import Path
import argparse, os, json, re, time
from datetime import date
from experiment import c, n, torch, cv2, np, ART, RUN, restore, DEVICE
import infer as legacy
from geometry import diagnostic


def read_model(weights):
    checkpoint=torch.load(weights,map_location='cpu',weights_only=True)
    if 'variant' in checkpoint['config']:
        return restore(weights)
    return n.load_checkpoint(weights)


@torch.inference_mode()
def probability(net,cfg,images,mirror=False):
    raw=n.extract(images,cfg['mode'])
    x=n.normalize(torch.as_tensor(raw,device=DEVICE),cfg['stats'])
    prob=net(x).softmax(1)
    if mirror:
        for dims in [(3,),(2,),(2,3)]:
            prob+=net(x.flip(dims)).softmax(1).flip(dims)
        prob/=4
    if not torch.isfinite(prob).all():
        raise ValueError('Non-finite probability')
    return prob.cpu().numpy()


def prepare(im):
    h,w=im.shape[:2]
    ratio=min(512/h,512/w)
    dw,dh=max(1,round(w*ratio)),max(1,round(h*ratio))
    x,y=(512-dw)//2,(512-dh)//2
    rgb=cv2.resize(im,(dw,dh),interpolation=cv2.INTER_AREA if ratio<1 else cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(rgb,y,512-dh-y,x,512-dw-x,cv2.BORDER_REPLICATE),(x,y,dw,dh,w,h)


def undo(label,confidence,transform):
    x,y,dw,dh,w,h=transform
    def back(a):
        return cv2.resize(a[y:y+dh,x:x+dw],(w,h),interpolation=cv2.INTER_NEAREST_EXACT)
    return back(label),back(confidence)


def predict(batch,weights,mirror=False,yolo=None):
    c.seed()
    for name in ('labels','masks','pred.json','width_px.json','inference.json','quant.json','risk.json'):
        if (batch/name).exists():
            raise FileExistsError(f'Use a fresh batch. Found {name}')
    meta=legacy.load_meta(batch)
    ids=list(meta) or sorted(p.stem for p in (batch/'frames').iterdir()
                             if p.suffix.lower() in {'.jpg','.jpeg','.png'})
    if not ids or len(set(ids))!=len(ids) or not all(re.fullmatch(r'[0-9]+',fid) for fid in ids):
        raise ValueError('Expected unique numeric frame IDs')
    net,cfg,epoch=read_model(weights)
    if yolo:
        import potholes
        potholes.ART=ART
        (ART/'ultralytics/Ultralytics').mkdir(parents=True,exist_ok=True)
        from potholes import detector,detect,combine
        original_reader=cv2.imread
        try:
            pit=detector(yolo)
        finally:
            # Ultralytics replaces cv2.imread process-wide and adds an axis to grayscale.
            cv2.imread=original_reader
    keys=legacy.load_class_keys()
    frames=[]
    (batch/'labels').mkdir()
    (batch/'masks').mkdir()
    transforms={}
    for start in range(0,len(ids),4):
        fids=ids[start:start+4]
        paths=[legacy.resolve_image(batch,f,meta) for f in fids]
        imgs=[]
        for path,fid in zip(paths,fids):
            if not path or not path.resolve().is_relative_to(batch.resolve()):
                raise ValueError(f'Missing or external frame {fid}')
            bgr=cv2.imread(str(path))
            if bgr is None:
                raise ValueError(str(path))
            im,transforms[fid]=prepare(bgr[:,:,::-1])
            imgs.append(im)
        x=np.stack(imgs)
        prob=probability(net,cfg,x,mirror)
        labels,q=prob.argmax(1).astype('uint8'),prob.max(1)
        if yolo:
            labels,q=combine(labels,q,detect(pit,x))
        for path,fid,lab,conf in zip(paths,fids,labels,q):
            label,confidence=undo(lab,conf,transforms[fid])
            if not cv2.imwrite(str(batch/'labels'/(fid+'.png')),label):
                raise IOError(fid)
            objects=[]
            for j,(cid,mask) in enumerate(legacy.components(label)):
                rel=f'masks/{fid}_{j:02d}.png'
                legacy.save_mask(batch/rel,mask)
                objects.append(dict(inst_id=f'f{fid}_i{j:02d}',class_id=cid,class_key=keys[cid],
                                    conf=round(float(confidence[mask].mean()),3),
                                    bbox_xyxy=legacy.mask_bbox(mask),mask_path=rel))
            frame=dict(frame_id=fid,image_path=path.relative_to(batch).as_posix(),predictions=objects)
            h,w=label.shape
            if not np.array_equal(label,legacy.pred_labelmap(batch,frame,w,h)):
                raise ValueError(f'Mask round trip failed: {fid}')
            frames.append(frame)
    info=dict(name='d_'+cfg.get('variant',cfg['mode'])+('_flip4' if mirror else '')+('_yolo' if yolo else ''),
              backbone='SegFormer-B0'+(' + CNN' if cfg['mode']=='gated' else '')+(' + YOLOv8n-seg' if yolo else ''),
              date=date.today().isoformat(),weights=weights.parent.name+'/'+weights.name+(' + '+yolo.name if yolo else ''))
    legacy.write_pred(batch,dict(schema_version='1.0',model=info,thresholds=dict(conf=0.,iou=0.),frames=frames))
    c.write(batch/'inference.json',dict(weights_sha256=c.sha(weights),epoch=epoch,flip4=mirror,
            yolo_sha256=c.sha(yolo) if yolo else None,resize_xywh_original_wh=transforms,
            pixel_labels=c.CLASSES,physical_valid=False))
    diagnostic(batch,batch/'width_px.json')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=Path,required=True)
    ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--mirror',action='store_true')
    ap.add_argument('--yolo',type=Path)
    predict(**vars(ap.parse_args()))
