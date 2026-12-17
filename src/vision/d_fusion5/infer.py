"""Inference for prepared or new 512 x 512 road frames. No initial weights required."""
from network import *
from datetime import date
import re
sys.path.insert(0,str(ROOT/'src/vision'))
from run_vision import load_class_keys,mask_bbox,save_mask,write_pred,load_meta,resolve_image
from eval_iou import pred_labelmap,load_pred

def make_maps(net,config,x):
    a=extract(x,config['mode'])
    prob=infer(net,a,config['stats'])
    return prob.argmax(1).astype('uint8'),prob.max(1)

def components(labels):
    """8-connected semantic regions, no size threshold or predicted pixels dropped."""
    parts=[]
    for cid in range(3):
        n,l,stats,_=cv2.connectedComponentsWithStats((labels==cid+1).astype('uint8'),connectivity=8)
        for j in range(1,n):parts.append((int(stats[j,4]),cid,l,j))
    parts.sort(key=lambda q:-q[0])
    if len(parts)<=100:
        for _,cid,l,j in parts:yield cid,l==j
    else:
        # The project allows 2 digit IDs. Group only overflow regions, per class.
        for _,cid,l,j in parts[:97]:yield cid,l==j
        for cid in range(3):
            small=[(l,j) for _,k,l,j in parts[97:] if k==cid]
            if small:yield cid,np.isin(small[0][0],[j for l,j in small])

def export(folder,paths,ids,pred,confidence,config,weights,epoch,pothole_yolo=None):
    if (folder/'pred.json').exists() or (folder/'masks').exists() or (folder/'labels').exists():
        raise FileExistsError('Use a new batch directory to preserve previous results')
    assert len(ids)==len(set(ids))==len(paths)
    assert all(re.fullmatch('[0-9]+',fid) for fid in ids)
    assert pred.shape==confidence.shape==(len(ids),512,512)
    assert np.isfinite(confidence).all() and 0<=confidence.min() and confidence.max()<=1
    keys=load_class_keys()
    (folder/'labels').mkdir()
    frames=[]
    for path,fid,y,q in zip(paths,ids,pred,confidence):
        assert cv2.imwrite(str(folder/'labels'/(fid+'.png')),y)
        objects=[]
        for j,(cid,mask) in enumerate(components(y)):
            rel=f'masks/{fid}_{j:02d}.png'
            save_mask(folder/rel,mask)
            objects.append(dict(inst_id=f'f{fid}_i{j:02d}',class_id=cid,class_key=keys[cid],
                            conf=round(float(q[mask].mean()),6),bbox_xyxy=mask_bbox(mask),mask_path=rel))
        f=dict(frame_id=fid,image_path=path.relative_to(folder).as_posix(),predictions=objects)
        if not np.array_equal(y,pred_labelmap(folder,f,512,512)):raise ValueError('Mask round trip failed')
        frames.append(f)
    info=dict(name='d_fusion5_'+config['mode'],backbone='SegFormer-B0',weights=weights.parent.name+'/'+weights.name,date=date.today().isoformat())
    if pothole_yolo:
        info.update(name=info['name']+'_yolo',backbone='SegFormer-B0 + YOLOv8n-seg',weights=info['weights']+' + '+str(pothole_yolo))
    write_pred(folder,dict(schema_version='1.0',model=info,thresholds=dict(conf=0.,iou=0.),frames=frames))
    c.write(folder/'inference.json',dict(weight_sha256=c.sha(weights),epoch=epoch,channels=config['channels'],
              rule='YOLO pit priority, keep semantic line and net' if pothole_yolo else 'pixel argmax over background, line, net, pothole',
              pothole_yolo=dict(sha256=c.sha(pothole_yolo),conf=.25,nms_iou=.5) if pothole_yolo else None,
              region_score='mean pixel confidence of the selected branch'))

def predict_folder(batch,weights,pothole_yolo=None):
    c.seed()
    meta=load_meta(batch)
    ids=list(meta) or sorted(p.stem for p in (batch/'frames').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not ids or len(set(ids))!=len(ids) or not all(re.fullmatch('[0-9]+',fid) for fid in ids):
        raise ValueError('Expected unique numeric frame IDs')
    paths=[resolve_image(batch,f,meta) for f in ids]
    if not all(paths):raise ValueError('Missing frame')
    net,config,epoch=load_checkpoint(weights)
    if pothole_yolo:
        from potholes import detector,detect,combine
        yolo=detector(pothole_yolo)
    labels,confidence=[],[]
    for j in range(0,len(paths),4):
        batch_rgb=[]
        for p in paths[j:j+4]:
            bgr=cv2.imread(str(p))
            if bgr is None or bgr.shape!=(512,512,3):raise ValueError(f'Expected a 512 x 512 color frame: {p}')
            batch_rgb.append(bgr[:,:,::-1])
        original=np.stack(batch_rgb)
        y,q=make_maps(net,config,original)
        if pothole_yolo:y,q=combine(y,q,detect(yolo,original))
        labels.append(y);confidence.append(q)
    export(batch,paths,ids,np.concatenate(labels),np.concatenate(confidence),config,weights,epoch,pothole_yolo)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=Path,required=True)
    ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--pothole-yolo',type=Path,help='Optional YOLO weights to replace only the pothole class')
    opt=ap.parse_args()
    predict_folder(opt.batch,opt.weights,opt.pothole_yolo)
