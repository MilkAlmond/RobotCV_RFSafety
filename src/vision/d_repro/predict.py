"""Export exact pixel maps and connected components for D's frame contract."""
import argparse
from datetime import date
from common import *
from train_ct import ct_infer,make_ct
sys.path.insert(0,str(ROOT/'src/vision'))
from run_vision import load_class_keys,mask_bbox,save_mask,write_pred,load_meta,resolve_image
from eval_iou import pred_labelmap,load_pred

MODELS={'segformer_ce':'SegFormer-B0 / CE','segformer':'SegFormer-B0 / CE + Dice',
        'ct':'CT-CrackSeg','dual':'CT-CrackSeg + SegFormer-B0','hybrid':'SegFormer-B0 + YOLOv8n-seg'}
KEYS=load_class_keys()

def ref_maps(folder,ids):
    frames={f['frame_id']:f for f in load_pred(folder)['frames']}
    assert set(frames)==set(ids)
    maps,conf=[],[]
    for fid in ids:
        frame=frames[fid]
        maps.append(pred_labelmap(folder,frame,512,512))
        score=np.zeros((512,512),np.float32)
        for p in frame['predictions']:
            m=cv2.imread(str(folder/p['mask_path']),0)
            score[m>0]=np.maximum(score[m>0],p['conf'])
        conf.append(score)
    return np.stack(maps),np.stack(conf)

def combine(mode,prob=None,ct=None,prior=None):
    if mode=='ct':
        pred=(ct>=.5).astype('uint8')
        return pred,ct
    pred=prob.argmax(1).astype('uint8')
    score=prob.max(1)
    if mode=='dual':
        # SegFormer keeps net and pothole, CT owns all remaining linear cracks.
        take=pred<2
        pred[take]=(ct[take]>=.5)
        score[take]=ct[take]
    if mode=='hybrid':
        # Retain the YOLO pothole class, use the two SegFormer crack classes.
        labels,confidence=prior
        pred[pred==3]=0
        pred[labels==3]=3
        score[labels==3]=confidence[labels==3]
    return pred,score

def export(batch,ids,paths,mode,pred,score):
    if (batch/'pred.json').exists() or (batch/'masks').exists():raise FileExistsError('Use a fresh output batch')
    frames=[]
    assert pred.shape==score.shape==(len(ids),512,512) and len(paths)==len(ids)
    assert np.isfinite(score).all() and np.min(score)>=0 and np.max(score)<=1
    assert all(fid.isdigit() for fid in ids) and len(set(ids))==len(ids)
    for fid,path,labels,q in zip(ids,paths,pred,score):
        parts=[]
        for cid in range(3):
            n,l,stats,_=cv2.connectedComponentsWithStats((labels==cid+1).astype('uint8'),connectivity=8)
            for idx in range(1,n):
                parts.append((int(stats[idx,4]),cid,l==idx))
        if len(parts)>100:raise ValueError(f'{fid}: too many components for 2-digit ids')
        instances=[]
        for k,(_,cid,mask) in enumerate(sorted(parts,key=lambda t:-t[0])):
            rel=f'masks/{fid}_{k:02d}.png'
            save_mask(batch/rel,mask)
            instances.append(dict(inst_id=f'f{fid}_i{k:02d}',class_id=cid,class_key=KEYS[cid],
                             conf=round(float(q[mask].mean()),6),bbox_xyxy=mask_bbox(mask),mask_path=rel))
        frame=dict(frame_id=fid,image_path=path.relative_to(batch).as_posix(),predictions=instances)
        assert np.array_equal(labels,pred_labelmap(batch,frame,512,512))
        frames.append(frame)
    weights={'dual':'ct/best.pt + segformer/best.pt','hybrid':'segformer/best.pt + d_seg_20261217/clean/weights/best.pt'}.get(mode,mode+'/best.pt')
    write_pred(batch,dict(schema_version='1.0',model=dict(name=mode,backbone=MODELS[mode],weights=weights,date=date.today().isoformat()),
                          thresholds=dict(conf=.5 if mode=='ct' else 0.,iou=0.),frames=frames))

def infer(x,mode,prior=None):
    prob=ct=None
    if mode!='ct':
        key='segformer_ce' if mode=='segformer_ce' else 'segformer'
        prob=seg_infer(make_seg(RUN/key/'best.pt'),x)
    if mode in ('ct','dual'):
        ct=ct_infer(make_ct(RUN/'ct/best.pt'),x)
    return combine(mode,prob,ct,prior)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=Path,required=True)
    ap.add_argument('--mode',choices=MODELS,default='segformer')
    ap.add_argument('--yolo-batch',type=Path)
    opt=ap.parse_args()
    seed()
    folder=opt.batch
    meta=load_meta(folder)
    ids=list(meta) or sorted(p.stem for p in (folder/'frames').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    paths=[resolve_image(folder,f,meta) for f in ids]
    if not ids or not all(paths):raise ValueError('Empty or missing frames')
    x=np.stack([cv2.imread(str(p))[:,:,::-1] for p in paths])
    if x.shape[1:]!=(512,512,3):raise ValueError('Expected 512x512 RGB input')
    prior=None
    if opt.mode=='hybrid':
        if not opt.yolo_batch:ap.error('hybrid requires --yolo-batch, same images and IDs')
        lookup={f['frame_id']:opt.yolo_batch/f['image_path'] for f in load_pred(opt.yolo_batch)['frames']}
        if any(sha(lookup[f])!=sha(p) for f,p in zip(ids,paths)):raise ValueError('Mismatched YOLO frames')
        prior=ref_maps(opt.yolo_batch,ids)
    export(folder,ids,paths,opt.mode,*infer(x,opt.mode,prior))
