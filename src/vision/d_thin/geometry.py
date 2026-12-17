"""Independent pixel-domain diagnostics for linear crack masks only. No physical scale assumed."""
import argparse, json
from pathlib import Path
import numpy as np
import cv2

cv2.setNumThreads(1)
# Clockwise N,NE,E,SE,S,SW,W,NW. The centre must be foreground.
_RING=[(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
_KERNEL=np.zeros((3,3),np.float32)
for j,(dy,dx) in enumerate(_RING):
    _KERNEL[dy+1,dx+1]=1<<j
_BITS=(np.arange(256)[:,None]>>np.arange(8))&1
_CROSS=((1-_BITS)*np.roll(_BITS,-1,axis=1)).sum(1)
_N,_NE,_E,_SE,_S,_SW,_W,_NW=_BITS.T
_C=(1-_N)*(_NE|_E)+(1-_E)*(_SE|_S)+(1-_S)*(_SW|_W)+(1-_W)*(_NW|_N)
_D=np.minimum((_NW|_N)+(_NE|_E)+(_SE|_S)+(_SW|_W),
              (_N|_NE)+(_E|_SE)+(_S|_SW)+(_W|_NW))
_OK=(_C==1)&(_D>=2)&(_D<=3)
_RULES=[_OK&(((_S|_SW|(1-_NW))&_W)==0),_OK&(((_N|_NE|(1-_SE))&_E)==0)]


def ring(img):
    return cv2.filter2D(img,cv2.CV_8U,_KERNEL,borderType=cv2.BORDER_CONSTANT)


def skeleton(mask):
    """Two-subiteration Guo-Hall thinning, zero exterior."""
    x=np.ascontiguousarray(mask!=0,dtype=np.uint8)
    while True:
        left=cv2.countNonZero(x)
        for rule in _RULES:
            x[rule[ring(x)]]=0
        if cv2.countNonZero(x)==left:
            return x.astype(bool)


def sections(mask, pts, normals, reach=24, step=.25):
    """Width through each anchor, along unit normal (x,y). NaN = absent or truncated."""
    out=np.full(len(pts),np.nan)
    if not len(pts):
        return out
    img=(mask!=0).astype(np.float32)
    h,w=img.shape
    distances=np.arange(0,reach+step/2,step,dtype=np.float32)
    for begin in range(0,len(pts),2048):
        seg=slice(begin,begin+2048)
        xy=pts[seg].astype(np.float32)
        valid=img[xy[:,1].astype(int),xy[:,0].astype(int)]==1
        total=np.zeros(len(xy))
        for direction in [-1,1]:
            v=normals[seg].astype(np.float32)*direction
            grid=xy[:,None,:]+v[:,None,:]*distances[None,:,None]
            z=cv2.remap(img,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            stop=np.argmax(z<.5,axis=1)
            valid&=stop>0
            row=np.arange(len(xy))
            pos=grid[row,stop]
            valid&=(pos[:,0]>=0)&(pos[:,0]<=w-1)&(pos[:,1]>=0)&(pos[:,1]<=h-1)
            lo=z[row,stop-1]
            hi=z[row,stop]
            total+=step*(stop-1+np.clip((lo-.5)/np.maximum(1e-6,lo-hi),0,1))
        out[seg]=np.where(valid,total,np.nan)
    return out


def profile(mask):
    """Local PCA in a 13x13 window. Exclude terminal, branch and non-linear neighbourhoods."""
    sk=skeleton(mask)
    encoded=ring(sk.astype(np.uint8))
    avoid=(sk&(_CROSS[encoded]!=2)).astype(np.uint8)
    good=sk&(cv2.dilate(avoid,np.ones((7,7),np.uint8))==0)
    y,x=np.where(good)
    pts=np.column_stack([x,y])
    delta=np.arange(-6,7)
    dy,dx=np.meshgrid(delta,delta,indexing='ij')
    vec=np.column_stack([dx.ravel(),dy.ravel()]).astype(np.float32)
    s=np.pad(sk,6)
    accepted=[]
    for i in range(0,len(pts),2048):
        idx=np.arange(i,min(len(pts),i+2048))
        region=s[y[idx,None]+dy.ravel()+6,x[idx,None]+dx.ravel()+6].astype(np.float32)
        count=region.sum(1)
        mean=region@vec/count[:,None]
        var=region@(vec**2)/count[:,None]-mean**2
        cov=region@(vec[:,0]*vec[:,1])/count-mean[:,0]*mean[:,1]
        anis=np.hypot(var[:,0]-var[:,1],2*cov)/np.maximum(var.sum(1),1e-6)
        angle=.5*np.arctan2(2*cov,var[:,0]-var[:,1])
        keep=(count>=7)&(anis>=.78)
        accepted.append(np.column_stack([idx[keep],-np.sin(angle[keep]),np.cos(angle[keep])]))
    a=np.concatenate(accepted) if accepted else np.empty((0,3))
    pts=pts[a[:,0].astype(int)]
    normals=a[:,1:]
    widths=sections(mask,pts,normals)
    valid=np.isfinite(widths)
    return sk,pts[valid],normals[valid],widths[valid]


def describe(mask):
    sk,pts,_,widths=profile(mask)
    n=int(sk.sum())
    count=len(widths)
    median=float(np.median(widths)) if count else None
    flags=[]
    if count<8:
        flags.append('few_sections')
    if count<.25*n:
        flags.append('sparse_support')
    if median is not None and median<3:
        flags.append('below_3px')
    if cv2.connectedComponents((mask!=0).astype(np.uint8))[0]>2:
        flags.append('multiple_components')
    if not np.any(mask):
        flags.append('empty')
    return dict(area_px=int(np.count_nonzero(mask)),skeleton_pixels=n,sections=count,
                median_px=median,p90_px=float(np.percentile(widths,90)) if count else None,
                flags=flags,physical_valid=False)


def diagnostic(batch,target):
    if target.exists() or target.name in {'quant.json','pred.json','risk.json'}:
        raise FileExistsError('Select a new diagnostic output, separate from contract files')
    pred=json.loads((batch/'pred.json').read_text(encoding='utf-8-sig'))
    rows=[]
    for frame in pred['frames']:
        for obj in frame['predictions']:
            if obj['class_id']!=0:
                continue
            path=(batch/obj['mask_path']).resolve()
            if not path.is_relative_to(batch.resolve()):
                raise ValueError('Mask outside batch')
            mask=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_UNCHANGED)
            if mask is None or mask.ndim!=2 or mask.dtype!=np.uint8 or np.any((mask!=0)&(mask!=255)):
                raise ValueError('Expected 0/255 gray mask')
            rows.append(dict(frame_id=frame['frame_id'],inst_id=obj['inst_id'],**describe(mask)))
    target.write_text(json.dumps(dict(units='px',class_id=0,instances=rows),indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args()
    diagnostic(opt.batch,opt.out)
