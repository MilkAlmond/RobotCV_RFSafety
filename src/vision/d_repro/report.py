"""Build one self-contained validation viewer. The original JPEGs stay unchanged."""
import base64, struct, argparse
from common import *

def encode(labels):
    flat=labels.flatten()
    j=np.r_[0,np.nonzero(flat[1:]!=flat[:-1])[0]+1,len(flat)]
    spans=np.stack([np.diff(j),flat[j[:-1]]],axis=1).astype('<u4')
    return base64.b64encode(spans.tobytes()).decode()

def report(dest):
    names={'clean':'YOLOv8n-seg · 单次','flip':'YOLOv8n-seg · 翻转','segformer_ce':'SegFormer-B0 · CE',
           'segformer':'SegFormer-B0 · 加权 CE + Dice','ct':'CT-CrackSeg · 仅线裂',
           'dual':'CT 线裂 + SegFormer 其余','hybrid':'SegFormer 裂缝 + YOLO 坑槽'}
    scores=read(dest/'metrics.json')
    mapping=read(dest/'segformer/val_batch/frame_map.json')
    frames=[]
    with np.load(dest/'maps.npz') as maps:
        arrays=dict(maps)
    for i,(fid,name) in enumerate(mapping.items()):
        image=base64.b64encode((DATA/'images/val'/name).read_bytes()).decode()
        frames.append(dict(fid=fid,name=name,image=image,masks={k:encode(a[i]) for k,a in arrays.items()}))
    hist={k:[dict(epoch=r['epoch'],score=r['miou']) for r in read(RUN/k/'history.json')] for k in ('segformer','segformer_ce','ct')}
    payload=json.dumps(dict(names=names,scores=scores,frames=frames,hist=hist),ensure_ascii=False,separators=(',',':'))
    html=(HERE/'viewer.html').read_text('utf8').replace('__PAYLOAD__',payload)
    (dest/'report.html').write_text(html,encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ART/'validation')
    report(ap.parse_args().out)
