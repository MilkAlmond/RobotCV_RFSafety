"""Create a self-contained, offline viewer for model inputs, masks and metrics."""
from network import *
import base64
def pack(a):
    x=a.ravel()
    ix=np.r_[0,np.flatnonzero(x[1:]!=x[:-1])+1,len(x)]
    return base64.b64encode(((np.diff(ix)<<2)+x[ix[:-1]]).astype('<u4').tobytes()).decode()
def png(a):
    ok,data=cv2.imencode('.png',a)
    if not ok:raise ValueError('Failed to serialize input plane')
    return base64.b64encode(data).decode()

def render(dest):
    metrics=c.read(dest/'metrics.json')
    with np.load(dest/'maps.npz') as z:maps=dict(z)
    frames=[]
    for j,(fid,name) in enumerate(c.read(dest/'frame_map.json').items()):
        p=c.DATA/'images/val'/name
        f=features(cv2.imread(str(p))[:,:,::-1],'five')
        frames.append(dict(fid=fid,name=name,image=base64.b64encode(p.read_bytes()).decode(),
                           edge=png(f[:,:,3]),dark=png(f[:,:,4]),layers={k:pack(a[j]) for k,a in maps.items()}))
    history={k:[r['miou'] for r in v] for k,v in c.read(dest/'histories.json').items()}
    payload=dict(frames=frames,metrics=metrics,history=history,probes=c.read(dest/'ablation.json'))
    html=(HERE/'viewer.html').read_text('utf8').replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')))
    (dest/'report.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ART/'validation')
    render(ap.parse_args().out)
