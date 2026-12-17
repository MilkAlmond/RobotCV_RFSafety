"""Build a local HTML viewer from the saved masks. Images/weights remain untouched."""
from pathlib import Path
import json,csv
from geometry import cv2,np,profile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'artifacts/d_thin_20261217'
DATA=ROOT/'data/processed_seg_human_20261217/detail'


def read(name):
    return json.loads((ART/name).read_text(encoding='utf8'))


def runs(a):
    flat=a.ravel().astype(np.int8)
    edges=np.diff(np.r_[0,flat,0])
    start,stop=np.where(edges==1)[0],np.where(edges==-1)[0]
    return np.stack([start,stop-start],1).ravel().tolist()


def main():
    mapping=read('frame_map.json')
    overview=read('scores.json')
    names=['gated','control_115_s20261218','thin_115_s20261217','thin_115_s20261218',
           'thin_29_s20261217','thin_58_s20261217','thin_115_s20261217_flip4_yolo','thin_115_s20261218_last_flip4_yolo']
    y=np.stack([cv2.imread(str(DATA/'masks/val'/Path(name).with_suffix('.png')),0)==1 for name in mapping.values()])
    masks={k:np.load(ART/'predictions'/(k+'.npy'),allow_pickle=False)==1 for k in names}
    frames=[]
    for i,(fid,name) in enumerate(mapping.items()):
        sk,xy,n,w=profile(y[i])
        pts=xy[w<3]
        assert (ART/'validation/frames'/(fid+'.jpg')).is_file()
        frames.append(dict(id=fid,name=name,truth=runs(y[i]),thin=(pts[:,1]*512+pts[:,0]).tolist(),
                           preds={k:runs(m[i]) for k,m in masks.items()}))
    bands=np.zeros_like(y)
    for i,row in enumerate(frames):
        img=np.zeros(y[i].shape,np.uint8)
        img.ravel()[row['thin']]=1
        bands[i]=cv2.dilate(img,np.ones((9,9),np.uint8))>0
    for k in names:
        pred=masks[k]
        common=int((bands&pred&y).sum())
        assert abs(common/(bands&(pred|y)).sum()-overview[k]['thin_local_iou'])<1e-9
        overview[k]['local_precision']=common/int((bands&pred).sum())
        overview[k]['local_recall']=common/int((bands&y).sum())
    averages={}
    for label,keys in [('baseline',names[:2]),('thin',names[2:4])]:
        averages[label]={t:float(np.mean([overview[k][t] for k in keys])) for t in overview[keys[0]]}
    output={'single_seed':{k:overview[k] for k in names},'paired_means':averages}
    (ART/'local_metrics.json').write_text(json.dumps(output,indent=2),encoding='utf8')
    with (ART/'geometry.csv').open(encoding='utf-8-sig') as f:
        geom=list(csv.DictReader(f))
    probe=[float(v['bbox']) for v in geom if v['shape']=='straight' and v['width']=='4' and float(v['offset'])==0]
    data=dict(frames=frames,means=averages,scores=output['single_seed'],widths=read('geometry.json')['strip4'],
              bbox=probe,queue=read('review_queue.json')['selected'])
    html=(HERE/'viewer.template').read_text(encoding='utf8')
    (ART/'index.html').write_text(html.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
    print('Ready',len(frames),len(data['queue']),probe)
    for k,a in averages.items():
        print(k,a['local_precision'],a['local_recall'])


if __name__=='__main__':
    main()
