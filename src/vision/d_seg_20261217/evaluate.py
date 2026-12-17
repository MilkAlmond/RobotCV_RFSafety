from train import *
import csv,numpy as np,hashlib,shutil,subprocess,math
from PIL import Image,ImageDraw
sys.path.insert(0,str(repo/'src/vision'))
from run_vision import run_model,write_pred
from eval_iou import pred_labelmap
from ultralytics import YOLO
load=lambda p:json.loads(p.read_text('utf-8-sig'))
save=lambda p,v:p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),'utf8')
rev=repo/'D_review/human_20261217'
sel=load(repo/'D_review/v2_20261216/review_source/selection.json')['items']
a=load(rev/'review_aligned.json')
def raster(p):
 im=Image.new('L',(512,512))
 ImageDraw.Draw(im).polygon(list(map(tuple,p['xy'])),fill=1)
 return np.array(im)>0
def evaluate(key):
 run=runs/('clean' if key=='flip' else key)
 sz=768 if key=='hires' else 512
 target=art/key
 target.mkdir(exist_ok=True)
 w=run/'weights/best.pt'
 if key=='previous':
  run=repo/'runs/d_human_full_20261216'
  w=run/'weights/last.pt'
 model=YOLO(w)
 assert list(model.names.values())==[e['class_key'] for e in load(repo/'contracts/classes.json')['classes'][:3]]
 metrics=model.val(data=str(ds/'data.yaml'),split='val',device=0,imgsz=sz,batch=4,workers=0,mask_ratio=1,overlap_mask=False,plots=False,conf=.001,iou=.7,project=str(art/'eval_runs'),name=key,verbose=False)
 rec=dict(sha256=hashlib.sha256(w.read_bytes()).hexdigest(),size=sz,map50=float(metrics.seg.map50),map95=float(metrics.seg.map),class_ap=metrics.seg.maps.tolist())
 batch=target/'val_batch'
 for sub in ['frames','masks','gt']:(batch/sub).mkdir(parents=True,exist_ok=True)
 mapping={}
 for i,e in enumerate(sel,1):
  if e['split']!='val':continue
  fid=f'{i:06d}';mapping[fid]=e['name']
  shutil.copyfile(ds/'images/val'/e['name'],batch/'frames'/(fid+'.jpg'))
  shutil.copyfile(ds/'masks/val'/Path(e['name']).with_suffix('.png'),batch/'gt'/(fid+'.png'))
 assert len(mapping)==20
 save(batch/'frame_map.json',mapping)
 if key=='flip':
  from predict_flip import predict
  payload=predict(batch,w)
  rec.update(map50=None,map95=None,class_ap=None)
 else:payload=run_model(batch,str(w),sz,.25,.5,'d_seg_'+key,'yolov8n-seg','0')
 write_pred(batch,payload)
 subprocess.run([sys.executable,'-X','utf8',repo/'src/vision/eval_iou.py','--batch',batch,'--gt',batch/'gt','--out',target/'iou.md'],check=True)
 assert [f['frame_id'] for f in payload['frames']]==list(mapping)
 cm=np.zeros((4,4),dtype=np.int64)
 counts=np.zeros((3,3),dtype=int)
 cases=[]
 for f in payload['frames']:
  fid=f['frame_id']
  gt=np.asarray(Image.open(batch/'gt'/(fid+'.png')))
  pr=pred_labelmap(batch,f,512,512)
  cm+=np.bincount((4*gt+pr).ravel(),minlength=16).reshape(4,4)
  truth=[(p['cat'],raster(p)) for p in a[int(fid)-1]['p']]
  matched=set();tp=0
  for c,_ in truth:counts[c,0]+=1
  for p in sorted(f['predictions'],key=lambda p:-p['conf']):
   c=p['class_id'];counts[c,1]+=1
   with Image.open(batch/p['mask_path']) as m:
    assert list(m.getbbox())==p['bbox_xyxy']
    pp=np.array(m)>0
   best,j=max([((m&pp).sum()/(m|pp).sum(),j) for j,(cat,m) in enumerate(truth) if c==cat and j not in matched],default=(0,-1))
   if best>=.5:matched.add(j);counts[c,2]+=1;tp+=1
  cases.append([int(fid),mapping[fid],len(truth),len(f['predictions']),tp])
 tp=cm.diagonal()[1:];both=(cm.sum(0)+cm.sum(1))[1:]
 rec.update(instances=counts.tolist(),cases=cases,ious=(tp/(both-tp)).tolist(),dice=(2*tp/both).tolist(),miou=float(np.mean(tp/(both-tp))),cm=cm.tolist())
 rows=list(csv.DictReader((run/'results.csv').open()))
 assert all(math.isfinite(float(x)) for row in rows for x in row.values())
 rec['epochs']=len(rows)
 save(target/'eval.json',rec)
 print(key,rec['map95'],rec['miou'],rec['ious'],counts.tolist())
if __name__=='__main__':
 for key in sys.argv[1:]:evaluate(key)
