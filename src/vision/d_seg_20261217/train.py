"""D / 20261217  YOLOv8n-seg comparison. Run in the yolo environment."""
from pathlib import Path
import os,sys,json
repo=Path(os.environ.get('RF_ROOT', Path(__file__).resolve().parents[3])).resolve()
ds=repo/'data/processed_seg_human_20261217'
art=repo/'artifacts/d_seg_20261217'
runs=repo/'runs/d_seg_20261217'
os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',PYTHONUTF8='1',YOLO_CONFIG_DIR=str(art/'config'))
def fit(key):
 from ultralytics import YOLO
 assert not (runs/key).exists()
 cfg=dict(data=str(ds/'data.yaml'),project=str(runs),name=key,epochs=60,patience=28,imgsz=512,device=0,batch=8,workers=0,amp=False,cache='ram',plots=False,seed=0,deterministic=True,val=True,mosaic=0.,close_mosaic=0,save_period=10)
 if key=='detail':
  cfg.update(data=str(ds/'detail.yaml'),mask_ratio=1,overlap_mask=False,scale=.18,translate=.05,flipud=.5,fliplr=.5,optimizer='AdamW',lr0=.001,cos_lr=True,nbs=16,warmup_epochs=3,patience=30)
 elif key=='clean':
  cfg.update(data=str(ds/'detail.yaml'))
 elif key=='hires':
  cfg.update(data=str(ds/'detail.yaml'),imgsz=768,batch=6,mask_ratio=2,scale=.25,flipud=.5,translate=.07,nbs=24,epochs=90,patience=35,cos_lr=True)
 elif key!='base': raise ValueError(key)
 model=YOLO(repo/'artifacts/weights/yolov8n-seg.pt')
 metrics=model.train(**cfg)
 (runs/key/'metrics.json').write_text(json.dumps(metrics.results_dict,default=float,indent=2),'utf8')
if __name__=='__main__':fit(sys.argv[1])
