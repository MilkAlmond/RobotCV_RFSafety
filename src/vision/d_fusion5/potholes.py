"""Optional YOLO pit masks on contrast-enhanced RGB. Same rules as D_preprocess."""
from network import *
DEFAULT_YOLO=ROOT/'runs/d_seg_20261217/clean/weights/best.pt'

def enhanced_input(rgb):
    planes=features(rgb,'five')
    near=cv2.dilate(planes[:,:,3],cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    delta=np.minimum(.65*planes[:,:,4],32.)*(near>0)
    return np.clip(np.rint(rgb.astype(np.float32)-delta[:,:,None]),0,255).astype('uint8')

def detector(weights):
    os.environ.update(YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(ART/'ultralytics'))
    from ultralytics import YOLO
    net=YOLO(str(weights))
    expected=[v['class_key'] for v in c.read(ROOT/'contracts/classes.json')['classes'][:3]]
    if [net.names[j] for j in range(3)]!=expected:raise ValueError('Unexpected YOLO label order')
    return net

@torch.inference_mode()
def detect(model,x):
    old=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    labels=np.zeros(x.shape[:3],np.uint8)
    confidences=np.zeros(x.shape[:3],np.float32)
    try:
        for i,rgb in enumerate(x):
            a=np.ascontiguousarray(enhanced_input(rgb)[:,:,::-1])
            r=model.predict(a,imgsz=512,conf=.25,iou=.5,device=0 if DEVICE=='cuda' else 'cpu',verbose=False)[0]
            if r.masks is None:continue
            rows=list(zip(r.masks.xy,r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist()))
            for poly,cls,score in sorted(rows,key=lambda t:-round(t[2],3)):
                if poly is None or len(poly)<3 or score<.25:continue
                mask=cv2.fillPoly(np.zeros_like(labels[i]),[np.round(poly).astype(np.int32)],1)
                use=(labels[i]==0)&(mask!=0)
                labels[i][use]=int(cls)+1
                confidences[i][use]=score
    finally:torch.set_float32_matmul_precision(old)
    return labels,confidences

def combine(z,q,prior):
    y,s=prior
    assert z.shape==y.shape==q.shape
    out=z.copy()
    out[out==3]=0
    out[y==3]=3
    scores=q.copy()
    scores[y==3]=s[y==3]
    return out,scores
