"""Shared code for two independent semantic segmentation experiments."""
from pathlib import Path
import hashlib, os, json, sys, random, time
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('RF_ROOT', str(HERE.parents[2])))
TAG = 'd_repro_20261217'
CACHE, RUN, ART = [ROOT / p / TAG for p in ('_tmp','runs','artifacts')]
PRETRAINED = CACHE / 'pretrained'
if os.environ.get('RF_RUNS'):
    RUN = Path(os.environ['RF_RUNS']).resolve()
DATA = ROOT / 'data/processed_seg_human_20261217/detail'
REF = ROOT / 'artifacts/d_seg_20261217'
sys.path.insert(0, str(HERE/'CT-crackseg-main'))
# Allow older desktop setups without shadowing a complete installed environment.
if (CACHE/'libs').is_dir():
    sys.path.append(str(CACHE/'libs'))
os.environ.update(HF_HOME=str(CACHE/'hfcache'),HF_HUB_OFFLINE='1', USE_TF='0')
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['background','line','net','pothole']
SEED = 20261217
torch.set_num_threads(3)
cv2.setNumThreads(1)

def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p, val):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(val,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def dataset(split):
    assert split in ('train','val')
    items = read(DATA/'selection.json')['items']
    members = {s:{i['sha256'] for i in items if i['split']==s} for s in ('train','val')}
    assert not members['train'] & members['val']
    records = {i['name']:i for i in items if i['split']==split}
    names = sorted(records)
    if split == 'val':
        if (DATA/'manifest.json').is_file():
            names = [r['image'] for r in read(DATA/'manifest.json')['val']]
        else:
            names = list(read(REF/'clean/val_batch/frame_map.json').values())
    assert set(names)==set(records) and len(names)==len(members[split])==dict(train=115,val=20)[split]
    x,y,info = [],[],[]
    for name in names:
        p = DATA/'images'/split/name
        m = DATA/'masks'/split/Path(name).with_suffix('.png')
        assert sha(p)==records[name]['sha256']
        a = cv2.imread(str(p))[:,:,::-1]
        b = cv2.imread(str(m),cv2.IMREAD_UNCHANGED)
        assert b.dtype==np.uint8 and b.max()<=3 and a.shape[:2]==b.shape==(512,512)
        x.append(a)
        y.append(b)
        info.append(dict(image=name,sha256=records[name]['sha256'],mask_sha256=sha(m)))
    return np.stack(x), np.stack(y), info

def metrics(pred,gt,binary=False):
    k=2 if binary else 4
    if binary:gt=(gt==1).astype('uint8')
    cm = np.bincount((gt*k + pred.astype('uint8')).ravel(),minlength=k*k).reshape(k,k)
    tp=np.diag(cm)[1:]
    actual=cm.sum(1)[1:]
    predicted=cm.sum(0)[1:]
    iou=tp/np.maximum(actual+predicted-tp,1)
    return dict(miou=float(iou.mean()),iou=iou.tolist(),dice=(2*tp/np.maximum(actual+predicted,1)).tolist(),
                precision=(tp/np.maximum(predicted,1)).tolist(),recall=(tp/np.maximum(actual,1)).tolist(),cm=cm.tolist())

def normalize(x,ct=False):
    mean,std=([.598,.584,.565],[.104,.103,.103]) if ct else ([.485,.456,.406],[.229,.224,.225])
    return ((x.float()/255-x.new_tensor(mean,dtype=torch.float32))/x.new_tensor(std,dtype=torch.float32)).permute(0,3,1,2).contiguous()

def make_seg(weights=None):
    from transformers import SegformerConfig,SegformerForSemanticSegmentation
    cfg=SegformerConfig.from_json_file(str(HERE/'hf_config.json'))
    model=SegformerForSemanticSegmentation(cfg)
    if weights is None:
        from safetensors.torch import load_file
        init=PRETRAINED/'ade.safetensors'
        assert sha(init)=='6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9'
        model.load_state_dict(load_file(str(init)),strict=True)
    model.decode_head.classifier=nn.Conv2d(cfg.decoder_hidden_size,4,1)
    model.config.id2label=dict(enumerate(CLASSES))
    model.config.label2id={v:i for i,v in enumerate(CLASSES)}
    if weights is not None:model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['model'],strict=True)
    return model.to(DEVICE)

def seg_forward(model,x):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEVICE=='cuda' and torch.cuda.is_bf16_supported()):
        z=model(x).logits.float()
    return F.interpolate(z, x.shape[-2:], mode='bilinear',align_corners=False)

@torch.inference_mode()
def seg_infer(model,x):
    model.eval()
    return torch.cat([seg_forward(model,normalize(torch.as_tensor(z,device=DEVICE))).softmax(1).cpu()
                      for z in np.array_split(x,(len(x)+3)//4)]).numpy()

def save_best(out,model,record):
    p=out/'best.pt'
    torch.save(dict(model=model.state_dict(),epoch=record['epoch'],classes=CLASSES if len(record['iou'])==3 else CLASSES[:2]),p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
    write(out/'best.json',record)

def start(name,conf):
    out=RUN/name
    out.mkdir(parents=True,exist_ok=False)
    seed()
    x,y,train=dataset('train')
    xv,yv,val=dataset('val')
    write(out/'manifest.json',dict(train=train,val=val))
    conf.update(seed=SEED,device=torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'cpu',
                torch=str(torch.__version__),train_pixels=np.bincount(y.ravel()).tolist(),val_pixels=np.bincount(yv.ravel()).tolist())
    print(conf,flush=True)
    write(out/'config.json',conf)
    return out,x,y,xv,yv
