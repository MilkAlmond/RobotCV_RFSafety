"""Semantic segmentation with registered RGB / Canny / black-hat inputs."""
from pathlib import Path
import sys, os, json, random, math, time, argparse
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RF_ROOT',str(HERE.parents[2])))
os.environ['RF_ROOT']=str(ROOT)
sys.path.insert(0,str(ROOT/'src/vision/d_repro'))
import common as c
from train_segformer import objective
import torch,numpy as np,cv2
from torch import nn
from torch.nn import functional as F
RUN=Path(os.environ.get('RF5_RUNS',ROOT/'runs/d_fusion5_20261217'))
ART=Path(os.environ.get('RF5_ART',ROOT/'artifacts/d_fusion5_20261217'))
BASE=ROOT/'runs/d_repro_20261217/segformer'
DEVICE=c.DEVICE
AUX={'five':['edge','blackhat'],'gated':['edge','blackhat'],'edge':['edge'],'blackhat':['blackhat'],'rgb':[]}
FEATURES={'gaussian_kernel':5,'sigma':1.0,'canny':[40,100],'l2gradient':True,'ellipse':11,'clip_std':4.0}
def features(rgb,mode):
    """Compute both extra signals once on the unaugmented, color-correct image."""
    if not AUX[mode]:return rgb.copy()
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    s=cv2.GaussianBlur(g,(5,5),1.)
    planes=[rgb]
    if 'edge' in AUX[mode]:
        e=cv2.Canny(s,40,100,L2gradient=True)
        planes.append(e[:,:,None])
    if 'blackhat' in AUX[mode]:
        b=cv2.morphologyEx(s,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
        planes.append(b[:,:,None])
    return np.concatenate(planes,axis=2)

def extract(x,mode):
    return np.stack([features(im,mode) for im in x])

def stats_train(x):
    out=[]
    for a in range(3,x.shape[-1]):
        values=x[:,:,:,a]
        out.append([float(values.mean()),max(float(values.std()),1e-6)])
    return out

def normalize(a,stats,augment=False,disable=()):
    rgb=a[:,:,:,:3].float()
    if augment:
        shape=(len(rgb),1,1,1)
        rgb=(rgb*(.8+.4*torch.rand(shape,device=rgb.device))+30*(torch.rand(shape,device=rgb.device)-.5)).clamp(0,255)
    planes=[c.normalize(rgb)]
    for pos,(mean,std) in enumerate(stats):
        ch=((a[:,:,:,3+pos].float()-mean)/std).clamp(-4,4)
        if pos in disable:ch=torch.zeros_like(ch)
        planes.append(ch.unsqueeze(1))
    return torch.cat(planes,1).contiguous()

def build_base(n_channels,pretrained):
    from transformers import SegformerConfig,SegformerForSemanticSegmentation
    if pretrained:
        core=c.make_seg()
    else:
        cfg=SegformerConfig.from_json_file(str(c.HERE/'hf_config.json'))
        cfg.id2label=dict(enumerate(c.CLASSES))
        cfg.label2id={v:k for k,v in cfg.id2label.items()}
        core=SegformerForSemanticSegmentation(cfg).to(DEVICE)
    first=core.segformer.encoder.patch_embeddings[0]
    old=first.proj
    assert old.in_channels==3 and old.kernel_size==(7,7)
    if n_channels>3:
        layer=nn.Conv2d(n_channels,old.out_channels,old.kernel_size,old.stride,old.padding,bias=old.bias is not None).to(DEVICE)
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:,:3].copy_(old.weight)
            if old.bias is not None:layer.bias.copy_(old.bias)
        first.proj=layer
        core.config.num_channels=n_channels
    return core

class Fusion(nn.Module):
    """Early fusion with an optional per-class gated residual on the full pixel grid."""
    def __init__(self,mode,pretrained=True):
        super().__init__()
        self.mode=mode
        self.core=build_base(3+len(AUX[mode]),pretrained)
        if mode=='gated':
            self.detail=nn.Sequential(nn.Conv2d(5,12,3,padding=1,bias=False),nn.BatchNorm2d(12),nn.SiLU(),
                                      nn.Conv2d(12,12,3,padding=1,groups=12,bias=False),nn.BatchNorm2d(12),nn.SiLU())
            self.gate=nn.Conv2d(16,4,1)
            self.delta=nn.Conv2d(12,4,1)
            nn.init.zeros_(self.delta.weight)
            nn.init.zeros_(self.delta.bias)
        self.to(DEVICE)

    def projection(self):
        return self.core.segformer.encoder.patch_embeddings[0].proj

    def forward(self,a):
        assert a.shape[1]==3+len(AUX[self.mode])
        z=c.seg_forward(self.core,a)
        if self.mode=='gated':
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=DEVICE=='cuda' and torch.cuda.is_bf16_supported()):
                local=self.detail(a)
                gate=self.gate(torch.cat((local,z.softmax(1).to(local.dtype)),1)).sigmoid()
                update=gate*self.delta(local)
            z=z+update.float()
        return z

@torch.inference_mode()
def infer(model,inputs,stats,disable=()):
    model.eval()
    probs=[]
    for i in range(0,len(inputs),4):
        a=torch.as_tensor(inputs[i:i+4],device=DEVICE)
        logits=model(normalize(a,stats,disable=disable))
        probs.append(logits.softmax(1).cpu().numpy())
    prob=np.concatenate(probs)
    if not np.isfinite(prob).all():raise ValueError('Non-finite probabilities')
    return prob

def load_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    cfg=saved['config']
    assert cfg['features']==FEATURES and cfg['classes']==c.CLASSES
    assert cfg['channels']==['R','G','B']+AUX[cfg['mode']]
    net=Fusion(cfg['mode'],pretrained=False)
    net.load_state_dict(saved['model'],strict=True)
    net.eval()
    return net,cfg,saved['epoch']

def save(out,net,config,rec,stem):
    tmp=out/(stem+'.tmp')
    torch.save(dict(model=net.state_dict(),config=config,epoch=rec['epoch']),tmp)
    tmp.replace(out/(stem+'.pt'))
    c.write(out/(stem+'.json'),rec)
