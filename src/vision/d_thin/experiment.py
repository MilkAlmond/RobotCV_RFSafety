"""Nested subset training for road segmentation. No reading of the held-out test images."""
from pathlib import Path
import argparse, sys, os, math, time, random
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('RF_ROOT', HERE.parents[2])).resolve()
sys.path.insert(0, str(ROOT/'src/vision/d_fusion5'))
import network as n
from network import c, torch, np, nn, F, cv2, DEVICE
RUN = ROOT/'runs/d_thin_20261217'
ART = ROOT/'artifacts/d_thin_20261217'
SIZES = (29,58,115)


def subset_order(y):
    """Round-robin across the eight possible class-presence combinations, incl. negatives."""
    rng = np.random.default_rng(1771)
    flags = sum((y==k).any((1,2)).astype(int) << (k-1) for k in (1,2,3))
    rank = []
    for flag in sorted(set(flags)):
        ids = rng.permutation(np.flatnonzero(flags==flag))
        rank.extend(((j+.5)/len(ids), rng.random(), int(i)) for j,i in enumerate(ids))
    return [i for _,_,i in sorted(rank)]


class Thin(n.Fusion):
    """SegFormer + gated detail CNN with a multiscale line-only residual."""
    def __init__(self, pretrained):
        super().__init__('gated',pretrained=pretrained)
        with torch.random.fork_rng(devices=[]):
            self.context = nn.Sequential(
                nn.Conv2d(12,12,3,padding=3,dilation=3,groups=12,bias=False),
                nn.BatchNorm2d(12),nn.SiLU())
            self.line = nn.Sequential(nn.Conv2d(28,12,1,bias=False),
                                      nn.BatchNorm2d(12),nn.SiLU(),nn.Conv2d(12,1,1))
            nn.init.zeros_(self.line[-1].weight)
            nn.init.zeros_(self.line[-1].bias)
        self.to(DEVICE)

    def forward(self,x):
        z=c.seg_forward(self.core,x)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=DEVICE=='cuda' and torch.cuda.is_bf16_supported()):
            detail=self.detail(x)
            fused=torch.cat([detail,z.softmax(1).to(detail.dtype)],1)
            base=self.gate(fused).sigmoid()*self.delta(detail)
            extra=self.line(torch.cat([fused,self.context(detail)],1))
        base=z+base.float()
        return torch.cat([base[:,:1],base[:,1:2]+extra.float(),base[:,2:]],1)


def narrow_weight(y):
    # Fixed morphological target for training only. It is not a width measurement.
    line=(y==1).astype(np.uint8)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    opened=np.stack([cv2.morphologyEx(im,cv2.MORPH_OPEN,kernel) for im in line])
    return (line & (opened==0)).astype(np.uint8)


def loss_fn(z, y, thin, weights, variant):
    loss=n.objective(z,y,weights)
    if variant=='control':
        return loss
    # Emphasize narrow positive strokes. Include all false positives, also on negatives.
    p=z.softmax(1)[:,1]
    g=(y==1).float()
    w=1+thin.float()
    overlap=(2*(w*g*p).sum()+1)/((w*(g+p)).sum()+1)
    return loss+.35*(1-overlap)


def make_model(variant,pretrained):
    if variant=='control':
        return n.Fusion('gated',pretrained)
    if variant=='thin':
        return Thin(pretrained)
    raise ValueError(variant)


def restore(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    cfg=saved['config']
    if cfg['classes']!=c.CLASSES or cfg['features']!=n.FEATURES:
        raise ValueError('Checkpoint and feature extractor differ')
    model=make_model(cfg['variant'],False)
    model.load_state_dict(saved['model'],strict=True)
    return model.eval(),cfg,saved['epoch']


def train(variant,size,seed,epochs):
    name=f'{variant}_{size}_s{seed}'
    out=RUN/name
    out.mkdir(parents=True,exist_ok=False)
    c.seed()
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    x,y,tr=c.dataset('train')
    xv,yv,va=c.dataset('val')
    manifest = c.DATA/'manifest.json'
    if not manifest.exists():
        manifest = n.BASE/'manifest.json'
    if dict(train=tr,val=va)!=c.read(manifest):
        raise ValueError('Dataset drift')
    ids=sorted(subset_order(y)[:size])
    x,y,tr=x[ids],y[ids],[tr[i] for i in ids]
    x,xv=n.extract(x,'gated'),n.extract(xv,'gated')
    stats=n.stats_train(x)
    net=make_model(variant,True)
    cfg=dict(variant=variant,mode='gated',channels=['R','G','B','edge','blackhat'],
             classes=c.CLASSES,features=n.FEATURES,stats=stats,seed=seed,epochs=epochs,batch=4,
             train_n=size,init=c.sha(c.PRETRAINED/'ade.safetensors'),input=512,weights=[1,8,4,6],
             lr=[6e-5,6e-4],optimizer='AdamW',weight_decay=.01,selection='best val foreground mIoU',
             line_aux=(.35 if variant=='thin' else 0),params=sum(p.numel() for p in net.parameters()),
             torch=str(torch.__version__),cv=cv2.__version__,device=DEVICE,
             scripts={p.name:c.sha(p) for p in [Path(__file__),n.HERE/'network.py',
                      c.HERE/'common.py',c.HERE/'train_segformer.py']})
    c.write(out/'manifest.json',dict(train=tr,val=va))
    c.write(out/'config.json',cfg)
    print('BEGIN',name,'parameters',cfg['params'],'device',DEVICE,flush=True)
    enc=list(net.core.segformer.parameters())
    enc_ids=set(map(id,enc))
    dec=[p for p in net.parameters() if id(p) not in enc_ids]
    opt=torch.optim.AdamW([dict(params=enc,lr=cfg['lr'][0]),dict(params=dec,lr=cfg['lr'][1])],weight_decay=.01)
    weights=torch.tensor(cfg['weights'],device=DEVICE,dtype=torch.float)
    narrow=torch.as_tensor(narrow_weight(y),device=DEVICE)
    x=torch.as_tensor(x,device=DEVICE)
    y=torch.as_tensor(y,device=DEVICE)
    start=time.monotonic()
    best=-1
    history=[]
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,epochs+1):
        net.train()
        losses=[]
        batches=torch.randperm(size,device=DEVICE).split(4)
        for j,indices in enumerate(batches):
            t=epoch-1+(j+1)/len(batches)
            ratio=.1+.9*t/2 if t<2 else .05+.95*(1+math.cos(math.pi*(t-2)/max(epochs-2,1)))/2
            for group,lr in zip(opt.param_groups,cfg['lr']):
                group['lr']=ratio*lr
            a,b,d=x[indices],y[indices],narrow[indices]
            if random.random()<.5:
                a,b,d=a.flip(2),b.flip(2),d.flip(2)
            k=random.randrange(4)
            a,b,d=[v.rot90(k,(1,2)) for v in (a,b,d)]
            opt.zero_grad(set_to_none=True)
            z=net(n.normalize(a,stats,augment=True))
            loss=loss_fn(z,b.long(),d,weights,variant)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            if epoch==1 and j==0:
                grad=net.projection().weight.grad.norm(dim=(0,2,3),p=2).tolist()
                g=float(net.line[-1].weight.grad.norm()) if variant=='thin' else None
                if min(grad)<=0 or g==0:
                    raise RuntimeError('Inactive input channel or output head')
                c.write(out/'first_step.json',dict(channels=grad,head=g))
            opt.step()
            losses.append(loss.detach())
        pred=n.infer(net,xv,stats).argmax(1).astype('uint8')
        scores=c.metrics(pred,yv)
        rec=dict(epoch=epoch,seconds=round(time.monotonic()-start,2),steps=epoch*len(batches),
                 loss=torch.stack(losses).mean().item(),peak_mib=int(torch.cuda.max_memory_allocated()/2**20),**scores)
        history.append(rec)
        if rec['miou']>best:
            best=rec['miou']
            n.save(out,net,cfg,rec,'best')
            np.save(out/'val.npy',pred,allow_pickle=False)
        if epoch==epochs:
            n.save(out,net,cfg,rec,'last')
            np.save(out/'last_val.npy',pred,allow_pickle=False)
        c.write(out/'history.json',history)
        print(name,epoch,rec['seconds'],round(rec['loss'],4),np.round(rec['iou'],4),
              round(rec['miou'],4),'best',round(best,4),flush=True)
    print('DONE',name,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',nargs='+',default=['thin:115:20261217','thin:58:20261217','thin:29:20261217'])
    ap.add_argument('--epochs',type=int,default=40)
    args=ap.parse_args()
    for job in args.jobs:
        variant,size,seed=job.split(':')
        if int(size) not in SIZES or variant not in ('thin','control') or args.epochs<3:
            raise ValueError(job)
        train(variant,int(size),int(seed),args.epochs)
