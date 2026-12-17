"""Controlled SegFormer-B0 input ablations and full-resolution refinement."""
from network import *
def train(mode,epochs=40,batch=4,seed=c.SEED,name=None):
    out=RUN/(name or mode)
    if out.exists():raise FileExistsError(f'{out} exists. Choose a fresh --name or RF5_RUNS.')
    c.seed()
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    x,y,tr=c.dataset('train')
    xv,yv,va=c.dataset('val')
    manifest=dict(train=tr,val=va)
    frozen=c.DATA/'manifest.json'
    assert manifest==c.read(frozen if frozen.exists() else BASE/'manifest.json')
    x=extract(x,mode)
    xv=extract(xv,mode)
    stats=stats_train(x)
    cfg=dict(mode=mode,channels=['R','G','B']+AUX[mode],features=FEATURES,stats=stats,classes=c.CLASSES,epochs=epochs,
             batch=batch,seed=seed,lr=[6e-5,6e-4],weight_decay=.01,weights=[1,8,4,6],input=512,warmup=2,
             optimizer='AdamW',objective='weighted CE + foreground soft Dice',init=c.sha(c.PRETRAINED/'ade.safetensors'),
             torch=str(torch.__version__),opencv=cv2.__version__,device=torch.cuda.get_device_name() if DEVICE=='cuda' else 'cpu',
             scripts={p.name:c.sha(p) for p in (HERE/'network.py',HERE/'train.py',c.HERE/'common.py',c.HERE/'train_segformer.py')})
    net=Fusion(mode)
    proj=net.projection()
    assert proj.in_channels==x.shape[-1] and torch.count_nonzero(proj.weight[:,3:])==0
    cfg.update(parameters=sum(p.numel() for p in net.parameters()),projection=list(proj.weight.shape))
    print('START',out,cfg,flush=True)
    enc=list(net.core.segformer.parameters())
    enc_ids={id(p) for p in enc}
    dec=[p for p in net.parameters() if id(p) not in enc_ids]
    opt=torch.optim.AdamW([dict(params=enc,lr=cfg['lr'][0]),dict(params=dec,lr=cfg['lr'][1])],weight_decay=.01)
    weights=torch.tensor(cfg['weights'],device=DEVICE,dtype=torch.float)
    x=torch.as_tensor(x,device=DEVICE)
    y=torch.as_tensor(y,device=DEVICE)
    out.mkdir(parents=True,exist_ok=False)
    c.write(out/'manifest.json',manifest);c.write(out/'config.json',cfg)
    best=-1
    history=[]
    t0=time.time()
    for epoch in range(1,epochs+1):
        net.train()
        losses=[]
        batches=torch.randperm(len(x),device=DEVICE).split(batch)
        for j,ids in enumerate(batches):
            t=epoch-1+(j+1)/len(batches)
            mul=.1+.9*t/2 if t<2 else .05+.95*(1+math.cos(math.pi*(t-2)/max(epochs-2,1)))/2
            for group,lr in zip(opt.param_groups,cfg['lr']):group['lr']=lr*mul
            a,b=x[ids],y[ids]
            if random.random()<.5:a,b=a.flip(2),b.flip(2)
            k=random.randrange(4)
            a,b=a.rot90(k,(1,2)),b.rot90(k,(1,2))
            a=normalize(a,stats,augment=True)
            opt.zero_grad(set_to_none=True)
            z=net(a)
            loss=objective(z,b.long(),weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            if epoch==1 and j==0:
                grad=proj.weight.grad.norm(dim=(0,2,3),p=2).tolist()
                assert all(g>0 and math.isfinite(g) for g in grad)
                print('first input batch',list(a.shape),'gradient L2 per channel',grad,flush=True)
                c.write(out/'first_step.json',dict(shape=list(a.shape),gradient_l2=grad))
            opt.step()
            losses.append(loss.detach())
        scores=c.metrics(infer(net,xv,stats).argmax(1),yv)
        rec=dict(epoch=epoch,seconds=round(time.time()-t0,2),loss=torch.stack(losses).mean().item(),lr=opt.param_groups[0]['lr'],
                 proj_l2=proj.weight.detach().norm(dim=(0,2,3),p=2).tolist(),peak_mib=int(torch.cuda.max_memory_allocated()/2**20),**scores)
        history.append(rec)
        if rec['miou']>best:
            save(out,net,cfg,rec,'best')
            best=rec['miou']
        if epoch==epochs:save(out,net,cfg,rec,'last')
        c.write(out/'history.json',history)
        print(mode,epoch,rec['seconds'],round(rec['loss'],4),np.round(rec['iou'],4),round(rec['miou'],4),'best',round(best,4),flush=True)
    print('DONE',mode,c.read(out/'best.json'),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=list(AUX))
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--name')
    ap.add_argument('--seed',type=int,default=c.SEED)
    train(**vars(ap.parse_args()))
