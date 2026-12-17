"""Fine-tune the NVIDIA ADE20K B0 encoder/decoder on four pixel values."""
import argparse, math
from common import *

def objective(z,y,weights):
    ce=F.cross_entropy(z,y,weight=weights)
    p=z.softmax(1)[:,1:]
    fg=(y[:,None]==torch.arange(1,4,device=z.device)[None,:,None,None]).float()
    dims=(0,2,3)
    overlap=(2*(p*fg).sum(dims)+1)/((p+fg).sum(dims)+1)
    return ce+(1-overlap).mean()

def train(name,epochs,batch,ce_only=False):
    config=dict(init=sha(PRETRAINED/'ade.safetensors'),epochs=epochs,batch=batch,input=512,lr=[6e-5,6e-4],loss='weighted CE + foreground soft Dice',class_weights=[1,8,4,6],warmup=2,optimizer='AdamW')
    if ce_only:config.update(loss='cross entropy',class_weights=[1]*4)
    out,x,y,xv,yv=start(name,config)
    model=make_seg()
    print('strict initialization OK',sum(p.numel() for p in model.parameters()),flush=True)
    opt=torch.optim.AdamW([dict(params=model.segformer.parameters(),lr=config['lr'][0]),
                            dict(params=model.decode_head.parameters(),lr=config['lr'][1])],weight_decay=.01)
    weights=torch.tensor(config['class_weights'],device=DEVICE,dtype=torch.float)
    x=torch.as_tensor(x,device=DEVICE)
    y=torch.as_tensor(y,device=DEVICE)
    best=-1
    history=[]
    t0=time.time()
    for epoch in range(1,epochs+1):
        model.train()
        losses=[]
        batches=torch.randperm(len(x),device=DEVICE).split(batch)
        for j,ids in enumerate(batches):
            t=epoch-1+(j+1)/len(batches)
            mul=.1+.9*t/2 if t<2 else .05+.95*(1+math.cos(math.pi*(t-2)/max(epochs-2,1)))/2
            for group,lr in zip(opt.param_groups,config['lr']):group['lr']=lr*mul
            a,b=x[ids],y[ids]
            if random.random()<.5:a,b=a.flip(2),b.flip(2)
            k=random.randrange(4)
            a,b=a.rot90(k,(1,2)),b.rot90(k,(1,2))
            shape=(len(ids),1,1,1)
            a=(a.float()*(.8+.4*torch.rand(shape,device=DEVICE))+30*(torch.rand(shape,device=DEVICE)-.5)).clamp(0,255)
            opt.zero_grad(set_to_none=True)
            z=seg_forward(model,normalize(a))
            loss=F.cross_entropy(z,b.long()) if ce_only else objective(z,b.long(),weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
        scores=metrics(seg_infer(model,xv).argmax(1),yv)
        rec=dict(epoch=epoch,seconds=round(time.time()-t0,2),loss=torch.stack(losses).mean().item(),lr=opt.param_groups[0]['lr'],**scores)
        history.append(rec)
        if rec['miou']>best:
            save_best(out,model,rec)
            best=rec['miou']
        write(out/'history.json',history)
        print(epoch,rec['seconds'],round(rec['loss'],4),np.round(rec['iou'],4),round(rec['miou'],4),'best',round(best,4),flush=True)
    print('DONE',name,read(out/'best.json'),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='segformer')
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--ce-only',action='store_true')
    train(**vars(ap.parse_args()))
