"""CT-CrackSeg official TransMUNet, Crack500 initialization, custom binary labels."""
import argparse, zipfile
from common import *
from model.TransMUNet import TransMUNet
from utils.loss import DiceBCELoss

def make_ct(weights=None):
    m=TransMUNet(n_classes=1)
    if weights is None:
        f=PRETRAINED/'ct.model'
        assert f.stat().st_size==91795595
        assert sha(f)=='d922fb0441366135c6260ab80c828ea57b7ab8439b1baaa62ff33094cca7123f'
        with zipfile.ZipFile(f) as archive: assert archive.testzip() is None
        checkpoint=torch.load(f,map_location='cpu',weights_only=True)
        m.load_state_dict(checkpoint['model_weights'],strict=True)
    else:
        m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['model'],strict=True)
    return m.to(DEVICE)

def boundary(y):
    # Same exterior diamond of Manhattan radius 2 as newloader.Bextraction.
    v=np.arange(-2,3)
    kernel=(np.abs(v[:,None])+np.abs(v)<=2).astype('uint8')
    return cv2.dilate(y,kernel)-y

def crop(a,b,coords):
    if len(coords) and random.random()<.70:
        cy,cx=random.choice(coords)
        r=int(np.clip(cy-random.randint(32,223),0,256))
        c=int(np.clip(cx-random.randint(32,223),0,256))
    else:
        r,c=random.randint(0,256),random.randint(0,256)
    a,b=a[r:r+256,c:c+256],b[r:r+256,c:c+256]
    if random.random()<.5:a,b=a[:,::-1],b[:,::-1]
    k=random.randrange(4)
    a,b=np.rot90(a,k),np.rot90(b,k)
    a=np.clip(a.astype('float32')*random.uniform(.88,1.12)+random.uniform(-12,12),0,255)
    b=np.ascontiguousarray(b)
    return a,b,boundary(b)

@torch.inference_mode()
def ct_infer(model,x,batch=2):
    """Four non-overlapping native-resolution 256px tiles per image."""
    model.eval()
    assert x.shape[1:]==(512,512,3)
    tiles=x.reshape(-1,2,256,2,256,3).transpose(0,1,3,2,4,5).reshape(-1,256,256,3)
    out=[]
    for j in range(0,len(tiles),batch):
        a=torch.as_tensor(tiles[j:j+batch],device=DEVICE)
        out.append(model(normalize(a,ct=True)).sigmoid().cpu().numpy())
    return np.concatenate(out).reshape(-1,2,2,256,256).transpose(0,1,3,2,4).reshape(-1,512,512)

def train(name,epochs,batch):
    config=dict(init=sha(PRETRAINED/'ct.model'),epochs=epochs,batch=batch,input=256,lr=.0001,
                optimizer='Adam',loss='0.8 DiceBCE + 0.2 boundary DiceBCE',threshold=.5,foreground='line',scheduler='plateau, factor 0.5 patience 6')
    model=make_ct()
    out,x,y,xv,yv=start(name,config)
    print('strict initialization OK',sum(p.numel() for p in model.parameters()),flush=True)
    y=(y==1).astype('uint8')
    coords=[np.argwhere(b) for b in y]
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,'min',factor=.5,patience=6)
    criterion=DiceBCELoss()
    best=-1
    history=[]
    t0=time.time()
    for epoch in range(epochs+1):
        model.train()
        losses=[]
        if epoch:
            ix=np.random.permutation(len(x))
            for j in range(0,len(ix)-batch+1,batch):
                pack=[crop(x[i],y[i],coords[i]) for i in ix[j:j+batch]]
                a,b,d=[torch.as_tensor(np.stack(part),device=DEVICE,dtype=torch.float32) for part in zip(*pack)]
                opt.zero_grad(set_to_none=True)
                z,e=model(normalize(a,ct=True),istrain=True)
                loss=.8*criterion(z,b[:,None])+.2*criterion(e,d[:,None])
                loss.backward()
                opt.step()
                losses.append(loss.detach())
        prob=ct_infer(model,xv,batch)
        assert np.isfinite(prob).all()
        scores=metrics(prob>=.5,yv,True)
        val_loss=float(np.mean([criterion(torch.logit(torch.from_numpy(p),eps=1e-7),torch.tensor(v==1,dtype=torch.float32)).item() for p,v in zip(prob,yv)]))
        rec=dict(epoch=epoch,seconds=round(time.time()-t0,2),loss=torch.stack(losses).mean().item() if losses else None,
                 lr=opt.param_groups[0]['lr'],val_loss=val_loss,peak_mib=round(torch.cuda.max_memory_allocated()/2**20),**scores)
        history.append(rec)
        if epoch and rec['miou']>best:
            save_best(out,model,rec)
            best=rec['miou']
        if epoch:scheduler.step(val_loss)
        write(out/'history.json',history)
        print(epoch,rec['seconds'],rec['loss'],round(val_loss,4),round(rec['miou'],4),'best',round(best,4),rec['peak_mib'],flush=True)
    print('DONE',name,read(out/'best.json'),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',default='ct')
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch',type=int,default=2)
    train(**vars(ap.parse_args()))
