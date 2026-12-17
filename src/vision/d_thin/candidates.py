"""Queue additional train frames for review, never create labels or use test data."""
import csv
from pathlib import Path
from predict import probability,read_model
from experiment import ROOT, ART, RUN, c, np, cv2
from measure import PRIMARY,write_table

SOURCE=ROOT/'data/processed'


def features(gray):
    key,desc=cv2.ORB_create(nfeatures=480,fastThreshold=10).detectAndCompute(gray,None)
    return np.array([p.pt for p in key],np.float32),desc


def overlap(a,b):
    x,u=a
    y,v=b
    if u is None or v is None or len(v)<2:
        return False
    pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(u,v,k=2)
    hits=[m for m,nbr in pairs if m.distance<.75*nbr.distance]
    if len(hits)<7:
        return False
    M,inliers=cv2.estimateAffinePartial2D(np.array([x[m.queryIdx] for m in hits]),
                                          np.array([y[m.trainIdx] for m in hits]),ransacReprojThreshold=3.)
    return M is not None and int(inliers.sum())>=7 and .65<abs(np.linalg.det(M[:,:2]))<1.55


def image(name):
    return cv2.imread(str(SOURCE/'images/train'/name))


def main():
    c.seed()
    cv2.setRNGSeed(713)
    splits=c.read(SOURCE/'split_manifest.json')['splits']
    with (ROOT/'D_review/human_20261217/audit.csv').open(encoding='utf-8-sig') as f:
        prior={v['文件'] for v in csv.DictReader(f)}
    names=sorted(set(splits['train'])-prior)
    assert not set(names)&(set(splits['val'])|set(splits['test']))
    reviewed=c.read(c.DATA/'selection.json')['items']
    seen={i['sha256'] for i in reviewed}
    val=[features(cv2.imread(str(c.DATA/'images/val'/i['name']),0)) for i in reviewed if i['split']=='val']
    model,cfg,_=read_model(RUN/PRIMARY/'best.pt')
    pool=[]
    for j in range(0,len(names),4):
        batch=names[j:j+4]
        images=np.stack([image(name)[:,:,::-1] for name in batch])
        maps=probability(model,cfg,images,False)
        for name,p in zip(batch,maps):
            tags=(SOURCE/'labels/train'/Path(name).with_suffix('.txt')).read_text().splitlines()
            box=set(int(t.split()[0]) for t in tags if t.strip())
            sem=p.argmax(0)
            a=(sem==1).astype(np.uint8)
            narrow=a-cv2.morphologyEx(a,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
            uncertainty=1.-np.abs(p[1]*2.-1.)
            pool.append(dict(image=name,boxes=','.join(map(str,sorted(box))),
                 line=int(a.sum()),narrow=int(narrow.sum()),net=int((sem==2).sum()),pit=int((sem==3).sum()),
                 uncertainty=float(np.partition(uncertainty.ravel(),-1024)[-1024:].mean())))
        if j%100==0:
            print('analyzed',j,len(names),flush=True)
    write_table(ART/'train_pool.csv',pool)
    chosen=[]
    withheld=[]
    used=set()
    rules=[
      ('细线候选',24,lambda p:'0' in p['boxes'] and p['narrow']>=100,
        lambda p:p['uncertainty']*min(1,p['narrow']/400)*p['narrow']/max(1,p['line'])),
      ('有线裂框但响应弱',12,lambda p:'0' in p['boxes'],lambda p:-p['line']),
      ('疑似误检待核',8,lambda p:'0' not in p['boxes'],lambda p:p['line']),
      ('坑槽复核',10,lambda p:'2' in p['boxes'],lambda p:p['pit']),
      ('网裂复核',6,lambda p:'1' in p['boxes'],lambda p:p['net'])]
    for label,quota,eligible,priority in rules:
        for p in sorted(filter(eligible,pool),key=priority,reverse=True):
            if quota==0:
                break
            name=p['image']
            if name in used:
                continue
            used.add(name)
            sha=c.sha(SOURCE/'images/train'/name)
            desc=features(cv2.cvtColor(image(name),cv2.COLOR_BGR2GRAY))
            if sha in seen or any(overlap(desc,v) for v in val):
                withheld.append(name)
                continue
            chosen.append(dict(rank=len(chosen)+1,topic=label,status='待复核',**p,sha256=sha))
            seen.add(sha)
            val.append(desc)
            quota-=1
    write_table(ART/'review_queue.csv',chosen)
    c.write(ART/'review_queue.json',dict(train_pool=len(names),excluded_reviewed=len(prior),selected=chosen,
                possible_overlap=withheld,model=c.sha(RUN/PRIMARY/'best.pt')))
    print('review queue',len(chosen),'withheld',len(withheld))


if __name__=='__main__':
    main()
