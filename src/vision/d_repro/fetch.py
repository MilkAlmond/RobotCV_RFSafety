"""Download only the two public research checkpoints. Supports ranged retries."""
import hashlib, os, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests

HF='https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/resolve/main/model.safetensors'
CT='https://drive.usercontent.google.com/download?id=1hr63Xh4uCryw08SLAaKEHb_9bj59RoI1&export=download&confirm=t'
files={'ct.model':(CT,91795595,'d922fb0441366135c6260ab80c828ea57b7ab8439b1baaa62ff33094cca7123f'),'ade.safetensors':(HF,15036944,'6ae39addd01de6b1b8bde2cf677d43a5cd733424b8d186de3f95d1c51fee23f9')}
def fetch(name):
    url,n,digest=files[name]
    folder=Path(os.environ.get('RF_ROOT',str(Path(__file__).resolve().parents[3])))/'_tmp/d_repro_20261217/pretrained'
    folder.mkdir(parents=True,exist_ok=True)
    p=folder/name
    def valid(f):
        return f.exists() and f.stat().st_size==n and (not digest or hashlib.sha256(f.read_bytes()).hexdigest()==digest)
    if valid(p):
        print(name,'checksum OK')
        return
    if p.exists():raise RuntimeError(f'Unexpected existing file: {p}')
    def segment(i):
        start=i*2000000
        end=min(start+2000000,n)-1
        f=p.with_name(p.name+'.part'+str(i))
        for retry in range(10):
            off=start+(f.stat().st_size if f.exists() else 0)
            if off==end+1:return f
            try:
                with requests.get(url,stream=True,timeout=(25,65),headers={'Range':f'bytes={off}-{end}','Accept-Encoding':'identity'}) as r:
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {off}-{end}/{n}':
                        raise ValueError((r.status_code,r.headers.get('Content-Range')))
                    with f.open('ab') as out:
                        for b in r.iter_content(32768):out.write(b)
                    if f.stat().st_size==end-start+1:
                        print(name,i,flush=True)
                        return f
            except Exception as e:
                if retry in (0,5,9):print(name,i,str(e).split('?')[0][:120],flush=True)
                time.sleep(min(12,2**retry))
        raise RuntimeError(i)
    with ThreadPoolExecutor(5) as pool:
        parts=list(pool.map(segment,range((n+1999999)//2000000)))
    if valid(p):return
    temp=p.with_name(p.name+'.joined')
    with temp.open('wb') as out:
        for f in parts:out.write(f.read_bytes())
    if not valid(temp):raise RuntimeError('checksum failed')
    print(name,hashlib.sha256(temp.read_bytes()).hexdigest(),flush=True)
    if not valid(p):temp.replace(p)
if __name__=='__main__':
    for name in sys.argv[1:] or files:fetch(name)
