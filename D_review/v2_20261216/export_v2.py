"""在批次目录运行 python export_v2.py review_v2.json --out checked_v2。"""
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw
import json, argparse, shutil, tempfile, hashlib

def require(ok, message):
    if not ok:
        raise ValueError(message)

def validate(poly):
    pts = poly['xy']
    cls = poly['cat']
    require(type(cls) is int and cls in (0,1,2), '无效类别')
    require(isinstance(pts, list) and len(pts)>=3 and all(
        len(p)==2 and all(type(x) is int and 0<=x<512 for x in p) for p in pts), '顶点无效')
    points = list(map(tuple, pts))
    require(len(set(points))==len(points), '顶点有重复')
    edges = list(zip(points,points[1:]+points[:1]))
    require(sum(a*d-b*c for (a,b),(c,d) in edges)!=0,'面积为零')
    def side(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for i,(a,b) in enumerate(edges):
        for j in range(i+2,len(edges)):
            if i==0 and j==len(edges)-1:continue
            u,v=edges[j]
            if any(max(a[k],b[k])<min(u[k],v[k]) or max(u[k],v[k])<min(a[k],b[k]) for k in (0,1)):continue
            require(side(a,b,u)*side(a,b,v)>0 or side(u,v,a)*side(u,v,b)>0,'多边形自交')
    return cls,points

def export(args):
    out=args.out.resolve()
    work=args.work.resolve()
    require(not out.exists(),f'{out} 已存在。请用 --out 指定另一个新目录')
    require(not out.is_relative_to(work),'输出目录请放在原标注目录外')
    original=json.loads((work/'selection.json').read_text(encoding='utf-8-sig'))
    reviews=json.loads(args.progress.read_text(encoding='utf-8-sig'))
    require(len(reviews)==len(original['items'])==144,'复核批次数量错误')
    out.parent.mkdir(exist_ok=True,parents=True)
    selected=[]
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root=Path(tmp)/'stage'
        root.mkdir()
        for entry,record in zip(original['items'],reviews):
            name=entry['name']
            split=entry['split']
            require(Path(name).name==name and '/' not in name and '\\' not in name and ':' not in name and name.endswith('.jpg') and split in ('train','val'),'文件名或子集无效')
            require(record['id']==entry['sha256'],f'{name} 原图顺序或摘要不匹配')
            if record['id'] in ['f19a2af7d9ff56397c15b858921feb9da01ab327c586b181e84db242488869b5', '151183ad1fc310555329ea452a299f6c5c2eae9550acee6afe901e574e0307a7', '82f2a93bd70114cbc7e1a8e837e81b4f4e489116517b32f9e1f1a966667f23d6', 'df0b1231b668eb133c49874d86bf61bfa2db743d14297c143b93fd9caa4de2fd', 'd4b8aa59bf4479f098c1769a79246ee48e4d5438f0f3457e04bf416b26768800', '2ab23936547569c9e66aafa6c1a01459ed37297c2306c97bab0d7beaa180e12f', 'd9a4706a5eca29f63306e29a3e0cc6381f9984fea7c3fb50c878c7b5ef277498', 'be1e588372fa3b16ec9d0dd651441cd996156ffe936a030458f5dbe1a193bc17']:continue
            status=record['status']
            if status in ('未复核','存疑'):continue
            require((status=='已标完' and record['p']) or (status=='已确认空图' and record['p']==[]), f'{name} 标注状态不匹配')
            src=work/'images'/split/name
            require(hashlib.sha256(src.read_bytes()).hexdigest()==entry['sha256'],f'{name} 原图已变动')
            with Image.open(src) as im:require(im.size==(512,512),'图片尺寸不匹配')
            mask=Image.new('L',(512,512),0)
            labels=[]
            for i,poly in enumerate(record['p'],1):
                try:cat,pts=validate(poly)
                except ValueError as e:raise ValueError(f'{name} 第{i}个实例 {e}') from e
                layer=Image.new('L',mask.size,0)
                ImageDraw.Draw(layer).polygon(pts,fill=255)
                conflict=mask.point([0 if k in (0,cat+1) else 255 for k in range(256)])
                region=ImageChops.multiply(conflict,layer).getbbox()
                require(region is None,f'{name} 第{i}个实例和其他类别重叠，冲突区域 {region}，请修改后再导出')
                mask.paste(cat+1,(0,0,512,512),layer)
                labels.append(str(cat)+' '+' '.join(f'{x/512:.9f}' for p in pts for x in p)+'\n')
            for kind in ('images','polygons'):(root/kind/split).mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,root/'images'/split/name)
            (root/'polygons'/split/Path(name).with_suffix('.txt')).write_text(''.join(labels),encoding='utf-8')
            selected.append(entry)
        require(selected,'尚未确认任何整图，不生成空数据集')
        original['items']=selected
        (root/'selection.json').write_text(json.dumps(original,ensure_ascii=False,indent=2),encoding='utf-8')
        shutil.copyfile(args.progress,root/'review.json')
        require(not out.exists(),'输出已存在')
        root.rename(out)
    print(f'已导出 {len(selected)}/144 张候选图片和 YOLO 分割标签到 {out}，未复核或存疑图片已排除。')
    for split in ('train','val'):
        print(split,sum(j['split']==split for j in selected),'张')
    if len(selected)<144:print('这是复核子集。请不要把它当作全量数据报告性能。')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('progress',type=Path)
    parser.add_argument('--work',type=Path,default=Path(__file__).resolve().parent/'review_source')
    parser.add_argument('--out',type=Path,default=Path('checked_v2'))
    try:export(parser.parse_args())
    except (ValueError,TypeError,KeyError,OSError,IndexError) as exc:raise SystemExit('未导出：'+str(exc))
