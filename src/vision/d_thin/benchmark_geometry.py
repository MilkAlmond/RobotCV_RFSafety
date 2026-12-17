"""Synthetic measurement tests independent of camera or learned model."""
from pathlib import Path
import csv, json, sys, tempfile
from geometry import np,cv2,profile,describe,sections,skeleton
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src/calib'))
import quantify
ART=ROOT/'artifacts/d_thin_20261217'


def strip(angle,width,offset=0,arc=False):
    y,x=np.mgrid[:200,:200]-99.5
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    a,b=x*c+y*s,y*c-x*s-offset
    if arc:
        return (np.abs(np.hypot(a,b-55)-55)<width/2)&(np.abs(np.arctan2(a,55-b))<50/55)
    return (np.abs(a)<50)&(np.abs(b)<width/2)


def summary(rows):
    valid=[r for r in rows if r['median_px'] is not None]
    def error(key,rs):
        delta=np.array([r[key]-r['width'] for r in rs])
        if not len(delta):
            return None
        return dict(mae=float(abs(delta).mean()),bias=float(delta.mean()),p95=float(np.percentile(abs(delta),95)),
                    worst=float(abs(delta).max()),within_1px=float((abs(delta)<=1).mean()))
    return dict(n=len(rows),with_sections=len(valid),unflagged=sum(not r['flags'] for r in rows),
                bbox_all=error('bbox',rows),bbox_paired=error('bbox',valid),normal=error('median_px',valid))


def main():
    ART.mkdir(parents=True,exist_ok=True)
    rows=[]
    with tempfile.TemporaryDirectory(dir=ART) as folder:
        file=Path(folder)/'probe.png'
        for shape in ['straight','arc']:
            for width in [1,2,3,4,6,8,12]:
                for angle in range(0,91,15):
                    for offset in (0,.25,.5,.75):
                        mask=strip(angle,width,offset,shape=='arc')
                        # Include half-pixel phases without dropping both boundary rows on exact ties.
                        if offset in (0,.5):
                            mask=strip(angle,width,offset+1e-6,shape=='arc')
                        if not cv2.imwrite(str(file),mask.astype(np.uint8)*255):
                            raise IOError(file)
                        original=quantify.mask_stats(file)
                        desc=describe(mask)
                        assert original[0]==desc['area_px']
                        rows.append(dict(shape=shape,width=width,angle=angle,offset=offset,
                                         bbox=original[1],**desc))
    with (ART/'geometry.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out={'all':summary(rows)}
    for shape in ['straight','arc']:
        for label,allowed in [('all',range(1,13)),('sub3',[1,2]),('3plus',[3,4,6,8,12])]:
            out[shape+'_'+label]=summary([r for r in rows if r['shape']==shape and r['width'] in allowed])
    out['strip4']=[(a,describe(strip(a,4))['median_px']) for a in range(0,91,15)]
    # Pixel-level perturbation sensitivity on the exact same nominal 4px masks.
    out['boundary_sensitivity']={}
    kernel=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
    for kind,op in [('erode',cv2.erode),('dilate',cv2.dilate)]:
        vals=[describe(op(strip(a,4).astype('uint8'),kernel))['median_px'] for a in range(0,91,15)]
        out['boundary_sensitivity'][kind]=vals
    empty=np.zeros((120,120),np.uint8)
    assert describe(empty)['median_px'] is None
    assert 'few_sections' in describe(np.eye(4,dtype=np.uint8))['flags']
    assert 'below_3px' in describe(strip(0,2))['flags']
    assert describe(np.ones_like(empty))['median_px'] is None
    assert describe(strip(0,4))['median_px']==4.
    assert abs(describe(strip(45,4))['median_px']-4)<1
    assert describe(strip(0,4,-24)|strip(0,4,24))['flags']==['multiple_components']
    assert np.isnan(sections(empty,np.array([[50,50]]),np.array([[0,1]]))[0])
    assert out['straight_3plus']['normal']['mae']<.6
    assert out['arc_3plus']['normal']['mae']<.6
    (ART/'geometry.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    print('PASS',out['all'],out['strip4'])


if __name__=='__main__':
    main()
