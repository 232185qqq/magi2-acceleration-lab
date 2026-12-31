"""Separate temporal pumping and camera motion from frame-level detail.

Use every decoded YUV frame, including all four phases of the causal VAE.
Only compare adjacent frames with reliable round-trip optical flow. Cuts,
uncertain matches, and final repeated frames are intentionally excluded.
"""
import sys,json
from pathlib import Path
from qaudit import open_frames,load_frame,digest
from qfinish import FULL,HALF,small,large,warp,g,box,mag,cv,np

def motion(a,b):
    distance = cv.absdiff(a.thumb,b.thumb).mean()
    if not .23<distance<18.:
        return
    # Previous and current use the same decoded colour basis.
    f=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    forward=f.calc(a.thumb,b.thumb,None)
    xy=HALF+forward
    back=f.calc(b.thumb,a.thumb,None)
    err=forward+warp(back,xy)
    keep=(np.square(err).sum(axis=2)<.65)&(xy[:,:,0]>2)&(xy[:,:,1]>2)&(xy[:,:,0]<637)&(xy[:,:,1]<357)
    valid=large(keep.astype('f'))>.99
    field=FULL+2*large(forward)
    y=a.y
    v=warp(b.y,field)
    error=y-v
    h=g(y,.71)
    m=g(y,1.46)
    detail=h-m
    grad=mag(m)
    static=valid&(abs(g(error,3.25))<3.4)&(box(abs(error),3)<6.5)
    floor=(y>25)&(y<227)&(grad<1.8)&(mag(g(y,3.25))<1.7)&(box(np.minimum(mag(h),12.),5)<2.0)
    flat=floor&static
    firm=(grad>5.8)&(grad<40.)&static
    delicate=static&(grad>1.85)&(grad<5.80)
    if min(8000,flat.sum())<8000 or min(firm.sum(),delicate.sum())<900:
        return
    residual=abs(error-g(error,2.2))
    def mean(z):return round(float(z.mean()),5)
    def level(z,mask):return mean(abs(z[mask]))
    return dict(fine=level(y-h,flat),mid=level(h-g(y,3.5),flat),
                jitter=level(residual,flat),shading=level(g(error,2.3),flat),
                weak=level(detail,delicate),strong=level(detail,firm),
                halo_motion=level(residual,firm),coverage=mean(flat),change=round(distance,3))

def summary(data):
    if len(data)<16:
        return {}
    out={}
    for k in ('fine','mid','jitter','shading','strong','weak','halo_motion'):
        groups=[[x[k] for x in data if x['i']%4==n] for n in range(4)]
        if min(map(len,groups))<3:
            continue
        med=[round(float(np.median(x)),4) for x in groups]
        # Remove local trends by dividing by the surrounding 9-frame window.
        index={x['i']:x[k] for x in data}
        seasonal=[[] for _ in range(4)]
        for n,v in index.items():
            values=[index.get(p) for p in range(n-4,n+5)]
            if None not in values:
                seasonal[n%4].append(v/max(.001,float(np.mean(values))))
        if min(map(len,seasonal))<2:continue
        cycle=[round(float(np.median(x)),5) for x in seasonal]
        out[k]={'value':round(float(np.median([x[k] for x in data])),4),
                'phase':med,'phase_relative':cycle,'spread_pct':round(100*(max(cycle)-min(cycle)),2)}
    return out

def review(p):
    src=open_frames(p)
    rows=[]
    try:
        prev=load_frame(src)
        for i in range(1,250):
            current=load_frame(src)
            if 24<=i<115 or 137<=i<246:
                r=motion(current,prev)
                if r:rows.append(dict(i=i,**r))
            prev=current
    finally:
        src.stdout.close()
        ok=src.wait()
    assert ok==0
    out={'sha':digest(p),'all':summary(rows),'wide':summary([x for x in rows if x['i']<115]),
         'close':summary([x for x in rows if x['i']>=137]),'data':rows}
    p.with_suffix('.cycle.json').write_text(json.dumps(out,indent=1),'utf8')
    print(p.stem,len(rows),[(k,v['value'],v['spread_pct']) for k,v in out['close'].items()],flush=True)

if __name__=='__main__':
    for f in sys.argv[1:]:
        review(Path(f))
