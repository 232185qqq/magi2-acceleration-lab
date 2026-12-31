"""Independent local checks for matched native and accelerated 720p footage.
Output descriptive statistics only. Do not reduce across seeds to a quality score.
"""
import json, sys, hashlib
from pathlib import Path
import cv2 as cv
import numpy as np
from qmetrics import g

def quantile(vals,q=.5):
    return round(float(np.quantile(vals,q)),4) if len(vals)>0 else None

def edge_profile(gray):
    # Estimate a 10-90% edge width only on long, high-contrast, monotone profiles.
    src=gray.astype('f')
    y=g(src,.82)
    dx=cv.Sobel(y,-1,1,0,scale=.125)
    dy=cv.Sobel(y,-1,0,1,scale=.125)
    m=np.hypot(dx,dy)
    x=cv.blur(dx*dx,(7,7))
    z=cv.blur(dy*dy,(7,7))
    q=cv.blur(dx*dy,(7,7))
    coherence=np.hypot(x-z,2*q)/(x+z+.01)
    mask=(m>=9)&(m<=72)&(coherence>.82)&(m>=cv.dilate(m,np.ones((3,3),np.uint8)))
    mask[:8]=False;mask[-8:]=False;mask[:,:8]=False;mask[:,-8:]=False
    py,px=np.nonzero(mask)
    if px.size<10:return {}
    rate=m[py,px,None]
    u=dx[py,px,None]/rate;v=dy[py,px,None]/rate
    j=np.arange(-5,5.01,.25,dtype='f')[None,:]
    profile=cv.remap(src,(px.astype('f')[:,None]+u*j),(py.astype('f')[:,None]+v*j),cv.INTER_LINEAR)
    low=profile[:,:5].mean(axis=1);high=profile[:,-5:].mean(axis=1)
    span=high-low
    valid=(span>50)&(low>9)&(high<248)&(np.abs(np.diff(profile,axis=1)).sum(axis=1)<span*1.12)
    if valid.sum()<14:return {}
    x=(profile[valid]-low[valid,None])/span[valid,None]
    width=np.sum((x>.1)&(x<.9),axis=1)*.25
    return dict(width=quantile(width),sharp_quartile=quantile(width,.25),edges=int(len(width)),
                overshoot=quantile(np.maximum(x.max(axis=1)-1.,-x.min(axis=1)),.85))

def transition(frames,rough):
    # Fraction of the pre-cut image remaining in each transition frame.
    # Mark a blend only if the fit explains a substantial fraction of variance.
    n=rough
    a,b=frames[n-10],frames[n+10]
    mix=b-a
    mask=np.abs(mix)>36
    if mask.mean()<.10:return dict(center=rough,unresolved=True)
    v=mix[mask]
    rows=[]
    for i in range(n-9,n+10):
        z=frames[i][mask]-a[mask]
        t=float(np.median(z/v))
        ratio=float(np.median(np.abs(z-v*t))/np.median(np.abs(v)))
        rows.append([i,round(t,3),round(ratio,3)])
    # Distant shot is still moving, so permit residual image motion. The
    # projected change must be monotone and complete for a plausible blend.
    backwards=sum(max(0.,a[1]-b[1]) for a,b in zip(rows,rows[1:]))
    eligible=backwards<.13 and rows[0][1]<.08 and rows[-1][1]>.92
    candidates=[i for i,t,e in rows if .14<t<.86 and e<.27] if eligible else []
    delta=[(rows[j][1]-rows[j-1][1],rows[j][0]) for j in range(1,len(rows))]
    strength,pos=max(delta)
    return dict(center=rough,index=pos,jump=round(strength,3),overlap=candidates,unresolved=not eligible,rows=rows)

def examine(p):
    cuts=p.with_suffix('.motion.json')
    if not cuts.exists():
        cuts=p.with_name(p.stem.rsplit('-',1)[0]+'-wan.motion.json')
    if cuts.exists():
        top=json.loads(cuts.read_text())['wide'][0]
        centre=top['frame']
    else:centre=125
    frames={}
    rows={'wide':[],'close':[]}
    cap=cv.VideoCapture(str(p))
    assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS)==25
    i=0
    while cap.grab():
        want=i in range(4,105,8) or i in range(150,247,8)
        if want or abs(i-centre)<=10:
            ok,im=cap.retrieve();assert ok
            img=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
            if abs(i-centre)<=10:
                frames[i]=cv.resize(img,(320,180),interpolation=cv.INTER_AREA).astype('f')
            if want:
                r=edge_profile(img)
                if r:rows['wide' if i<120 else 'close'].append(dict(n=i,**r))
        i+=1
    cap.release()
    assert i==250
    result={k:{m:quantile([s[m] for s in seq]) for m in ('width','sharp_quartile','edges','overshoot')} for k,seq in rows.items()}
    result['transition']=transition(frames,centre)
    result['sha']=hashlib.sha256(p.read_bytes()).hexdigest()
    result['samples']=rows
    p.with_suffix('.edges.json').write_text(json.dumps(result,indent=1),'utf8')
    print(p.name,'10-90 px',*[result[k].get('width') for k in ('wide','close')],
          'cut',result['transition'].get('index'),'blend',result['transition'].get('overlap'),flush=True)

if __name__=='__main__':
    cv.setNumThreads(2)
    for path in sys.argv[1:]:examine(Path(path))
