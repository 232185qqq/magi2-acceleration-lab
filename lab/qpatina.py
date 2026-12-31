"""V33. Keep fine lines, remove excess local contrast in diffuse transitions.

The output is derived from the Wan and Turbo estimates of one latent. No
added texture or noise. Check for consistent, *low amplitude* lines on
both sides of a frame before returning the attenuated part of that band.
Reduce steep shoulders of already enhanced edges using the same frame.
"""
from qdual import dual,Path,sys,limit
from qporcelain import soft_light
from qplanes import build as wide
from qplate import correct
from qstrand import hold
from qreveal import lift
from qfinish import cv,np,g,box,clip,mag,large,warp,FULL,HALF


def mid(y):
    y1=g(y,.91)
    return y1-g(y1,2.35)


def neighbor(cur,ref,route):
    f,b=route
    dest=HALF+f
    err=np.square(f+warp(b,dest)).sum(-1)
    delta=warp(ref.thumb,dest).astype('f')-cur.thumb
    ok=(dest[...,0]>3)&(dest[...,0]<636)&(dest[...,1]>3)&(dest[...,1]<356)
    trust=ok*np.exp(-1.1*err-box(delta*delta,5)/88.)
    return warp(mid(ref.y),FULL+2*large(f)),trust


def restore(frame,y,skin,linear,soft,stable,left,right,back,forward,close):
    # Lower the excess gradient over 1 to 5 pixels. Keep near-pixel
    # accents which affect the perception of a lash or the rim of a wing.
    raw=frame.y
    a=g(raw,1.)
    s=g(y,1.)
    source=a-g(a,3.84)
    target=s-g(s,3.84)
    gain=target-source
    high=box(source*source,7)
    slope=mag(a)
    ridge=g(clip((high-1.7)/14.)*(.64+.36*linear),1.18)
    more=clip((gain*target+.08)/.65)
    alpha=.48 if close else .69
    change=alpha*(.34+.66*ridge)*more*gain
    toned=y-limit(change,2.88)
    if back is None or forward is None:
        return toned
    p,u=neighbor(frame,left,back)
    q,v=neighbor(frame,right,forward)
    f=mid(raw)
    # Subtract the local mean. A large smooth ramp should not be treated
    # as detail just because it has high temporal correlation.
    p-=box(p,9)
    q-=box(q,9)
    f-=box(f,9)
    ep,eq,ef=(box(t*t,7) for t in (p,q,f))
    corr=lambda t,w,et,ew:2.*box(t*w,7)/(et+ew+.055)
    sure=np.minimum(corr(p,q,ep,eq),np.minimum(corr(f,p,ef,ep),corr(q,f,eq,ef)))
    valid=clip((sure-.35)/.44)*large(np.sqrt(u*v))
    area=(.42+.58*soft)*clip((ef-.073)/.58)/(1.+np.square(ef/11.))
    area*=clip((7.7-slope)/4.)*(.45+.55*stable)
    # The centre determines both sign and maximum amplitude. The estimate
    # cannot include any new line that only occurs in neighbouring frames.
    band=mid(toned)
    sign=np.sign(f)
    supported=clip(2.3*p*q)*clip(1.6*f*(p+q))
    common=np.minimum(np.abs(f),1.25*np.minimum(np.abs(p),np.abs(q)))
    relief=cv.max(common-sign*(band-box(band,9)),0.)
    relief=np.minimum(relief,common)*supported*sign
    accent=1.22 if close else .84
    return toned+limit(accent*g(valid*area,1.01)*relief,1.47)


def build(start,after):
    guard_cut=wide(start,after)
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        args=(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r)
        if start-2<=index<after+2:
            return guard_cut(*args,index=index)
        close=index>=after+2
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            if close:
                y=soft_light(cur.y,y,skin,linear,stable,relief=1.,matte=.18)
            else:
                y=lift(cur,left,right,back,forward,y,guide,guard,linear,stable,skin)
            return restore(cur,y,skin,linear,soft,stable,left,right,back,forward,close),uv
        return correct(*args,polish=finish)
    return render


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=build,method='paired-mid-range-v33')
