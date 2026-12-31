"""V28. Repair quantisation bands along soft gradients in the close shot.

Leave specular lines, fast action and the wide camera unchanged. Along the
estimated tangent the signal can be smoothed without broadening the slope.
Keep weak aligned detail where the base reduced it, never boost it twice.
"""
from qfinish import main,Path,sys,cv,np,clip,g,small,large,box,warp,FULL
from qplanes import split,build as wide
from qstrand import hold
from qplate import correct
from qfibre import guides,subband


def tangent(y):
    # Gradient on a broad guide, so that an isolated 1px defect is never
    # treated as a reliable normal. Suppress the response at junctions.
    coarse=g(y,2.12)
    gx=cv.Sobel(coarse,-1,1,0,scale=.125)
    gy=cv.Sobel(coarse,-1,0,1,scale=.125)
    power=cv.magnitude(gx,gy)
    dx,dy=-gy,gx
    jxx,jxy,jyy=box(dx*dx,7),box(dx*dy,7),box(dy*dy,7)
    agree=cv.magnitude(jxx-jyy,2.*jxy)/(jxx+jyy+.064)
    direction=cv.merge((dx,dy))/(np.maximum(power,.35)[...,None])
    delta=g(y,.71)
    v=(warp(delta,FULL-direction*2.3)+warp(delta,FULL+direction*2.3))*.5
    t=(warp(delta,FULL-direction*4.25)+warp(delta,FULL+direction*4.25))*.5
    a,b=v-delta,t-delta
    taper=clip((agree-.34)/.55)*clip((power-.24)/.41)*clip((5.-power)/2.7)
    weight=taper*clip((a*b+.21)/.61)*np.exp(-np.square(b)/47.)
    return g(weight,.73)*(.65*a+.35*b)


def change(cur,left,right,back,forward,y,uv,skin,soft,stable,guard,linear):
    if back is None or forward is None:
        return y,uv
    a,ua,pa=guides(cur,left,back)
    b,ub,pb=guides(cur,right,forward)
    w=np.sqrt(pa*pb)
    middle=.5*(a+b)
    gain=subband(y)
    raw=subband(cur.y)
    confidence=clip((box(a*b,5)*2.-.2)/(box(a*a+b*b,5)+.04))
    pace=large(g(w,.82))
    support=confidence*clip((raw*middle-.14)/.9)*pace
    missing=np.sign(raw)*np.maximum(0.,np.minimum(abs(raw),1.10*abs(middle))-np.sign(raw)*gain)
    inc=support*(.95-.52*skin)*missing
    inc=inc/np.sqrt(1.+np.square(inc/1.10))
    # Remove the *induced* ridges first. The source may have a legitimate
    # beauty mark or a light reflection, so cap additional smoothing.
    shape=tangent(y)
    added=g(y-cur.y,.83)
    created=clip((-.20*shape*(added-g(added,3.6))+.02)*4.)
    flat=g(1.-guard,.95)
    window=(.22+.78*flat)*(.18+.82*skin)*pace*(1.-.41*linear*stable)
    corr=shape*(.28+.58*created)*window
    y=y+inc+corr/np.sqrt(1.+np.square(corr/1.38))
    # Restrained chroma correction in the same aligned regions. Avoid
    # crossing from one hue into another on a moving wing or a gemstone.
    mid=.5*(ua+ub)
    local=g(mid-uv,.86)
    near=g(mid-cur.uv,.86)
    fade=w*small((.32+.68*soft)*(1.-.75*guard))
    fade*=np.exp(-box(np.square(ua-ub).sum(-1),3)/8.3)
    chroma=np.minimum(abs(near),abs(local))*np.sign(local)
    chroma*=clip(near*local*3.)*g(fade,.58)[...,None]
    return y,uv+.54*chroma/np.sqrt(1.+np.square(chroma/1.8))


def build(start,after):
    base=wide(start,after)
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        args=(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r)
        if index<after+2:
            return base(*args,index=index)
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            return change(cur,left,right,back,forward,y,uv,skin,soft,stable,guard,linear)
        return correct(*args,polish=finish)
    return render


if __name__=='__main__':
    p=Path(sys.argv[1])
    a,b=split(p)
    main(p,Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=build(a,b),method='tangent-light-v28',
         five=True,crf=5,indexed=True,independent_at=b)
