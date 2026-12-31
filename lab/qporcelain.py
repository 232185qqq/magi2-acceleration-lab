"""V30. Limit mid-frequency contrast overshoot in gradual diffuse areas.

Colour and texture from the original decode only. No face template, contour
warping, external textures, or synthesized detail. Suppress false relief in
warm gradients, but retain narrow lines, highlights and resolved eye detail.
"""
from qfinish import main,Path,sys,cv,np,g,box,clip,mag
from qplanes import build as wide,split
from qplate import correct
from qstrand import hold


def soft_light(raw,y,skin,linear,stable,*,relief=.85,matte=.19):
    base = g(raw,.72)
    signal = g(y,.72)
    low = g(base,3.3)
    field = g(signal,3.3)
    # A slowly turning surface can be highly directional. Require paired
    # support from *fine* edges before making it exempt from the limit.
    fine = base-g(base,1.14)
    detail = box(fine*fine,5)
    slope = mag(g(raw,1.21))
    broad = mag(low)
    preserve = clip((detail-.62)/3.6)*(.42+.58*linear*stable)
    warm = g(skin,1.54)
    room = clip((6.6-slope)/3.35)*clip((5.1-broad)/2.46)
    room *= (.085+.915*warm)*(1.-preserve)
    room = g(room,1.17)
    # Take back only the added relief in this band. Suppress a little of
    # the original noise if the same region also has low curvature.
    patch = signal-field
    src = base-low
    gain = (patch-src)*clip((patch*(patch-src)+.07)/.42)
    smooth = 1./(1.+(box(src*src,7)/20.)**2)
    fine_only = (y-signal)*(.13+.08*(1.-stable))*(1.-.8*preserve)
    a = (relief*gain+matte*smooth*src+fine_only)*room
    correction = a/np.sqrt(1.+(a/2.35)**2)
    return y-correction


def build(start,after,*,relief=.85,matte=.19):
    base = wide(start,after)
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        args = (cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r)
        if index<after+2:
            return base(*args,index=index)
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            want=soft_light(cur.y,y,skin,linear,stable,relief=relief,matte=matte)
            return y+min(1.,(index-after-1)/3.)*(want-y),uv
        return correct(*args,polish=finish)
    return render


if __name__=='__main__':
    p=Path(sys.argv[1])
    a,b=split(p)
    main(p,Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=build(a,b),method='diffuse-limit-v30',
         five=True,crf=5,indexed=True,independent_at=b)
