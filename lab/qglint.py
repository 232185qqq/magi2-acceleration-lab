"""V39. Separate a moving wide shot from a lit portrait.

Sharpen only broad, monotone transitions seen consistently on both sides of
the current frame. Measure the profile on its normal, never along the motion
vector. No neighbour supplies colour or a replacement feature. The close
shot keeps V38 exactly and the edit is left alone.
"""
from qpetal import Path, sys, dual, build, edge, polish
from qreveal import agreement, warp, FULL
from qsatin import cv, np, g, clip, box, large, limit


def profile(y, raw, support):
    guide = g(raw, .88)
    gx = cv.Sobel(guide, -1, 1, 0, scale=.125)
    gy = cv.Sobel(guide, -1, 0, 1, scale=.125)
    m = cv.magnitude(gx, gy)
    scale = 1./np.maximum(m, .8)
    normal = cv.merge([gx*scale, gy*scale])
    up = warp(guide, FULL + 2.36*normal) - guide
    down = guide - warp(guide, FULL - 2.36*normal)
    # Require at least two stops on each side of the ramp. A false-colour
    # boundary with no measurable luma slope cannot become a new contour.
    span = up + down
    monotone = clip((np.minimum(up, down)-.6)/3.8)
    dx,dy,dp = box(gx*gx,5),box(gy*gy,5),box(gx*gy,5)
    coherence = cv.magnitude(dx-dy, 2.*dp)/(dx+dy+.56)
    broad = clip((.435 - m/np.maximum(span,1.))/.122)
    energy = clip((span-10.)/25.)*clip((m-1.7)/3.8)
    weight = support*energy*monotone*broad*clip((coherence-.42)/.48)
    curve = .5*(down-up)
    confirm = (guide-g(guide,1.51))*curve
    gain = g(weight*clip((confirm+.04)/1.6), .58)
    # Bound both the magnitude and the profile change. No enhancement at
    # a local extremum, at clipping, or on the lip of an isolated thin line.
    hi = warp(y, FULL + normal)-y
    lo = y-warp(y, FULL - normal)
    room = np.maximum(0.,np.minimum(hi,lo))
    cap = np.minimum(.42*room, 4.1)
    return y+np.minimum(cap,np.maximum(-cap,limit(.83*curve*gain,3.88)))


def make(first, last):
    def wide(y,uv,skin,cur,left,right,back,forward,*args):
        y,uv = polish(y,uv,skin,cur,left,right,back,forward,*args)
        if back is None or forward is None:
            return y,uv
        l,vl = agreement(cur,left,back)
        r,vr = agreement(cur,right,forward)
        movement = clip((vl+vr-.38)/2.9)
        weight = np.sqrt(l*r)*(.43+.57*movement)
        valid = clip(large(g(weight,.73))/.85)*(1.-.15*skin)
        return profile(y,cur.y,valid),uv
    early = build(first,last,edge=edge,rest=wide)
    late = build(first,last,edge=edge,rest=polish)
    def render(*args,index):
        fn = early if index < first-2 else late
        return fn(*args,index=index)
    return render


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=make,method='paired-wide-profile-v39')
