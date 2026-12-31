"""V37. Symmetric checks on slow-changing light in partially flat regions.

Only replace an unconfirmed excursion from the present frame. Account
for the temporal response V36 has already applied before adding anything.
"""
from functools import partial
from qiris import Path,sys,dual,build,edge
from qstack import match,flow_compose
from qsatin import g,small,large,mag,clip,box,np,limit


def residual(a,b):
    # Don't undo any stronger correction in the same direction, or push
    # an opposite correction farther than it was in the raw input.
    return np.sign(a)*np.maximum(0.,np.abs(a)-np.maximum(0.,np.sign(a)*b))


def rest(y,uv,skin,cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r):
    if back is None or forward is None:
        return y,uv
    src=small(cur.y)
    faces=small(skin)
    slope=mag(g(src,.87))
    quiet=g(clip((8.5-slope)/5.7)*(.27+.73*faces),.93)
    # A thin dark line, even in an otherwise flat area, remains local.
    fine=box(np.square(src-g(src,.76)),3)
    quiet=quiet/(1.+np.square(fine/6.7))
    wt=np.zeros_like(src)
    sy=np.zeros_like(src)
    suv=np.zeros_like(uv)
    pairs=[(left,back,right,forward,2.),(far_l,flow_compose(back,link_l),far_r,flow_compose(forward,link_r),1.)]
    for a,ra,b,rb,factor in pairs:
        if ra is None or rb is None:continue
        l,pl,ul=match(src,a,ra)
        r,pr,ur=match(src,b,rb)
        dl=g(l,1.42)
        dr=g(r,1.42)
        agree=np.sqrt(pl*pr)*np.exp(-np.square(dl-dr)/13.)*factor
        # Use both signs. Do not follow a light that is gradually changing
        # or a shadow that is consistently crossing the face.
        same=clip((dl*dr+.05)/.44)
        delta=.5*(dl+dr)
        sy+=agree*same*limit(delta,3.7)
        wt+=agree
        da,db=ul-cur.uv,ur-cur.uv
        mask=clip((da*db+.13)/.9)
        chroma=agree[...,None]*np.exp(-np.square(da-db)/14.)*mask
        suv+=chroma*limit((da+db)*.5,2.6)
    l=sy/(.79+wt)
    l=l-.67*g(l,8.)
    available=g(small(y-cur.y),1.18)
    value=quiet*residual(1.15*l,available)
    value=g(limit(value,1.34),.62)
    delta=suv/(wt[...,None]+1.10)
    tint=residual(g(delta,.82),g(uv-cur.uv,.78))
    tint=g(limit(quiet[...,None]*tint,.86),.57)
    return y+large(value),uv+tint


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=partial(build,edge=edge,rest=rest),
         method='paired-quiet-light-v37')
