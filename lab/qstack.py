"""Five-frame v6: reduce pulsing low-frequency texture with two-way flow.

The centre is unchanged at a cut or disocclusion. For reliable trajectories
use symmetric taps at offsets 1 and 2, with a 2:1 weight ratio. Their sum
with the centre cancels a four-frame pulse in the fully reliable limit.
Only small deviations of broad regions are corrected; retain the central
frame's crisp lines and all of its high-frequency structure.
"""
from qfinish import main,Path,sys,cv,np,clip,g,box,small,large,warp,HALF
from qfacet import restore as preserve


def flow_compose(first,second):
    if first is None or second is None:
        return
    a,b=first
    c,d=second
    return a+warp(c,HALF+a),d+warp(b,HALF+d)


def match(current,reference,field):
    forward,back=field
    target=HALF+forward
    err=forward+warp(back,target)
    valid=(target[:,:,0]>2)&(target[:,:,0]<637)&(target[:,:,1]>2)&(target[:,:,1]<357)
    movement=warp(small(reference.y),target)-current
    spread=box(movement**2,3)
    confidence=valid*np.exp(-1.45*(err**2).sum(-1)-spread/45.-movement**2/30.)
    delta=warp(reference.uv,target)
    return movement,confidence,delta


def refine(frame,pairs,out,colour,soft,guard,skin,stable):
    centre=small(frame.y)
    low=np.zeros_like(centre)
    chroma=np.zeros_like(colour)
    support=np.zeros_like(centre)
    chroma_mass=np.zeros_like(colour)
    for taps,left,right in pairs:
        if left[1] is None or right[1] is None:continue
        prev,w1,c1=match(centre,*left)
        post,w2,c2=match(centre,*right)
        # Requiring both neighbours prevents tails when the butterfly crosses
        # the face. Suppress brightness ramps and broadly shared lighting changes.
        w=np.minimum(w1,w2)*taps
        v=(prev+post)*.5
        low+=w*np.clip(v,-4.,4.)
        support+=w
        uv1=c1-frame.uv
        uv2=c2-frame.uv
        weight=w[...,None]*np.exp(-(uv1**2+uv2**2)/32.)
        chroma+=np.clip(.5*(uv1+uv2),-3.,3.)*weight
        chroma_mass+=weight
    # At confidence 1: two taps of weight 2, two taps of weight 1, centre 2.
    low=g(low,1.06)/(1.+g(support,1.06))
    low=low-.68*g(low,6.7)
    sw=soft*(.98-.22*stable)*(.88+.12*skin)
    out=out+np.clip(large(low)*sw,-2.2,2.2)
    dc=g(chroma,.99)/(1.+g(chroma_mass,.99))
    dc=dc-.7*g(dc,5.8)
    colour=colour+np.clip(dc*small(soft*(.7-.23*stable))[...,None],-1.,1.)
    return out,colour


def stack(frame,left,right,back,forward,strength,clarity,far_left,far_right,link_left,link_right):
    pairs=((2,(left,back),(right,forward)),(1,(far_left,flow_compose(back,link_left)),
                                            (far_right,flow_compose(forward,link_right))))
    def post(*args):
        if back is None or forward is None:return args[0],args[1]
        return refine(frame,pairs,*args)
    return preserve(frame,left,right,back,forward,strength,clarity,post)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=stack,method='symmetric-pulse-v6',five=True)
