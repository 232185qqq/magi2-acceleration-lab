"""V34. A restrained single-decode option for natural gradients.

Bypass nonlinear edge reshaping. Limit the texture response to a small
signed correction from the central guide, while retaining the input's
low-contrast luma and sharing the established colour estimator.
"""
from qfinish import cv,np,g,box,clip,mag,tone,small,large,main,Path,sys
from qbalance import integrate,structure,flow_compose
from qplanes import split
from qchroma import polish


def accent(guide,stable,linear,skin,close,clarity):
    a=g(guide,.64)
    b=g(a,.91)
    c=g(b,1.38)
    grad=mag(b)
    # A broad blurred silhouette gets a small correction. Fine lines are
    # allowed a little more only when supported in the two finer bands.
    fine=a-b
    medium=b-c
    amount=box(fine*medium,5)
    consistency=clip((amount-.09)/.61)
    room=.74*clip((grad-.83)/3.4)+.26*consistency
    room*=.40+.60*stable
    room*=.60+.40*linear
    use=g(room*(1.-.33*skin),.91)
    flat=clip((2.-grad)/1.6)
    soft=clip((.57-box(fine*fine,5))/.49)
    cap=1.19 if close else 1.54
    add=(clarity/1.26)*use*(.56*fine+.16*medium)
    # Respect the contour of the original optical transition.
    lo,hi=cv.erode(guide,None),cv.dilate(guide,None)
    extra=np.where(add>0.,hi-guide,guide-lo)
    limit=np.minimum(cap,.04+.68*extra)
    add=add/np.sqrt(1.+np.square(add/limit))
    quiet=g((.40+.60*skin)*flat*soft,1.2)
    return guide+add-quiet*(.32*(guide-a)+.20*fine+.09*medium)


def build(start,after,*,planes=False):
    def link(j):
        return j<start or j>after
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        if not link(index): back=None
        if not link(index+1): forward=None
        if not link(index-1): link_l=None
        if not link(index+2): link_r=None
        refs=(((left,back),(right,forward)),
              ((far_l,flow_compose(back,link_l)),(far_r,flow_compose(forward,link_r))))
        raw=cur.y
        bias=tone(raw)
        unpatterned=raw-.86*np.tile(bias,(90,160))
        guard,linear,_=structure(unpatterned)
        cb,cr=cv.split(cur.uv)
        skin=g(large(clip((cr-127.)/8.)*clip((166.-cr)/13.)*
                     clip((144.-cb)/17.)*clip((cb-79.)/22.)),2.2)
        soft=g((1.-guard)*clip((raw-15.)/21.)*clip((235.-raw)/22.),1.19)
        guide,uv,stable,_=integrate(cur,unpatterned,refs,strength,soft,guard)
        close=index>=after
        luma=accent(guide,stable,linear,skin,close,clarity)
        # Chroma has one quarter the samples. Keep its correction independent
        # of the tiny luma enhancement, especially along edges of the tiara.
        _,uv=polish(guide,uv,guide,skin,soft,stable,guard,linear)
        if planes:
            return luma,uv,float(np.std(bias))
        data=b''.join(np.rint(np.clip(p,0.,255.)).astype('uint8').tobytes()
                      for p in (luma,uv[:,:,0],uv[:,:,1]))
        return data,float(abs(luma-raw).mean()),float(abs(uv-cur.uv).mean()),float(np.std(bias))
    return render


if __name__=='__main__':
    p=Path(sys.argv[1])
    a,b=split(p)
    main(p,Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=build(a,b),method='soft-gradient-v34',
         five=True,crf=5,indexed=True,independent_at=b)
