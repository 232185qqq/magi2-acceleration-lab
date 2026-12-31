"""V27. Keep the fine texture which survives motion on both sides of a frame.

The two neighbours only locate reliable texture and changing chroma. Proof of
detail never uses a generative prior. Luma relief comes from this frame alone.
The wide shot and around-cut behaviour are intentionally the same as in V26.
"""
from qfinish import main,Path,sys,cv,np,clip,g,small,large,box,warp,FULL,HALF
from qplanes import split,build as wide
from qstrand import hold
from qplate import correct


def subband(y):
    return g(y,.61)-g(y,1.48)


def guides(cur,ref,route):
    f,b=route
    k=HALF+f
    valid=(k[...,0]>2)&(k[...,0]<637)&(k[...,1]>2)&(k[...,1]<357)
    error=np.square(f+warp(b,k)).sum(-1)
    diff=cur.thumb.astype('f')-warp(ref.thumb.astype('f'),k)
    w=valid*np.exp(-error*1.55-box(diff*diff,3)/57.)
    # Analyse a narrow band before projection, avoiding cross-frequency
    # leakage from a displacement field with changing direction.
    fine=warp(subband(ref.y),FULL+2*large(f))
    return fine,warp(ref.uv,k),w


def reflect(cur,left,right,back,forward,y,colour,skin,soft,stable,guard,linear):
    if back is None or forward is None:
        return y,colour
    a,ua,pa=guides(cur,left,back)
    b,ub,pb=guides(cur,right,forward)
    w=np.sqrt(pa*pb)
    # Require alignment between all THREE pairs, not simply with an
    # average that could conceal a transient edge or an occlusion.
    f=subband(cur.y)
    e=box(f*f,5)
    ea=box(a*a,5)
    eb=box(b*b,5)
    sa=2.*box(a*f,5)/(e+ea+.16)
    sb=2.*box(b*f,5)/(e+eb+.16)
    sab=2.*box(a*b,5)/(ea+eb+.16)
    score=clip((np.minimum(sa,sb)-.38)*1.97)*clip((sab-.23)*1.92)
    # Restore faint, consistent strands and small-scale surface relief.
    # Do not increase grain in areas with no support, or extend strong
    # edges past an existing local extremum.
    trust=large(w)*score*clip((e-.14)/.47)/(1.+np.square(e/10.4))
    reference=g(trust*(.80+.20*linear)*(.92-.28*guard),.86)
    change=reference*(.50*f+.32*subband(cur.y-y))
    lower=cv.erode(y,None)
    upper=cv.dilate(y,None)
    room=np.where(change>0.,upper-y,y-lower)
    cap=np.minimum(1.48,.56*room+.001)
    y=y+change/np.sqrt(1.+np.square(change/cap))
    # Correct isolated chroma pulses. Both temporal directions must
    # agree on polarity. Always reject rapid colour changes, fine coloured
    # edges, or inconsistent motion, even if luma remains nearly constant.
    cur_uv=cur.uv
    l,m=g(ua-cur_uv,1.05),g(ub-cur_uv,1.05)
    both=clip((l*m-.045)/.61)
    fade=g(w,.76)*small(soft*(.57+.43*skin)*(1.-.7*guard))
    fade*=np.exp(-box(np.square(l-m).sum(-1),3)/5.6)
    pulse=.5*(l+m)
    pulse-=.58*g(pulse,4.)
    left_to_move=g(.5*(ua+ub)-colour,.93)
    # Correct only the portion the base filter did not already remove.
    inc=np.sign(pulse)*np.minimum(abs(pulse),abs(left_to_move))
    inc*=both*clip(pulse*left_to_move*3.)*fade[...,None]
    return y,colour+.48*inc/np.sqrt(1.+np.square(inc/1.80))


def build(start,after):
    base=wide(start,after)
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        args=(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r)
        if index<after+2:
            return base(*args,index=index)
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            return reflect(cur,left,right,back,forward,y,uv,skin,soft,stable,guard,linear)
        return correct(*args,polish=finish)
    return render


if __name__=='__main__':
    p=Path(sys.argv[1])
    a,b=split(p)
    main(p,Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=build(a,b),method='three-frame-detail-v27',
         five=True,crf=5,indexed=True,independent_at=b)
