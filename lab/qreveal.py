"""V25. Subpixel edge agreement for the moving, distant subject.

Both neighbouring frames are evidence for the current edge only. Do not
copy a neighbouring colour, face, silhouette, or sample into this estimate.
"""
from qstrand import hold
from qfinish import Path,sys,cv,np,FULL,HALF,main,box,clip,g,large,small,warp
from qplate import correct


def agreement(cur,ref,route):
    forward,reverse=route
    landing=HALF+forward
    cycle=forward+warp(reverse,landing)
    valid=(landing[...,0]>1)&(landing[...,0]<639)&(landing[...,1]>1)&(landing[...,1]<359)
    located=valid*np.exp(-1.46*np.square(cycle).sum(-1))
    a=g(cur.thumb.astype('f'),.66)
    b=warp(g(ref.thumb.astype('f'),.66),landing)
    delta=a-b
    da=a-g(a,1.52)
    db=b-g(b,1.52)
    corr=2*box(da*db,3)/(box(da*da+db*db,3)+.85)
    match=clip((corr-.45)/.51)
    move=cv.magnitude(*cv.split(forward))
    return located*match*np.exp(-box(delta*delta,3)/152.),move


def lift(cur,left,right,back,forward,y,guide,guard,linear,stable,skin):
    if back is None or forward is None:
        return y
    a,u=agreement(cur,left,back)
    b,v=agreement(cur,right,forward)
    moving=clip((u+v-.73)/3.24)
    camera=clip((np.median((u+v)[::5,::5])-1.13)/2.8)
    shift=np.maximum(moving,.86*camera)
    agree=large(g(np.sqrt(a*b)*shift,.87))
    # Curvature of a soft edge along its normal; give the most weight to
    # gradual, contrasty transitions with a stable sign across scales.
    basis=g(guide,.89)
    gx=cv.Sobel(basis,-1,1,0,scale=.125)
    gy=cv.Sobel(basis,-1,0,1,scale=.125)
    norm=cv.magnitude(gx,gy)
    window=np.ones((11,11),np.uint8)
    span=cv.dilate(basis,window)-cv.erode(basis,window)
    wide=clip((.31-cv.dilate(norm,None)/(span+1.))/.135)
    interest=clip((span-11.)/22.)*clip((norm-1.2)/2.15)*guard
    direction=np.stack((gx,gy),axis=-1)*(2.13/np.maximum(norm,1.))[...,None]
    plus=warp(basis,FULL+direction)
    minus=warp(basis,FULL-direction)
    curve=basis-.5*(plus+minus)
    strong=(guide-g(guide,1.57))*curve
    agree*=g(clip(strong*.27+.20),.81)
    weight=agree*wide*interest*(.58+.42*linear)*(.46+.54*stable)*(1.-.19*skin)
    # Do not widen a plateau or introduce a new maximum along this normal.
    rise=warp(y,FULL+.52*direction)-y
    fall=y-warp(y,FULL-.52*direction)
    reached=np.maximum(.0,np.minimum(rise,fall))
    proposed=1.15*curve*g(weight,.74)
    cap=np.minimum(.69*reached+.001,3.70)
    d=proposed/np.sqrt(1.+np.square(proposed/cap))
    return y+d


def render(*args):
    def finish(y,uv,guide,skin,soft,stable,guard,linear):
        y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
        return lift(*args[:5],y,guide,guard,linear,stable,skin),uv
    return correct(*args,polish=finish)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='moving-contours-v25',five=True,crf=5)
