"""Local motion-aware 720p finishing v2. No retiming, still images or synthesis.
Reconstruct weak lines only from aligned neighbourhoods and reject suspected disocclusions.
"""
from qfinish import (main,Path,sys,cv,np,clip,tone,mag,g,box,small,large,aligned)
def structure(y):
    lo=g(y,.74)
    a=cv.Sobel(lo,-1,1,0,scale=.125);b=cv.Sobel(lo,-1,0,1,scale=.125)
    x=g(a*a,1.25);z=g(b*b,1.25);q=g(a*b,1.25)
    power=x+z
    linear=np.sqrt((x-z)**2+4*q*q)/(power+.15)
    strength=np.sqrt(power)
    signal=clip((strength-.7)/3.3)
    confidence=clip((strength-1.35)/5.5+linear*signal*1.1)
    confidence=np.maximum(confidence,clip((mag(g(y,1.3))-1.15)/4.6))
    return g(clip(confidence),.9),linear,strength
def detail(frame,l,r,f,gflow,strength,clarity):
    y=frame.y;uv=frame.uv
    bias=tone(y)
    base=y-.80*np.tile(bias,(90,160))
    # Directional signal near hair strands, eyelashes and edges. Less confidence on isolated pinpricks.
    guard,linear,power=structure(base)
    g1=g(base,.78);g2=g(g1,1.35);g3=g(g2,3.1)
    band=g1-g2
    acc=np.zeros_like(y);lap=np.zeros_like(y);w=np.ones_like(y)
    cacc=np.zeros_like(uv);cw=np.ones_like(uv)
    for ref,field in ((l,f),(r,gflow)):
        if field is None:continue
        ay,auv,reliable=aligned(ref,frame,field)
        dy=ay-base;dc=auv-uv
        # Reduce sensitivity to global brightness changes and follow local subpixel motion.
        hp=dy-g(dy,2.9)
        weight=large(reliable)*np.exp(-box(np.minimum(dy*dy,196),3)/88-(hp*hp)/89)
        acc+=np.clip(hp,-8,8)*weight
        lap+=np.abs(hp)*weight
        w+=weight
        weight=reliable[:,:,None]*np.exp(-(dc*dc)/48)
        cacc+=dc*weight;cw+=weight
    cb,cr=cv.split(uv)
    warm=large(clip((cr-127)/9)*clip((167-cr)/14)*clip((139-cb)/13)*clip((cb-83)/18))
    warm=g(warm,2.15)
    surface=g((1-guard)*clip((y-16)/17)*clip((235-y)/19),1.0)
    # Only remove texture that is not consistent across frames. Keep control in subpixel regions.
    instability=clip(lap/(w+.1)*.69)
    t=acc/w*clip(strength*(.90-.57*guard))
    d1=surface*(.25+.18*warm+.16*instability)*(g1-base)
    d2=surface*(.13+.30*warm)*np.exp(-((base-g3)/7.)**2)*(g3-g1)
    v=base+t+strength*(d1+d2)
    coherent=guard*(.46+.54*linear)*clip((power-.52)/2.8)
    hi=g(v,.52)-g(v,1.36)
    # Bound enhancement to the local luma range to prevent a ringing halo.
    inc=clarity*coherent*(hi*.52+(g2-g3)*.16)
    lo=cv.erode(base,None);high=cv.dilate(base,None)
    v=np.clip(v+np.clip(inc,-4.8,4.8),lo-.7,high+.7)
    colour=uv+(cacc/cw)*min(strength,1.)
    low=g(colour,2.45)
    comp=small(surface*(.60+.20*warm))[:,:,None]*np.exp(-((colour-low)/5.7)**2)
    c=colour+strength*(comp*(low-colour)+.06*(g(colour,.78)-colour))
    channels=[np.rint(np.clip(x,0,255)).astype(np.uint8).tobytes() for x in (v,c[:,:,0],c[:,:,1])]
    return b''.join(channels),float(np.mean(np.abs(v-y))),float(np.mean(np.abs(c-uv))),float(np.std(bias))
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),cleaner=detail,method='directional-v2')
