"""V10. Motion-checked texture and edge-width compensation for a 720p clip.

Work in the native YUV samples. Nothing from another generation, no inserted
frames, and no learned textures. Noise and line contrast are separate controls.
"""
from qfinish import main, Path, sys, cv, np, clip, g, small, large, box, tone
from qweave import register
from qdetail import structure
from qstack import flow_compose, refine


def width_gain(y, stable, guard, linear, power, skin, clarity):
    # Normalize focus across strong and weak lines wherever two scales agree
    # about the direction of the contrast. Protect the very strongest rims.
    hi = g(y, .57)
    mid = g(hi, 1.20)
    lo = g(mid, 2.13)
    f = hi-mid
    c = mid-lo
    agreement = box(f*c, 5)
    confidence = g(clip(2.*agreement/(box(f*f+c*c, 5)+.50)), 1.04)
    steep = g(clip((power-4.6)/7.), 1.04)
    support = (.53+.47*stable)*(.59+.41*linear)*(.49+.51*confidence)
    signal = g(clip((power-.67)/1.7), .93)
    strength = guard*signal*support*(1.-skin*.23*(1.-steep))
    # A smooth cap means an edge never jumps abruptly across the threshold.
    x = clarity*strength*((1.35-1.06*steep)*f+(.71-.635*steep)*c)
    cap = 3.85+.40*steep
    return x/np.sqrt(1.+np.square(x/cap))


def relief(frame,left,right,back,forward,strength,clarity,far_left,far_right,link_left,link_right,*,finish=None,grade=None):
    y,uv=frame.y,frame.uv
    bias=tone(y)
    base=y-.93*np.tile(bias,(90,160))
    guard,linear,power=structure(base)
    a=g(base,.77)
    band=a-g(a,2.1)
    energy=box(band*band,5)
    support,mass,dy,speckle=(np.zeros_like(base) for _ in range(4))
    dc,cm=np.zeros_like(uv),np.ones_like(uv)
    for ref,field in ((left,back),(right,forward)):
        if field is None:
            continue
        err,wt,other,cycle=register(base,ref,field)
        detail=err-g(err,2.95)
        b=g(detail,.77)
        b=b-g(b,2.1)
        total=energy+box((band+b)**2,5)
        conf=clip((total-box(b*b,5))/(total+1.))
        support+=wt*conf
        mass+=wt
        # Favour coherent small differences. Big colour / occlusion changes
        # get negligible influence on the central sample.
        dy+=wt*detail/np.sqrt(1.+(detail/6.4)**2)
        speckle+=wt*np.minimum(np.abs(detail),3.)
        other=other-uv
        cweight=cycle[...,None]*np.exp(-other**2/34.)
        cm+=cweight
        dc+=cweight*other
    stable=g(clip(.60*support),1.29)
    err=g(clip(.89*speckle/(.6+mass)),1.10)
    cb,cr=cv.split(uv)
    skin=g(large(clip((cr-128.)/8.)*clip((166.-cr)/13.)*
                 clip((141.-cb)/16.)*clip((cb-79.)/22.)),2.14)
    bright=clip((y-15.)/21.)*clip((235.-y)/22.)
    soft=g((1.-guard)*bright,1.08)
    # Keep a contribution from each well-aligned neighbour on lines,
    # including edges on which simple confidence masks tend to flutter.
    temp=dy/(.54+mass)*clip(strength*(1.13-.32*guard-.09*stable))
    quiet=.32+.14*err
    broad=g(a,3.48)-a
    deblock=(.11+.063*skin)*broad*np.exp(-(broad/5.6)**2)
    target=base+temp+strength*soft*(1.-.78*stable)*(quiet*(a-base)+deblock)
    colour=uv+min(strength,1.)*dc/cm
    resid=g(colour,2.29)-colour
    c=small(soft*(.67+.145*skin)*(1.-.32*stable))[...,None]
    colour+=strength*(c*resid*np.exp(-(resid/5.0)**2)+.09*(g(colour,.84)-colour))
    if back is not None and forward is not None:
        pairs=((2,(left,back),(right,forward)),
               (1,(far_left,flow_compose(back,link_left)),(far_right,flow_compose(forward,link_right))))
        target,colour=refine(frame,pairs,target,colour,soft,guard,skin,stable)
    if finish is not None:
        target,colour,inc=finish(target,colour,stable,guard,linear,power,skin,soft,err,clarity)
    else:
        inc=width_gain(target,stable,guard,linear,power,skin,clarity)
    out=np.clip(target+inc,cv.erode(target,None)-.17,cv.dilate(target,None)+.17)
    if grade is not None:
        out,colour=grade(out,colour)
    raw=b''.join(np.rint(np.clip(ch,0.,255.)).astype(np.uint8).tobytes()
                 for ch in (out,colour[:,:,0],colour[:,:,1]))
    return raw,float(abs(out-y).mean()),float(abs(colour-uv).mean()),float(np.std(bias))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=relief,method='motion-relief-v10',five=True)
