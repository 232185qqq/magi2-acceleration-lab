"""V5 line enhancement, with motion-normalized gain and guarded skin texture.

Stabilize the middle frequencies before the correction, then prefer weak
contours that agree across time. Use no external textures, AI or optical cuts.
"""
from qfinish import main,Path,sys,cv,np,clip,tone,g,box,small,large,aligned
from qdetail import structure
from qprism import phase_support


def restore(frame,left,right,back,forward,strength,clarity,refine=None):
    y, uv = frame.y, frame.uv
    bias = tone(y)
    base = y-.86*np.tile(bias,(90,160))
    guard,linear,power = structure(base)
    h = g(base,.73)
    mid = g(h,1.35)
    broad = g(mid,3.25)
    band = h-broad
    energy = box(band*band,5)
    change,mass,support,variation = (np.zeros_like(y) for _ in range(4))
    delta,masses = np.zeros_like(uv),np.ones_like(uv)
    for ref,field in ((left,back),(right,forward)):
        if field is None:
            continue
        other,rgb,trust = aligned(ref,frame,field)
        diff = other-base
        err = diff-g(diff,3.0)
        keep = large(trust)
        stable = phase_support(band,g(other,.73)-g(other,3.58),energy,5)
        support += keep*stable
        movement = box(np.minimum(diff*diff,225.),3)
        weight = keep*np.exp(-movement/81.-err*err/66.)
        variation += weight*np.abs(err)
        change += weight*np.clip(err,-6.4,6.4)
        mass += weight
        dc = rgb-uv
        gain = trust[...,None]*np.exp(-dc*dc/49.)
        delta += gain*dc
        masses += gain
    stable = g(clip(support*.55),1.8)
    transient = g(clip(.77*variation/(.8+mass)),1.25)
    ridge = guard*(.23+.77*linear)
    w = clip((y-15.)/20.)*clip((235.-y)/20.)
    soft = g((1.-guard)*w,1.)
    cb,cr = cv.split(uv)
    skin = g(large(clip((cr-128.)/10.)*clip((167.-cr)/14.)*
                   clip((144.-cb)/18.)*clip((cb-80.)/20.)),2.3)
    # Accept a little more temporal help on low-detail areas. Quench individual
    # warm speckles without taking detail that is recoverable on both sides.
    temporal = change/(.88+mass)*clip(strength*(1.08-.76*guard-.15*stable))
    dust = (.28+.16*transient)*(h-base)
    cloud = (.135+.125*skin)*np.exp(-((h-broad)/7.2)**2)*(broad-h)
    target = base+temporal+strength*soft*(1.-.67*stable)*(dust+cloud)
    # Gain is nearly independent of the per-frame confidence on stronger rims,
    # where confidence flicker can be mistaken for a moving edge. Temper the
    # high band and amplify low-contrast, aligned directions rather than halos.
    strong = g(clip((power-4.5)/5.5),1.)
    line = g(clip((power-.64)/2.25),.82)
    clean = g(target,.57)
    midband = clean-g(target,1.33)
    coherent = .70+.30*stable
    sharp = (.83-.235*strong)*midband+(.39-.22*strong)*(mid-broad)
    weight = ridge*line*(.64+.36*coherent)*(.82+.18*stable+.15*strong)
    weight *= 1.-.24*skin*(1.-strong)
    gain = clarity*weight*sharp
    peak = 4.30+1.75*strong
    out = np.clip(target+np.clip(gain,-peak,peak),cv.erode(target,None)-.25,cv.dilate(target,None)+.25)
    colour = uv+min(1.,strength)*delta/masses
    resid = g(colour,2.5)-colour
    mix = small(soft*(.70+.13*skin)*(1.-.24*stable))[...,None]
    colour += strength*(mix*resid*np.exp(-(resid/5.6)**2)+.08*(g(colour,.77)-colour))
    if refine is not None:
        out,colour=refine(out,colour,soft,guard,skin,stable)
    raw = b''.join(np.rint(np.clip(p,0.,255.)).astype(np.uint8).tobytes() for p in (out,colour[:,:,0],colour[:,:,1]))
    return raw,float(np.abs(out-y).mean()),float(np.abs(colour-uv).mean()),float(np.std(bias))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=restore,method='line-consistency-v5')
