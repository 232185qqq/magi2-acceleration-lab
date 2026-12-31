"""V19. Reduce warm tonal islands, keep directed texture, stabilize contrast."""
from qbalance import Path, sys, cv, np, main, structure, tone, integrate
from qbalance import flow_compose, shutter, shoulders, large, small, g, box, clip
from qeven import even
from qfocus import narrow


def correct(frame,left,right,back,forward,strength,clarity,far_left,far_right,link_left,link_right,*,polish=None):
    y,uv = frame.y,frame.uv
    bias = tone(y)
    base = y-.9*np.tile(bias,(90,160))
    guard,linear,power = structure(base)
    cb,cr = cv.split(uv)
    skin = g(large(clip((cr-127.)/8.)*clip((166.-cr)/13.)*
                   clip((144.-cb)/17.)*clip((cb-79.)/22.)),2.2)
    soft = g((1.-guard)*clip((y-15.)/21.)*clip((235.-y)/22.),1.19)
    refs = (((left,back),(right,forward)),
            ((far_left,flow_compose(back,link_left)),(far_right,flow_compose(forward,link_right))))
    guide,colour,stable,err = integrate(frame,base,refs,strength,soft,guard)
    # Chroma noise is especially prominent along the darker cheek and nose.
    # Reduce it at two scales without averaging across strong colour contrast.
    diffuse = g(soft*(.36+.64*skin)*(1.-.78*linear*stable),1.41)
    c = g(colour,1.24)
    hi = colour-c
    mid = c-g(c,3.28)
    weight = small(diffuse)[...,None]
    colour -= weight*(.45*hi+.30*mid)/np.sqrt(1.+.104*np.square(hi+mid))
    # Suppress only low amplitude unevenness in poorly oriented regions.
    # Threshold on patch energy, with a gradual transition rather than a
    # per-pixel noise decision.
    signal = g(guide,.85)
    medium = g(signal,2.86)
    band = signal-medium
    variance = g(box(np.square(band),7),1.45)
    weight = diffuse*clip((3.05-power)/2.15)*(.63+.37*skin)
    weight *= (1.-.66*linear)*clip((variance-.11)/.73)/(1.+np.square(variance/12.))
    grain = guide-signal
    guide -= weight*(.33*band+.31*grain)/(1.+np.square(band/5.9))
    # Separately control the edges. Around a real inflection the image
    # has room to move, while the values on the two sides are constrained.
    clean,colour,edge = even(guide,colour,stable,guard,linear,power,skin,soft,err,clarity)
    motion = shutter(clean,back,forward,stable,guard,linear,power,skin,err)
    restore = narrow(clean,stable,guard,linear,power,skin)
    scale = .72+.18*stable
    inc = shoulders(clean,scale*edge+.82*motion+.7*restore)
    lo,hi = cv.erode(clean,None),cv.dilate(clean,None)
    margin = np.where(inc>0.,hi-clean,clean-lo)
    inc /= np.sqrt(1.+np.square(inc/(.05+.91*margin)))
    out = np.clip(clean+inc,lo,hi)
    if polish is not None:
        out,colour = polish(out,colour,guide,skin,soft,stable,guard,linear)
    raw = b''.join(np.rint(np.clip(ch,0.,255.)).astype('uint8').tobytes()
                   for ch in (out,colour[:,:,0],colour[:,:,1]))
    return raw, float(abs(out-y).mean()), float(abs(colour-uv).mean()), float(np.std(bias))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=correct,method='surface-v19',five=True)
