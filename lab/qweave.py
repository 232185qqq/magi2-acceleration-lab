"""v7. Refine half-resolution optical flow on the native sampling grid.

Estimate one regularised Lucas-Kanade increment per neighbourhood. Use the
refined sample for noise suppression only where it better agrees with the
current picture. Do not move the output pixel or synthesize new frames.
"""
from qfinish import main, Path, sys, cv, np, clip, tone, g, box, small, large, warp, FULL, HALF
from qdetail import structure
from qstack import flow_compose, refine


def register(y, ref, field):
    f,b = field
    xy = HALF + f
    cycle = f + warp(b, xy)
    valid = (xy[:,:,0]>2)&(xy[:,:,0]<637)&(xy[:,:,1]>2)&(xy[:,:,1]<357)
    q = valid * np.exp(-1.3*np.square(cycle).sum(-1))
    loc = FULL + 2*large(f)
    early = warp(ref.y, loc)
    d = early - y
    # Subtract the local lighting trend before estimating displacement.
    common = g(.5*(early+y), .78)
    dx = cv.Sobel(common, -1, 1, 0, scale=.125)
    dy = cv.Sobel(common, -1, 0, 1, scale=.125)
    err = np.clip(d-.52*g(d,3.), -14.,14.)
    aa = box(dx*dx,5)+4.0
    bb = box(dy*dy,5)+4.0
    ab = box(dx*dy,5)
    ex,ey = box(dx*err,5),box(dy*err,5)
    det = np.maximum(aa*bb-ab*ab, 15.)
    rx,ry = (ab*ey-bb*ex)/det,(ab*ex-aa*ey)/det
    limit = np.minimum(.92, .64/np.sqrt(rx*rx+ry*ry+.00001))
    corr = loc + cv.merge((limit*rx,limit*ry))
    late = cv.remap(ref.y,corr,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
    post = late-y
    after = box(post*post,5)
    before = box(d*d,5)
    # A cubic sample at a fractional pixel avoids smoothing all subpixel
    # motion. Keep a linear fallback if bicubic interpolation introduces ringing.
    trust = clip(.78+(before-after)/(2.5+before)*2.7)
    v = d + trust*np.clip(post-d,-9.,9.)
    confidence = large(q)*np.exp(-box(v*v,3)/89.-v*v/83.)
    cs = warp(ref.uv,xy)
    return v,confidence,cs,q


def weave(frame,left,right,back,forward,strength,clarity,far_left,far_right,link_left,link_right,*,shape=None,grade=None):
    y,uv = frame.y,frame.uv
    bias = tone(y)
    base = y-.87*np.tile(bias,(90,160))
    guard,linear,power = structure(base)
    mid = g(base,.76)
    band = mid-g(mid,2.22)
    ref_energy = box(band*band,5)
    support,mass,total,pulse = (np.zeros_like(y) for _ in range(4))
    cs,cm = np.zeros_like(uv),np.ones_like(uv)
    for ref,field in ((left,back),(right,forward)):
        if field is None:
            continue
        diff,wt,other,q = register(base,ref,field)
        low = g(diff,2.55)
        diff = diff-low
        high = g(diff,.76)
        d = high-g(high,2.22)
        # Symmetric correlation of true lines, with a floor for luma noise.
        energy = ref_energy+box((band+d)**2,5)
        stable = clip((energy-box(d*d,5))/(energy+1.25))
        support += wt*stable
        mass += wt
        total += wt*np.clip(diff,-5.8,5.8)
        pulse += wt*np.abs(diff)
        diffuv = other-uv
        cq = q[...,None]*np.exp(-diffuv**2/38.)
        cs += cq*np.clip(diffuv,-6.,6.)
        cm += cq
    stable = g(clip(support*.57),1.25)
    err = g(clip(.72*pulse/(.73+mass)),1.25)
    bright = clip((y-15.)/21.)*clip((235.-y)/22.)
    soft = g((1.-guard)*bright,1.15)
    cb,cr = cv.split(uv)
    skin = g(large(clip((cr-129.)/8.)*clip((166.-cr)/13.)*
                   clip((142.-cb)/16.)*clip((cb-80.)/21.)),2.2)
    # Keep edges from the central picture, while combining nearly static
    # samples on low contrast surfaces. No substitution across a failed match.
    temporal = total/(.69+mass)*clip(strength*(1.08-.69*guard-.16*stable))
    cloud = g(mid,3.25)-mid
    quiet = (.31+.12*err)*(mid-base)+(.146+.078*skin)*np.exp(-(cloud/6.85)**2)*cloud
    if shape is not None:
        temporal = total/(.83+mass)*clip(strength*(1.09-.49*guard-.055*stable))
        quiet = (.32+.16*err)*(mid-base)+(.175+.085*skin)*np.exp(-(cloud/6.7)**2)*cloud
    target = base+temporal+strength*soft*(1.-.74*stable)*quiet
    colour = uv+min(1.,strength)*cs/cm
    resid = g(colour,2.58)-colour
    mix = small(soft*(.73+.10*skin)*(1.-.26*stable))[...,None]
    colour += strength*(mix*resid*np.exp(-(resid/5.9)**2)+.07*(g(colour,.82)-colour))
    if back is not None and forward is not None:
        pairs=((2,(left,back),(right,forward)),
               (1,(far_left, flow_compose(back,link_left)),(far_right,flow_compose(forward,link_right))))
        target,colour = refine(frame,pairs,target,colour,soft,guard,skin,stable)
    # Narrow the transition of soft, reliable lines. Use a lower gain at
    # steep silhouettes and on unstructured grain, including near the face.
    a = g(target,.56)
    b = g(a,1.12)
    c = g(b,2.44)
    strong = g(clip((power-4.4)/5.8),1.0)
    ridge = g(clip((power-.77)/1.95),1.0)*guard*(.30+.70*linear)
    weight = ridge*(.59+.41*stable+.13*strong)*(1.-.20*skin*(1.-strong))
    inc = (1.19-.83*strong)*(a-b)+(.61-.55*strong)*(b-c)
    peak = 3.85+1.35*strong
    diff = np.clip(clarity*weight*inc,-peak,peak)
    if shape is not None:
        diff = shape(target,guard,linear,power,stable,skin,err,clarity)
    # Keep existing extrema and protect colour-legal highlights.
    out = np.clip(target+diff,cv.erode(target,None)-.18,cv.dilate(target,None)+.18)
    if grade is not None:
        out,colour=grade(out,colour)
    raw = b''.join(np.rint(np.clip(x,0.,255.)).astype(np.uint8).tobytes() for x in (out,colour[:,:,0],colour[:,:,1]))
    return raw,float(abs(out-y).mean()),float(abs(colour-uv).mean()),float(np.std(bias))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=weave,method='subpixel-align-v7',five=True)
