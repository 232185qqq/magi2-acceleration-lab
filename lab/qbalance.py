"""V18: a single motion-corrected temporal estimate per spatial band.

Split the low and high corrections with the SAME Gaussian. Apply fine
residuals on the full raster, broad ones on a half-size guide with the same
cutoff. Do not let a second denoise pass correct the same frequencies twice.
No cross-cut temporal samples or data from other clips are used.
"""
from qrelief import Path, sys, cv, np, main, structure, register, tone
from qfinish import large, small, g, box, clip
from qstack import flow_compose, match
from qnatural import finish
from qshutter import shutter
from qrange import shoulders


def integrate(frame, base, refs, immediate, soft, structure_conf):
    # Central example is retained even with very similar neighbours.
    coarse = small(base)
    uv = frame.uv
    weight_uv = np.ones_like(uv)
    chroma = np.zeros_like(uv)
    ysum = np.zeros_like(base)
    mass = np.zeros_like(base)
    confidence = np.zeros_like(base)
    error = np.zeros_like(base)
    lm = np.zeros_like(coarse)
    lsum = np.zeros_like(coarse)
    band = g(base, .76)-g(base, 2.35)
    e = box(band*band, 5)
    for radius, pair in enumerate(refs):
        near = radius == 0
        directions = []
        for src, route in pair:
            if route is None:
                continue
            if near:
                diff, w, other, cycle = register(base, src, route)
                medium = g(diff, 2.62)
                high = diff-medium
                # Do not pull the central image through an occlusion.
                high /= np.sqrt(1.+np.square(high/6.4))
                ysum += high*w
                mass += w
                error += w*np.minimum(np.abs(high),3.)
                change = g(diff,.76)-g(diff,2.35)
                union = e+box(np.square(band+change),5)
                confidence += w*clip((union-box(change*change,5))/(union+.88))
                low = small(medium)
                certainty = np.minimum(cycle, small(w))
            else:
                # Only low frequencies can use the more distant samples.
                diff, certainty, other = match(coarse,src,route)
                low = g(diff,1.31)
            directions.append((low,certainty,other))
        if len(directions)!=2:
            continue
        (a, wa, ua), (b, wb, ub) = directions
        both = np.minimum(wa,wb)
        both *= np.exp(-np.square(a-b)/29.)
        w = (2. if near else 1.)*both
        d = .5*(a+b)
        lsum += w*d/np.sqrt(1.+np.square(d/4.5))
        lm += w
        d1, d2 = ua-uv, ub-uv
        wc = w[...,None]*np.exp(-(d1*d1+d2*d2)/39.)
        weight_uv += wc
        chroma += wc*.5*(d1+d2)
    stable = g(clip(.61*confidence),1.22)
    err = g(clip(.93*error/(.6+mass)),1.13)
    fine = ysum/(.67+mass)*clip(immediate*(1.03-.27*structure_conf-.16*stable))
    # Cancel short brightness pulses but leave the overall exposure and
    # gradual intentional lighting transitions to the camera.
    coarse_adj = g(lsum,.64)/(1.32+g(lm,.64))
    coarse_adj -= .26*g(coarse_adj,8.)
    correction = large(coarse_adj)*(.18+.82*soft)*(.95-.12*stable)
    out = base + fine + np.clip(correction,-1.77,1.77)
    return out, uv+chroma/weight_uv, stable, err


def patch_filter(y, uv, linear, power, soft, skin, stable, err):
    # Estimate the low-curvature field using two scales. Exclude straight,
    # stable lines in the support of the filter, even if weak.
    f = g(y,.85)
    m = g(f,2.45)
    coarse = large(g(small(m),2.55))
    weak = clip((3.15-power)/2.4)
    diffuse = g((.36+.64*weak)*soft,1.33)
    visible = clip((linear-.41)/.52)*clip((power-.4)/1.64)
    where = diffuse*(1.-.85*visible)*(.42+.58*skin)
    where *= 1.-.41*stable*linear
    b, c = f-m, m-coarse
    # Very faint variations pass. Isolated spots get greater attenuation
    # than either flat areas or genuine high-contrast structures.
    eb = g(box(b*b,5),1.23)
    gate = clip((eb-.23)/1.59)/(1.+np.square(eb/16.))
    band = (.16+.35*gate)*b/(1.+np.square(b/5.8))
    spread = (.08+.12*gate)*c/(1.+np.square(c/4.45))
    grain = (.12+.17*err)*(y-f)
    y = y-where*(band+spread+grain)
    d = uv-g(uv,2.9)
    smooth = small(diffuse*(.32+.31*skin)*(1.-.45*stable*linear))
    uv = uv-smooth[...,None]*d/np.sqrt(1.+np.square(d/4.41))
    return y,uv


def render(frame,left,right,back,forward,strength,clarity,far_left,far_right,link_left,link_right):
    y,uv = frame.y,frame.uv
    bias = tone(y)
    base = y-.90*np.tile(bias,(90,160))
    guard,linear,power = structure(base)
    cb,cr = cv.split(uv)
    skin = g(large(clip((cr-128.)/8.)*clip((166.-cr)/13.)*
                   clip((141.-cb)/16.)*clip((cb-79.)/22.)),2.14)
    soft = g((1.-guard)*clip((y-15.)/21.)*clip((235.-y)/22.),1.08)
    refs = (((left,back),(right,forward)),
            ((far_left,flow_compose(back,link_left)),(far_right,flow_compose(forward,link_right))))
    guide, colour, stable, err = integrate(frame,base,refs,strength,soft,guard)
    target, colour = patch_filter(guide,colour,linear,power,soft,skin,stable,err)
    # Reuse ONLY the edge estimate, not the V15 surface correction.
    _, _, edge = finish(guide,colour,stable,guard,linear,power,skin,soft,err,clarity)
    extra = shutter(target,back,forward,stable,guard,linear,power,skin,err)
    inc = shoulders(target,.78*edge+.89*extra)
    # A continuous cap near the local extremes reduces light and dark
    # bands along silhouettes. The pixel never exits the local range.
    low = cv.erode(target,None)
    high = cv.dilate(target,None)
    margin = np.where(inc>0,high-target,target-low)
    inc = inc/np.sqrt(1.+np.square(inc/(.04+.79*margin)))
    out = np.clip(target+inc,low,high)
    raw = b''.join(np.rint(np.clip(ch,0.,255.)).astype('uint8').tobytes()
                   for ch in (out,colour[:,:,0],colour[:,:,1]))
    return raw, float(abs(out-y).mean()), float(abs(colour-uv).mean()), float(np.std(bias))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='split-temporal-v18',five=True)
