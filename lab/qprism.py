"""Local v4. Remove temporal speckle, then recover stable contrast at two scales.

No frame generation or content replacement. Operates on the decoded YUV planes
in original frame order. Never borrow a low frequency component from a neighbour.
"""
from qfinish import main, Path, sys, cv, np, clip, tone, g, box, small, large, aligned
from qdetail import structure


def phase_support(a, b, energy, k):
    # Scalar normalized cross-power with an explicit noise floor.
    return clip(2*box(a*b, k)/(energy+box(b*b,k)+.8))


def reconstruct(y, trust, ridge, flat, strength, clarity):
    # Weak inverse-PSF with bounded residual back-projection. Coherent ridges
    # support a little recovery even where both neighbours are occluded.
    wide = g(y, 1.60)
    core = g(y, .62)
    original = g(core, .92) - wide
    weight = g((.33 + .67*trust) * ridge, .72)
    smooth = (1.-.86*flat) * (.43 + .57*trust)
    # Smooth the high band first to avoid embossing skin and background noise.
    target = core + (.21 + .42*trust + .22*ridge)*(y-core)
    candidate = target
    for i in range(2):
        error = target - g(candidate, 1.11)
        candidate = candidate + (1.-i*.28)*g(error,.52)
    high = candidate-target
    low = wide - g(y, 3.16)
    support = clip(.58 + .45*trust)
    extra = (high*.91 + original*.60 + low*.15) * weight
    # Bounded by the local slope and local range. Prevent overshoot at the lip
    # line, eyelashes, highlight edges and the rotating butterfly's silhouette.
    peak = .7 + np.minimum(6.2, .28*box(np.abs(y-wide),3)+3.1*support)
    correction = np.clip(clarity*extra, -peak, peak)
    result = y + correction
    rad = .10 + smooth*.32
    return np.clip(result, cv.erode(y, None)-rad, cv.dilate(y,None)+rad)


def restore(frame, left, right, back, forward, strength, clarity):
    y, uv = frame.y, frame.uv
    phase = tone(y)
    base = y - .85*np.tile(phase,(90,160))
    guard, linear, power = structure(base)
    h, mid, wide = g(base,.78), g(base,1.64), g(base,3.6)
    band = h-wide
    energy = box(band*band,5)
    delta, mass, support, unsteady = (np.zeros_like(y) for _ in range(4))
    colour, cmass = np.zeros_like(uv), np.ones_like(uv)
    for ref, field in ((left,back),(right,forward)):
        if field is None:
            continue
        other, other_uv, trust = aligned(ref,frame,field)
        diff = other-base
        err = diff-g(diff,3.1)
        weight = large(trust)*np.exp(-box(np.minimum(diff*diff,196.),3)/81.-err*err/59.)
        agree = phase_support(band,g(other,.78)-g(other,3.6),energy,5)
        mass += weight
        support += weight * agree
        delta += weight*np.clip(err,-6.2,6.2)
        unsteady += weight*np.abs(err)
        dc = other_uv-uv
        cw = trust[...,None]*np.exp(-dc*dc/49.)
        cmass += cw
        colour += cw*dc
    stable = g(clip(support/(.22+mass)),.86)
    unstable = g(clip(unsteady/(.7+mass)*.83),1.24)
    limits = clip((y-16.)/18.)*clip((235.-y)/18.)
    flat = g((1.-guard)*limits,1.0)
    ridge = guard * (.27+.73*linear) * clip((power-.63)/2.62)
    # Zero mean temporal correction, weakened along high-contrast boundaries.
    temporal = delta/(.88+mass) * clip(strength*(1.05-.82*guard-.1*stable))
    fine = (.27+.19*unstable)*(h-base)
    dust = np.exp(-((h-wide)/6.7)**2)*(.215*(mid-h)+.118*(wide-mid))
    change = (fine+dust) * (1.-.72*stable) * flat
    restored = base + temporal + strength*change
    out = reconstruct(restored,stable,ridge,flat,strength,clarity)
    chroma = uv + colour/cmass * min(1.,strength)
    resid = g(chroma,2.9)-chroma
    uv_guard = small(flat*(.78-.20*stable))[...,None]
    chroma += strength*(resid*uv_guard*np.exp(-(resid/5.7)**2)+.08*(g(chroma,.80)-chroma))
    raw = b''.join(np.rint(np.clip(x,0.,255.)).astype(np.uint8).tobytes()
                   for x in (out,chroma[:,:,0],chroma[:,:,1]))
    return raw, float(np.abs(out-y).mean()), float(np.abs(chroma-uv).mean()), float(np.std(phase))


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=restore,method='bound-inverse-psf-v4')
