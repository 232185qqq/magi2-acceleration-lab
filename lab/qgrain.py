"""Motion-checked restoration v3 for the two-shot experiment.
Work in the source luma/chroma planes. Never synthesize a frame or patch.
Give edges which persist across frames a small local contrast boost.
In smooth areas denoise the varying component more than stable detail.
"""
from qfinish import main, Path, sys, cv, np, clip, tone, g, box, small, large, aligned
from qdetail import structure


def band_confidence(band, energy, reference, weights):
    # Similar local contours have the same phase and polarity. This suppresses
    # boost on transients without requiring exact pixel-to-pixel equality.
    cross = box(band * reference, 5)
    ref_energy = box(reference * reference, 5)
    return weights * clip((2. * cross) / (energy + ref_energy + 1.15))


def restore(frame, left, right, back, forward, strength, clarity):
    y, uv = frame.y, frame.uv
    phase = tone(y)
    base = y - .76 * np.tile(phase, (90, 160))
    guard, linear, power = structure(base)
    h = g(base, .78)
    mid = g(base, 1.62)
    lo = g(base, 3.32)
    band = h - lo
    energy = box(band * band, 5)
    delta, norm, support, moving = (np.zeros_like(y) for _ in range(4))
    chroma, mass = np.zeros_like(uv), np.ones_like(uv)
    for ref, field in ((left, back), (right, forward)):
        if field is None:
            continue
        other, ref_uv, trust = aligned(ref, frame, field)
        dy = other - base
        residual = dy - g(dy, 2.45)
        wt = large(trust) * np.exp(-box(np.minimum(dy * dy, 225.), 3) / 80. - residual ** 2 / 82.)
        correlated = band_confidence(band, energy, g(other, .78) - g(other, 3.32), wt)
        support += correlated
        # Use the neighbour only for detail that changes, with stricter gating
        # near fine edges and on disocclusions. Do not average the base lighting.
        norm += wt
        delta += np.clip(residual, -7., 7.) * wt
        moving += np.abs(residual) * wt
        dc = ref_uv - uv
        wc = trust[:, :, None] * np.exp(-(dc * dc) / 42.)
        mass += wc
        chroma += dc * wc
    stable = g(clip(support / (.35 + norm)), 1.)
    transient = g(clip(moving / (.75 + norm) * .71), 1.)
    cb, cr = cv.split(uv)
    warm = large(clip((cr - 126.) / 10.) * clip((166. - cr) / 14.) *
                 clip((143. - cb) / 16.) * clip((cb - 82.) / 17.))
    warm = g(warm, 2.6)
    flat = g((1. - guard) * clip((y - 16.) / 16.) * clip((235. - y) / 19.), 1.)
    # Keep the broad skin texture. Reject only the fast-changing and isolated
    # speckles. Warm areas here are a continuous colour weight, not a face mask.
    temporal = delta / (1. + norm) * clip(strength * (.99 - .73 * guard - .15 * stable))
    small_err = flat * (.25 + .065 * warm + .22 * transient) * (h - base)
    medium_err = flat * (.10 + .15 * warm) * (1. - .80 * stable) * np.exp(-((base - lo) / 7.5) ** 2) * (lo - h)
    out = base + temporal + strength * (small_err + medium_err)
    smooth = g(out, .54)
    signal = clip((power - .50) / 2.9)
    consistent = guard * (.31 + .69 * linear) * signal
    # Bounded enhancement, preserving defocus. Middle-frequency details
    # receive more support only if they agree with wind, head or camera motion.
    response = (smooth - g(out, 1.28)) * (.39 + .34 * stable) + (mid - lo) * (.09 + .24 * stable)
    gain = clarity * consistent * response * (1. - .22 * warm) * (1. - .21 * transient)
    out = np.clip(out + np.clip(gain, -5.2, 5.2), cv.erode(base, None) - .62, cv.dilate(base, None) + .62)
    colour = uv + chroma / mass * min(strength, 1.)
    slow = g(colour, 2.3)
    damping = small(flat * (.58 + .18 * warm) * (1. - .40 * stable))[:, :, None]
    colour += strength * (damping * np.exp(-((colour - slow) / 5.6) ** 2) * (slow - colour) +
                          .07 * (g(colour, .74) - colour))
    raw = b''.join(np.rint(np.clip(x, 0., 255.)).astype(np.uint8).tobytes()
                   for x in (out, colour[:, :, 0], colour[:, :, 1]))
    return raw, float(np.mean(np.abs(out - y))), float(np.mean(np.abs(colour - uv))), float(np.std(phase))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
         int(sys.argv[5]), int(sys.argv[6]), cleaner=restore, method='phase-agreement-v3')
