"""V13, selective mid-frequency cleanup in warm diffuse light.

Use the same tracked five frames as V11. Profile and attenuate islands of
uneven tone using a plane-preserving local residual. Do not compensate with
white noise, invented detail or any samples from a reference or other clip.
"""
from qrelief import main, Path, sys, relief, cv, np, clip, small, large, g, box
from qveil import bands
from qlight import daylight


def contrast(d, scale):
    d2 = np.square(d / scale)
    return 1. / (1. + d2 * d2)


def even(y, colour, stable, guard, linear, power, skin, soft, err, clarity):
    y, colour, edge = bands(y, colour, stable, guard, linear, power, skin, soft, err, clarity)
    # Symmetric kernels have zero response on a gradient. Estimate the
    # curvature of a smooth highlight separately from fine grain.
    fine = g(y, .81)
    middle = g(fine, 2.6)
    smooth = g(small(middle), 2.76)
    large_residual = middle - large(smooth)
    medium_residual = fine - middle
    channel = colour[:, :, 1]
    warm = large(clip((g(channel, 1.8) - 128.) / 6.))
    gate = clip(.16 + .51 * skin + .33 * warm)
    # The structure tensor distinguishes lines from isolated small patches.
    # The averaged mask limits chatter when eyelashes or flyaways cross
    # an otherwise even cheek.
    quiet = clip((3.25 - power) / 2.40)
    line = clip((linear - .48) / .39) * clip((power - .60) / 1.45)
    area = gate * g(quiet * (.42 + .58 * soft) * (1. - .91 * line), 1.34)
    area *= (1. - .74 * guard) * (1. - .28 * linear * stable)
    area *= contrast(large_residual, 5.4)
    # Limit suppression where variation is stronger than small tonal mottling.
    band_var = box(medium_residual * medium_residual, 7)
    mask = area * contrast(medium_residual, 5.1) / (1. + band_var / 17.)
    diff = (.40 * medium_residual + .137 * (y - fine) + .18 * large_residual)
    y = y - mask * diff
    # Wider colour patches on otherwise even warm surfaces.
    centre = g(colour, 1.29)
    chroma_band = centre - g(centre, 3.0)
    strength = .42 * small(area) / (1. + np.square(chroma_band).sum(axis=2)/5.3)
    colour = colour - strength[..., None] * chroma_band
    return y, colour, edge


def render(*args):
    return relief(*args, finish=even, grade=daylight)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
         int(sys.argv[5]), int(sys.argv[6]), cleaner=render, method="even-tones-v13", five=True)
