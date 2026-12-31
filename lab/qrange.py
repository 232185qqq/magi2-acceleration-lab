"""V17. Control the bright shoulder of a moving rim without losing slope."""
from qrelief import Path, sys, cv, np, main, relief, g, clip
from qnatural import finish
from qshutter import shutter
from qfinish import FULL, warp


def shoulders(base, delta):
    smooth = g(base, .97)
    dx = cv.Sobel(smooth, -1, 1, 0, scale=.125)
    dy = cv.Sobel(smooth, -1, 0, 1, scale=.125)
    length = cv.magnitude(dx, dy)
    axis = cv.merge((dx, dy))*(3.9 / (length+.1))[...,None]
    left = warp(smooth, FULL-axis)
    right = warp(smooth, FULL+axis)
    high, low = np.maximum(left, right), np.minimum(left, right)
    # More latitude near the inflection, less on either plateau. Permit
    # slim strands whose contrast would vanish in the smoothed estimate.
    space = np.where(delta>0, high-base, base-low)
    span = high-low
    actual = clip((span-6.)/18.)*clip((length-.6)/2.25)
    head = g(clip((space-.025*span)/(.19*span+1.)), .54)
    keep = 1.-g(actual*(1.-head),.53)
    return delta*(.28+.72*keep)


def render(*args):
    def sharpen(y, colour, stable, guard, linear, power, skin, soft, err, clarity):
        result, chroma, edges = finish(y, colour, stable, guard, linear, power, skin, soft, err, clarity)
        extra = shutter(result, args[3], args[4], stable, guard, linear, power, skin, err)
        return result, chroma, shoulders(result, edges+extra)
    return relief(*args, finish=sharpen)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
         int(sys.argv[5]), int(sys.argv[6]), cleaner=render, method='limited-slope-v17', five=True)
