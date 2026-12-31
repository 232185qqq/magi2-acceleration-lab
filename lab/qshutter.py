"""V16. A short, direction-dependent blur correction for the tracking shot.

Correct the native samples of one clip. Speed from the two-flow path is an
upper bound, not a kernel estimate. Only use the correction on soft edges
with local evidence in both frames. No scene-specific tracking boxes.
"""
from qrelief import Path, sys, cv, np, main, relief, g, box, clip, small, large
from qnatural import finish
from qfinish import FULL, warp, mag


def shutter(y, prev, nxt, stable, guard, linear, power, skin, err):
    if prev is None or nxt is None:
        return 0.
    # Displacements are measured in half-grid pixels. The symmetric
    # difference below already has dimensions of full-grid pixels / frame.
    u, v = prev[0], nxt[0]
    motion = g(v-u, 1.22)
    speed = cv.magnitude(*cv.split(motion))
    turn = np.sum(np.square(v+u), axis=2)
    conf = clip((speed-1.25)/3.4) / (1. + turn/(1.5+.016*speed*speed))
    if np.mean(conf) < .002:
        return 0.
    # Respond only to gradient normal to the edge, along the velocity
    # path. Cap the half-width well below the length of a 180 degree shutter.
    half = np.minimum(2.02, .77+.109*speed)
    route = large(motion*(half/np.sqrt(.001+speed*speed))[...,None])
    base = g(y, .72)
    ahead = warp(base, FULL+route)
    back = warp(base, FULL-route)
    curve = base - .5*(ahead+back)
    # Soft detail, high directional and photometric agreement. Small
    # point sources and already sharp rims should not receive this boost.
    along = box(np.abs(ahead-back),5)
    direction = clip((along-3.4)/7.5)
    unsharp = clip((.43-cv.dilate(mag(base),None)/
                    (cv.dilate(base,np.ones((9,9),np.uint8))-
                     cv.erode(base,np.ones((9,9),np.uint8))+1.))/.21)
    response = large(conf)*direction*guard*clip((power-.9)/2.75)
    response *= (.32+.68*linear)*stable*(1.-.46*skin)*(1.-.43*err)
    delta = .84*curve*g(response*unsharp,1.2)
    return delta/np.sqrt(1.+np.square(delta/3.15))


def render(*args):
    def sharpen(y, colour, stable, guard, linear, power, skin, soft, err, clarity):
        result, chroma, edges = finish(y, colour, stable, guard, linear, power, skin, soft, err, clarity)
        extra = shutter(result, args[3], args[4], stable, guard, linear, power, skin, err)
        return result, chroma, edges+extra
    return relief(*args, finish=sharpen)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
         int(sys.argv[5]), int(sys.argv[6]), cleaner=render, method='shutter-v16', five=True)
