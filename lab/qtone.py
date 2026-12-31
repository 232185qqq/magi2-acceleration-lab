"""v9 for the blue courtyard test. A fixed colour trim after the v8 pass.

No matching against subject faces or another frame, no adaptive white balance,
and no extra encode. Quantise YUV once at the end. Only for the V3 test output.
"""
from qweave import main, Path, sys, np, cv, clip, small, weave
from qsilk import contour


def trim(y,uv):
    # Continuous shoulder for the brightest whites, toe on dark pools of water.
    # Avoid boosting a faint high-frequency signal or pumping in sunlight.
    low,high=94.-y,y-161.
    toe=(low+np.sqrt(low**2+19.**2))*.065
    shoulder=(high+np.sqrt(high**2+20.**2))*.093
    corrected=y+(toe-shoulder-.67)*clip((y-16.)/30.)
    u,v=cv.split(uv-128.)
    cyan=clip(-v/11.)*clip((u+6.)/11.)
    sat=.891-.052*cyan+.03*clip(v/12.)
    # A slight, constant shift to compensate for cool neutrals observed
    # across this set of generated courtyard scenes. Avoid tinting highlights.
    lum=small(y)
    w=clip((lum-25.)/37.)*clip((229.-lum)/40.)
    uu=u*sat-w*1.31
    vv=v*sat+w*1.42
    return np.clip(corrected,16.,235.),128.+cv.merge((uu,vv))


def natural(*args):
    return weave(*args,shape=contour,grade=trim)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=natural,method='courtyard-trim-v9',five=True)
