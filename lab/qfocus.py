"""V14. Shorten the transition on unsharp contours with high local agreement.

Prevent sharpening a sharp edge twice. Smooth regions retain the previous
frequency-selective pass; this operation cannot draw a new feature.
"""
from qrelief import main,Path,sys,relief,cv,np,clip,small,large,g
from qeven import even
from qlight import daylight
from qfinish import mag


def narrow(y, stable, guard, linear, power, skin):
    # Estimate the relative width of the blurred rim. Ignore broad shadows
    # and tiny colour ripples. A very sharp boundary has a large gradient
    # relative to its 9x9 neighbourhood already.
    low=g(y,.86)
    window=np.ones((9,9),np.uint8)
    top=cv.dilate(low,window)
    bottom=cv.erode(low,window)
    span=top-bottom
    contrast=clip((span-10.)/21.)
    flat=clip((power-1.2)/2.3)
    sharp=cv.dilate(mag(g(y,.57)),np.ones((5,5),np.uint8))
    focus=clip((.37-sharp/(1.+span))/.14)
    direction=clip((g(linear,1.45)-.36)/.50)
    texture=(.35+.65*stable)*(.46+.54*direction)
    support=contrast*flat*guard*texture*focus*(1.-.32*skin)
    # Place the inflection at a smooth midpoint of the two sides. The
    # response is zero outside the interval, unlike a plain unsharp mask.
    centre=.5*g(top+bottom,1.24)
    phase=np.clip((g(y,.52)-centre)*2./(span+1.),-1.,1.)
    step=(span*.285)*phase*(1.-phase*phase)
    inc=step*g(support,.90)
    return inc/np.sqrt(1.+(inc/4.50)**2)


def focus(y,colour,stable,guard,linear,power,skin,soft,err,clarity):
    y,colour,edge=even(y,colour,stable,guard,linear,power,skin,soft,err,clarity)
    return y,colour,edge+narrow(y,stable,guard,linear,power,skin)


def shade(y,uv):
    yc,c=daylight(y,uv)
    return y+.38*(yc-y), uv+.54*(c-uv)


def render(*args):
    return relief(*args,finish=focus,grade=shade)


if __name__ == '__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='focus-width-v14',five=True)
