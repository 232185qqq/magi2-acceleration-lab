"""V38. Low-amplitude patch suppression, avoiding illumination changes.

Where the projected hue is warm and local structure weak, attenuate part
of the luminance and colour contrast at 2 to 6 pixels. Do not smooth a
silhouette or shift a flat field's average. No template or face landmark
data is used in synthesis.
"""
from functools import partial
from qiris import Path,sys,dual,build,edge
from qcalm import rest as motion
from qsatin import g,small,large,mag,clip,box,np,limit,cv


def remedy(y,uv,skin):
    a=g(y,.90)
    b=g(a,2.36)
    c=g(b,4.48)
    gx=cv.Sobel(b,-1,1,0,scale=.125)
    gy=cv.Sobel(b,-1,0,1,scale=.125)
    slope=cv.magnitude(gx,gy)
    bound=clip((4.4-mag(a))/2.7)*clip((3.42-slope)/2.2)
    high=a-b
    medium=b-c
    narrow=box(np.square(y-a),5)
    ix,iy,xy=box(gx*gx,7),box(gy*gy,7),box(gx*gy,7)
    direction=cv.magnitude(ix-iy,2.*xy)/(ix+iy+.15)
    low=g(skin,2.21)*bound*clip((y-28.)/22.)*clip((228.-y)/24.)
    support=low*(1.-.78*direction)/(1.+np.square(narrow/1.55))
    # Never blend across a high-contrast line, or change a flat gradient.
    power=box(np.square(high),9)
    broad=box(np.square(medium),9)
    wh=g(support/(1.+np.square(power/8.25)),1.10)
    wm=g(support/(1.+np.square(broad/12.)),1.46)
    enhanced=limit(.55*high*wh+.26*medium*wm,1.67)
    y=y-enhanced+.62*g(enhanced,5.21)
    # Re-use the measured skin support at native chroma sampling density.
    # Suppress only weak colour variation, preserving lips and eyes.
    p=g(uv,.75)
    delta=p-g(p,2.4)
    weight=small(g(low,1.56))/(1.+box(np.square(delta).sum(-1),5)/4.6)
    color=limit(.62*weight[...,None]*delta,.97)
    return y,uv-color+.61*g(color,3.)


def polish(y,uv,skin,*args):
    y,uv=motion(y,uv,skin,*args)
    return remedy(y,uv,skin)


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=partial(build,edge=edge,rest=polish),
         method='paired-low-contrast-v38')
