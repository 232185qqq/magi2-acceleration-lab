"""V15. Keep the original white balance. Compensate soft contours only
where two scales and neighbouring frames support the underlying direction.

In the shade and on hard rims avoid turning small brightness changes into
sharpening changes. Work from the raw decode, never from a previous export.
"""
from qrelief import Path,sys,cv,np,main,relief,g,clip,small,box
from qeven import even
from qfocus import narrow


def finish(y, colour, stable, guard, linear, power, skin, soft, err, clarity):
    original=y
    y,colour,edges=even(y,colour,stable,guard,linear,power,skin,soft,err,clarity)
    # Restore fractionally more fine variation on surfaces that are already
    # quiet. Keep full protection on low-contrast irregular spots.
    r=g(original,.98)-g(original,3.04)
    energy=g(box(r*r,5),2.28)
    quiet=clip((1.67-energy)/1.33)
    convincing=g(stable*linear,.95)
    keep=clip(.36*quiet+.21*convincing)*(.8+.2*soft)
    y=y+(original-y)*keep
    # Never use a single unusual frame for strong local sharpening. Gate
    # slowly in space to avoid switching the gain on/off between pixels.
    agreement=g(stable*(.56+.44*linear),2.23)
    low_contrast=clip((power-1.65)/3.65)
    flare=clip((original-185.)/38.)
    extra=narrow(y,stable,guard,linear,power,skin)
    extra*=g(.36+.64*agreement*low_contrast,1.25)
    gain=(.87+.13*agreement)*(1.-.26*flare*err)
    return y,colour,edges*gain+extra


def render(*args):
    return relief(*args,finish=finish)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='original-light-v15',five=True)
