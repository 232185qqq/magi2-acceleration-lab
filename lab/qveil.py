"""V11: keep tiny stable lines distinct, and attenuate wider colour blotches.

This pass does not detect or replace faces. Protection is driven by spatial
contrast, local orientation and motion support. The only input is this clip.
"""
from qrelief import main,Path,sys,relief,width_gain,np,cv,clip,box,small,g


def bands(y,colour,stable,guard,linear,power,skin,soft,err,clarity):
    low=g(y,.87)
    medium=g(low,1.91)
    broad=g(medium,3.09)
    texture=low-medium
    rough=medium-broad
    # Preserve material boundaries regardless of colour. Suppress unstructured
    # patches on surfaces, tapering back to the centre when neighbours agree.
    smooth=clip((2.2-power)/1.7)
    matte=g(soft*(.17+.83*smooth)*(.54+.46*skin),1.)
    safe=(1.-.69*stable*linear)*np.exp(-.035*rough**2)
    edge=clip(1.-g(guard,2.4))
    keep=matte*safe
    y=y-keep*((.17+.09*err)*texture+(.18+.08*skin)*rough*edge)
    # Apply a bilateral weight in chroma only. Do not change the overall hue.
    c=colour-g(colour,3.30)
    sigma=np.sum(c*c,axis=2)
    adjust=small((1.-.41*stable)*soft*(.19+.18*skin))
    colour=colour-c*(adjust*np.exp(-sigma/13.0))[...,None]
    # Narrow soft boundaries supported at two scales. Avoid adding a bright
    # fringe to already dark/light silhouettes by limiting extra contrast.
    inc=width_gain(y,stable,guard,linear,power,skin,clarity)
    confidence=g(linear*stable,1.3)
    coherent=confidence*guard*clip((9.-power)/4.)*clip((power-1.)/1.5)
    coherent*=1.-.43*skin
    lift=(texture+.52*rough)*coherent
    inc=inc+.46*lift/np.sqrt(1.+lift*lift/10.)
    return y,colour,inc


def veil(*args):
    return relief(*args,finish=bands)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=veil,method='chroma-bands-v11',five=True)
