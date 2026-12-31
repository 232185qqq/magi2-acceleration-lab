"""V22. Cap unstable detail in smooth regions using the two-sided trajectory.

Only adjust the non-directional component of small differences where both
direct neighbours exist. Do not extrapolate across a cut or change timing.
"""
from qplate import Path,sys,cv,np,main,correct,g,box,small,large,clip
from qchroma import polish
from qfinish import FULL,HALF,warp


def aligned(frame, src, direction):
    fwd, rev = direction
    position = HALF+fwd
    valid = (position[...,0]>1)&(position[...,0]<639)&(position[...,1]>1)&(position[...,1]<359)
    error = fwd+warp(rev,position)
    confidence = valid*np.exp(-1.9*np.square(error).sum(-1))
    move = FULL+2.*large(fwd)
    sample = cv.remap(src.y,move,None,cv.INTER_CUBIC,borderMode=cv.BORDER_REFLECT_101)
    delta = sample-frame.y
    trust = large(confidence)*np.exp(-box(delta*delta,5)/55.-delta*delta/48.)
    return delta,trust


def adjust(frame, left, right, back, forward, out, skin, soft, stable, guard, linear):
    if back is None or forward is None:
        return out
    a, c = aligned(frame,left,back)
    b, d = aligned(frame,right,forward)
    # Opposite deviations on a linear ramp cancel in the two-sided mean.
    # High motion or disagreement suppresses the influence of the reference.
    centre = .5*(a+b)
    slope = .5*(a-b)
    reliable = g(np.minimum(c,d), .91)/(1.+np.square(slope/4.))
    soft_patch = g(soft*(1.-guard)*(.50+.50*skin),1.54)
    support = soft_patch*reliable*(1.-.8*linear*stable)
    # The output already uses a multi-scale motion-guided smoother.
    # Aim only for the residual difference to a symmetric estimate.
    expected = frame.y+.68*centre
    offset = expected-out
    coarse = g(offset,2.45)
    residual = offset-coarse
    contribution = .51*residual+.29*(coarse-.36*g(coarse,5.67))
    steer = support*contribution/np.sqrt(1.+np.square(contribution/1.77))
    out = out+steer
    # Keep coherent fine lines. Dampen local speckle uncorrelated with
    # orientation; avoid broad gradients and strongly changing pixels.
    fine = g(out,.78)
    texture = fine-g(fine,2.86)
    power = box(texture*texture, 7)
    plain = g(soft_patch*(1.-.81*linear),1.08)
    plain *= (.92-.37*stable)/(1.+np.square(power/11.))
    return out-plain*(.38*(out-fine)+.26*texture)/(1.+np.square(texture/4.8))


def render(*args):
    def finish(y,uv,guide,skin,soft,stable,guard,linear):
        out,color=polish(y,uv,guide,skin,soft,stable,guard,linear)
        return adjust(*args[:5],out,skin,soft,stable,guard,linear),color
    return correct(*args,polish=finish)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='trajectory-residual-v22',five=True,crf=7)
