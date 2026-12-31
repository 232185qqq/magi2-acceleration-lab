"""Profile guards for V39 and the protected transition/close-up boundary."""
import qglint
from qglint import profile, np, g, cv


def test():
    cv.setNumThreads(2)
    no = np.zeros((720,1280),'f')
    yes = no+1
    ramp = yes*np.linspace(35,215,1280,dtype='f')
    assert np.array_equal(profile(ramp,ramp,yes),ramp)
    flat = no+124.
    assert np.array_equal(profile(flat,flat,yes),flat)
    noise = np.random.default_rng(934).normal(0,1.1,no.shape).astype('f')
    grain = flat+noise
    assert np.abs(profile(grain,grain,yes)-grain).max()<1e-5
    for s in (1.2,1.8,2.4,3.5):
        step = g(np.where(ramp>125.,181.,57.).astype('f'),s)
        assert np.array_equal(profile(step,step,no),step)
        out = profile(step,step,yes)
        assert 0<np.abs(step-out).max()<=3.89
        assert np.diff(out[350]).min()>=-1e-4
        assert np.allclose(out[:,633:647].sum(1),step[:,633:647].sum(1),atol=.01)
        assert np.diff(out[350]).max()>np.diff(step[350]).max()
        assert np.max(np.abs((238.-out)-profile(238.-step,238.-step,yes)))<.01
    real = qglint.build
    try:
        qglint.build=lambda a,b,edge,rest: lambda *x,index: rest
        control=qglint.make(120,125)
        assert control(index=117)!=qglint.polish
        assert all(control(index=i)==qglint.polish for i in range(118,250))
    finally:
        qglint.build=real
    print('V39 flat field, grain, ramps, support, polarity, bounds, shot routing passed')


if __name__=='__main__':
    test()
