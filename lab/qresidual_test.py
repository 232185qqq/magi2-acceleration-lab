import numpy as np
from qresidual import correct


def test():
    rand=np.random.default_rng(6703)
    base=rand.normal(0,1.,(48,1,1,1)).astype('f')
    jitter=rand.normal(0,.090,(48,20,11,16)).astype('f')
    clean=np.broadcast_to(base,jitter.shape).copy()
    clean[:,10:]*=-1
    clean[:,:,:,9:]+=2.6
    x=clean+jitter
    before=x.copy()
    previous=clean+rand.normal(0,.05,x.shape).astype('f')
    temp,stats=correct(x,previous,9,11)
    assert np.array_equal(x,before) and stats['peak']<=.024001 and stats['median']>0
    assert np.array_equal(temp[:,7:14],before[:,7:14])
    assert np.array_equal(temp[:,[0,-1]],before[:,[0,-1]])
    assert np.mean((temp-clean)**2)<np.mean((x-clean)**2)
    assert np.array_equal(correct(x,x,9,11)[0],x)
    # Alter the content across the edit. The other side must remain bit exact.
    hard=x.copy()
    hard[:,10:]=rand.normal(7.,2.,hard[:,10:].shape)
    swapped=correct(hard,previous,9,11)[0]
    assert np.array_equal(temp[:,:10],swapped[:,:10])
    # Identical per-step correction everywhere has no innovation.
    same=np.broadcast_to(base,x.shape).copy()
    assert np.array_equal(correct(same,same*.91,9,11)[0],same)
    # Inputs with non-finite values must not silently enter the decoder.
    bad=previous.copy()
    bad[0,1,2,3]=np.nan
    try:
        correct(x,bad,9,11)
    except AssertionError:
        pass
    else:
        raise RuntimeError('accepted nonfinite data')
    print('fixture passed',round(stats['median'],5),round(stats['peak'],5))


if __name__=='__main__':
    test()
