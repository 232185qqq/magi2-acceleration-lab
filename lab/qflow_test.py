import math
import sys
from qflow import Correction, weight

if '--numpy' in sys.argv:
    import numpy as np
    class N(np.ndarray):
        def square(self):return self*self
        def mean(self,dim=None,keepdim=False):return np.ndarray.mean(self,axis=dim,keepdims=keepdim)
        def sqrt(self):return np.sqrt(self)
        def clamp_min(self,x):return np.maximum(self,x)
        def clamp_max(self,x):return np.minimum(self,x)
        def clamp(self,a,b):return np.clip(self,a,b)
        def amax(self):return self.max()
        def amin(self):return self.min()
        def abs(self):return np.abs(self)
    gen=np.random.default_rng(181)
    def noise(shape):return gen.standard_normal(shape).astype('f').view(N)
    def zeros(x):return np.zeros_like(x)
else:
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(181)
    def noise(shape):return torch.randn(*shape)
    def zeros(x):return torch.zeros_like(x)

def sample(constant=False,offset=0,gain=.24,steps=8):
    x=noise((48,8,4,3))
    v=noise(x.shape)
    ts=[7*(1.-j/steps)/(1.+6*(1.-j/steps)) for j in range(steps+1)]
    f=Correction(ts,gain,.025)
    for i in range(offset,steps):
        dv=v if constant else noise(x.shape)
        corr=f.predict(x,dv,i)
        if corr is None:corr=zeros(x)
        assert corr.abs().amax().item()<=.151
        if constant:assert corr.abs().amax().item()<2.e-5
        x=x-(ts[i]-ts[i+1])*dv+corr
    assert len(f.rows)==steps-offset and f.previous is None
    assert f.rows[0]['factor']==f.rows[-1]['factor']==0.
    assert max(v['relative_rms'] for v in f.rows)<=.02505
    assert any(x['factor']>0 for x in f.rows)==bool(gain)
    assert not any(x['relative_rms'] for x in f.rows if not x['factor'])
    return f
for n in (8,9,10):
    sample(True,0,steps=n)
    sample(False,2,steps=n)
    sample(False,3,gain=0.,steps=n)
    sample(False,5,gain=.35,steps=n)
for schedule in ([1,.1,.5,0],[1,.2,.2,0],[1,.9,.3]):
    try: Correction(schedule)
    except AssertionError:pass
    else:raise RuntimeError('bad schedule accepted')
if '--numpy' not in sys.argv:
    from types import SimpleNamespace as NS
    x=noise((48,8,4,3))
    c=NS(video=x,v=x.numel()//48,audio=torch.ones(6,7))
    schedule=[1,.96,.9,.83,.71,.66,.48,.31,0.]
    integ=Correction(schedule,.2,.018)
    def advance(c,j,out,end):
        c.video=c.video-(schedule[j]-schedule[end])*out[:c.v,:48].T.reshape_as(c.video)
    for j in range(8):
        integ.apply(advance,c,j,torch.randn(c.v+3,64,dtype=torch.bfloat16))
        assert c.video.shape==x.shape and c.video.dtype==torch.float32 and c.video.isfinite().all()
        assert c.audio.eq(1).all()
print('PASS', 'numpy' if '--numpy' in sys.argv else 'torch', 'Euler identity; 8-10 steps; strict prefix; zero endpoint; per-frame cap')
