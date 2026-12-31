"""CPU-only result integrity and perturbation tests, using tiny dummy tensors."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from qjoint_state import bound,record,prepare,perturb


def times(shift,extra=False):
    grid=(16.-torch.tensor([*range(0,16,2)]+([15.25] if extra else [])+[16],dtype=torch.float32))/16.
    return (shift*grid/(1.+(shift-1.)*grid)).tolist()


def expect_assert(fn):
    try:
        fn()
    except AssertionError:
        return
    raise RuntimeError('missing validation')


def test():
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    rng=torch.Generator().manual_seed(4256)
    with TemporaryDirectory(prefix='test-qjoint-') as d:
        root=Path(d)
        src,dest=root/'q07-source',root/'q07-derived'
        src.mkdir()
        dest.mkdir()
        v=torch.randn((48,3,5,7),generator=rng)
        a=torch.randn((5,64),generator=rng)
        save_file({'video':v},str(src/'final.safetensors'))
        h=dict(model=3,steps=8,seed=996,account=5,bf16=True,frames=250,fps=25,
               refs=2,input_refs=['a','b'],prompt_hash='test',condition_hash='ctx',
               grid=[3,5,7],attention_backend='mixfp8',schedule=times(7.),
               timecodes=times(3.),shift=7.,scales=[.65]*8,passed2=True,
               reused=0,peak_GiB=0.,wan=True,rows=[dict(seconds=3.) for _ in range(8)])
        record(src,h,a)
        (src/'timing.json').write_text(json.dumps(h))
        def trial(seed=889,updates=None):
            c=SimpleNamespace(video=torch.empty_like(v),audio=torch.empty_like(a))
            new=dict(h,steps=9,schedule=times(7.,True),timecodes=times(3.,True),
                     scales=h['scales']+[0.],attention_backend='cudnn')
            new.update(updates or {})
            base=prepare(c,dest,new,dict(parent=src.name,refine_kind='joint-low-v1',refine_seed=seed))
            assert torch.equal(base,v) and torch.equal(perturb(a,new['timecodes'][8],seed+2),c.audio)
            assert torch.equal(perturb(v,new['schedule'][8],seed+1),c.video)
            assert new['reused']==8 and new['inherited_seconds']==24.
            return c
        pair,repeat,other=trial(),trial(),trial(991)
        assert torch.equal(pair.video,repeat.video) and not torch.equal(pair.video,other.video)
        assert torch.equal(pair.audio,repeat.audio) and not torch.equal(pair.audio,other.audio)
        changed=v.clone()
        changed[:,1]+=25.
        changed[:,2]+=.001
        stats={}
        adjusted=bound(changed,v,stats)
        assert torch.equal(adjusted[:,0],v[:,0]) and torch.allclose(adjusted[:,2],changed[:,2])
        assert stats['n_limited']==1 and abs(stats['peak_output']-.115)<.00001
        expect_assert(lambda:trial(updates=dict(seed=997)))
        expect_assert(lambda:trial(updates=dict(input_refs=['b','a'])))
        expect_assert(lambda:trial(updates=dict(condition_hash='wrong')))
        expect_assert(lambda:trial(updates=dict(scales=[.8]*8+[0.])))
        expect_assert(lambda:trial(updates=dict(schedule=[1.]*9+[0.])))
        with (src/'last-audio.safetensors').open('ab') as extra:
            extra.write(b'X')
        expect_assert(trial)
        assert not torch.cuda.is_initialized()
        print('CPU joint round-trip x3; independent seeds; RMS by frame; bad inputs rejected x6')


if __name__=='__main__':
    test()
