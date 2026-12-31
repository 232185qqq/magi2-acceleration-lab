"""CPU tests for shape-only plan handoff and command isolation."""
import contextlib
import gc
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from threading import Event, get_ident
from types import SimpleNamespace as NS
from unittest.mock import patch
import weakref
from dense_staging import Ahead, packed_spec, tensor_key, _compile


class Tensor:
    def __init__(self,heads=8,step=1024):
        self.shape=(1,heads,181967,128)
        self.dtype='bfloat16'
        self.device='cuda:0'
        self.strides=(step*181967,128,step,1)
    def stride(self):
        return self.strides


def test():
    seen=[]
    owner=get_ident()
    allow,ready=Event(),Event()
    def build(specs):
        assert get_ident()!=owner
        assert specs[1].stride()==(181967*1024,128,1024,1)
        assert specs[0].size(-2)==181967
        ready.set()
        assert allow.wait(5)
        return ('plan',91)
    ts=[Tensor(64,8192),Tensor(8,2048),Tensor(8,2048)]
    weak=weakref.ref(ts[0])
    key=tensor_key(tuple(packed_spec(x) for x in ts))
    record={}
    worker=Ahead(record,build,seen.append)
    worker.start(ts)
    assert ready.wait(4)
    worker.start(ts)
    del ts
    gc.collect()
    assert weak() is None
    allow.set()
    assert worker.take(key)==('plan',91)
    assert record['status']=='adopted' and worker.take(key) is None
    worker.close()
    assert not seen and worker.pool is None
    ts=[Tensor(64,8192),Tensor(),Tensor()]
    for index in range(4):
        different=list(key)
        fields=list(different[0])
        fields[index]=None
        different[0]=tuple(fields)
        a=Ahead({},build,seen.append)
        a.start(ts)
        assert a.take(tuple(different)) is None
        assert a.report['status']=='discarded_shape'
        a.close()
    assert seen==[('plan',91)]*4
    ready.clear()
    a=Ahead({},build,seen.append)
    a.start(ts)
    assert ready.wait(4)
    a.close()
    a.close()
    assert a.pool is None and seen==[('plan',91)]*5
    bad=Ahead({},build,seen.append)
    bad.start([Tensor(2)])
    assert bad.report['status']=='start_failed' and bad.take(key) is None
    for reason in ('unsupported plan','illegal memory access'):
        def fail(_):
            raise RuntimeError(reason)
        a=Ahead({},fail,seen.append)
        a.start(ts)
        try:
            assert a.take(key) is None
            assert reason=='unsupported plan' and a.report['status']=='build_failed'
        except RuntimeError as exc:
            assert str(exc)==reason=='illegal memory access'
        finally:
            a.close()
        assert a.pool is None

    # Real guard control flow with the hardware-facing methods replaced.
    made=[]
    deleted=[]
    def create():
        made.append(1)
        return len(made)
    def broken(*args,**kw):
        assert kw['defer_scalars']
        raise RuntimeError('plan unsupported')
    bindings={'torch':NS(cuda=NS(device=lambda _:contextlib.nullcontext())),
              'cudnn':NS(create_handle=create,destroy_handle=deleted.append),
              'qfrost':NS(Plan=broken)}
    env='CUDNN_FRONTEND_ENABLE_FROST_ENGINES'
    with patch.dict(sys.modules,bindings), patch.dict(os.environ,{env:'1'}):
        import qmix_attn as mix
        a=Ahead({},_compile,seen.append)
        a.start(ts)
        assert a.take(key) is None and deleted==[1]
        mix.Plan=lambda *args: 'fallback'
        g=mix.Guard([1],.075)
        g.ahead=Ahead({},build,seen.append)
        g.ahead.start(ts)
        g.build(*ts)
        assert (g.plan,g.h)==('plan',91)
        g.close()
        g.close()
        assert deleted==[1,91]
        g=mix.Guard([1],.075)
        g.ahead=Ahead({},lambda _:(_ for _ in ()).throw(RuntimeError('shape')),seen.append)
        g.ahead.start(ts)
        g.build(*ts)
        assert g.plan=='fallback' and g.h==2 and g.build_report['sync_build_s']>=0
        g.close()
        assert deleted==[1,91,2]
    here=Path(__file__).resolve().parent
    root=here.parent
    args=[sys.executable,'-B',str(here/'new_scene.py'),str(root/'prompts/R07.txt'),
          str(root/'references/court/elf.png'),str(root/'references/court/arcade.png'),
          '--seed','207','--frames','188','--direct-layout','--cache-mib','512','--hybrid']
    plans=[]
    for mode in ['standard','write','ahead','both']:
        data=json.loads(sp.check_output(args+['--attention-mode',mode]))
        assert data.pop('attention_mode')==mode
        plans.append(data)
    assert all(p==plans[0] for p in plans)
    print('Plan handoff, no tensor retention, 4 mismatch types, release, synchronous fallback and four offline plans OK')


if __name__=='__main__':
    test()
