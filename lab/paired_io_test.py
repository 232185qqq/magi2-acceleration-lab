"""Exercise actual double-slot hook scheduling using labelled CPU buffers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from startup_layout import initial, layout

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'tools'))
from replay_reads import replay


class Hook:
    def __init__(self):
        self.before, self.after = [], []

    def register_forward_pre_hook(self, fn):
        self.before.append(fn)
        return NS(remove=lambda: self.before.remove(fn))

    def register_forward_hook(self, fn):
        self.after.append(fn)
        return NS(remove=lambda: self.after.remove(fn))


class Model:
    def __init__(self):
        self.blocks = [Hook() for _ in range(40)]

    def __call__(self, *, worker, stop):
        stamps = []
        for i, block in enumerate(self.blocks):
            for before in block.before:
                before(block, ())
            if i == stop:
                raise InterruptedError(i)
            if i in worker.gpu:
                stamps.append(i)
            elif 2 <= i < 38:
                stamps.append(worker.sources[i][0][0])
            for after in block.after:
                after(block, (), None)
        return stamps


def stub(name, **kw):
    obj = ModuleType(name)
    vars(obj).update(kw)
    return obj


def bank_type():
    class Lake:
        def __init__(self, w):
            self.w, self.log = w, []

        def close(self):
            pass
    cuda=NS(mem_get_info=lambda:(0,96<<30),max_memory_allocated=lambda:0,
            get_device_properties=lambda _:NS(total_memory=96<<30),synchronize=lambda:None)
    fake={'torch':stub('torch',cuda=cuda,empty_like=lambda t:bytearray(len(t))),
          'ops_v2':stub('ops_v2',context=lambda _:nullcontext()),
          'mixed_io':stub('mixed_io',load=None,source=None,checksum=None),
          'ring_io':stub('ring_io',counter=lambda:0,bounds=None,disk_read=None),
          'io_original':stub('io_original',Lake=Lake)}
    with patch.dict(sys.modules,fake):
        import qguard_io
        return qguard_io.Bank


def exercise(Bank, paired, stop=-1):
    disk=list(range(20,38))
    gpu,host,stream=initial(disk,True,paired=paired)
    assert layout(disk,gpu,paired=paired)==(host,stream)
    assert sorted(gpu+host+stream)==disk
    sources={i:(bytearray([i]),) for i in list(range(2,20))+host}
    w=NS(A=5,paired=paired,disk=disk,gpu=gpu,host=host,stream=stream,pipe=NS(src=None),
         avail=lambda:36,allow_hybrid=True,report=lambda *args:None,m=Model(),
         R=here,sources=sources)
    class Dry(Bank):
        def alloc(self, i):
            return (bytearray(1),)
        def emit(self, i, buf):
            buf[0][0]=i
            return dict(download=0)
        def readslot(self,i,buf,local):
            assert local and i in stream[:2]
            return self.emit(i,buf)
        def move(self,i,buf,index):
            assert i==stream[index+2]
            return self.emit(i,buf)
    with ThreadPoolExecutor(1) as w.pool:
        b=Dry(w,8)
        b.extra_local=0
        try:
            b.prepare(3)
            assert not b.history
            for j in range(8):
                result=b.forward(j,dict(worker=w,stop=stop))
                assert result==list(range(2,38))
                assert set(b.pending)==({(j+1,0),(j+1,1)} if j<7 else set())
            assert stop<0
        except InterruptedError as exc:
            assert stop>=0 and exc.args[0]==stop
        finally:
            b.close()
        assert all(not b.before and not b.after for b in w.m.blocks)
        assert not set(stream).intersection(w.sources)
        assert not b.pending and not b.slots


if __name__=='__main__':
    Bank=bank_type()
    exercise(Bank,False)
    exercise(Bank,True)
    for stop in range(40):
        exercise(Bank,True,stop)
    for args in [(range(2,20),True),(range(20,38),False)]:
        try:
            initial(*args,paired=True)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid layout accepted')
    stream=initial(range(20,38),True,paired=True)[2]
    assert all(y-x==4 for x,y in zip(stream,stream[2:]))
    assert replay([(120,0,[1]*10)]*8,stream)==[0.]*8
    # An artificially slow I/O trace should retain stalls.
    assert min(replay([(40,0,[20]*10)]*8,stream))>0
    for plan in ('q07-mix8','q07-low8','q07-wash9','q07-native16'):
        cmd=[sys.executable,'-B',str(here/'replay.py'),plan,'--paired-io','--hybrid','--direct-layout']
        r=subprocess.run(cmd,capture_output=True)
        if plan in ('q07-mix8','q07-low8'):
            assert r.returncode==0 and b'"paired_io": true' in r.stdout
        else:
            assert r.returncode!=0
    for missing in ['--hybrid','--direct-layout']:
        cmd=[sys.executable,'-B',str(here/'replay.py'),'q07-low8','--paired-io','--hybrid','--direct-layout']
        cmd.remove(missing)
        assert subprocess.run(cmd,capture_output=True).returncode != 0
    print('Paired loader OK: 36 labelled experts, 8 steps, 40 interrupted hooks and CLI gates')
