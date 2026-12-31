"""Run real Double.forward and Stripe in a CPU-only, tiny mocked network.
If a pending read is rebound to the wrong slot a layer sees wrong bytes.
Exercise starts, shared prefixes, and cleanup on every streamed layer.
"""
import ast
import time
import contextlib
from types import SimpleNamespace as NS
from pathlib import Path
import tempfile


def extract(name,cls,ns):
    path=Path(__file__).with_name(name+'.py')
    code=ast.parse(path.read_text('utf8'))
    code.body=[q for q in code.body if isinstance(q,ast.ClassDef) and q.name==cls]
    assert len(code.body)==1
    exec(compile(code,str(path),'exec'),ns)
    return ns[cls]


torch=NS(cuda=NS(synchronize=lambda:None),empty_like=lambda a:bytearray(len(a)))
Double=extract('nightio','Double',dict(torch=torch,ops_v2=NS(context=lambda _:contextlib.nullcontext()),
                                       counter=lambda:0,Lake=object,time=time))
Stripe=extract('qstripe_io','Stripe',dict(Double=Double,Bank=Double))


class Layer:
    def __init__(self):
        self.before=[]
        self.after=[]
    def register_forward_pre_hook(self,f):
        self.before.append(f)
        return NS(remove=lambda:self.before.remove(f))
    def register_forward_hook(self,f):
        self.after.append(f)
        return NS(remove=lambda:self.after.remove(f))


class IOPool:
    def submit(self,fn,i,slot,arg):
        assert len(slot)==1
        assert all(k==0 for k in slot[0]), (i,slot)
        slot[0][0]=i
        return NS(result=lambda:dict(download=0))


class Tiny:
    def __init__(self,w,bad):
        self.blocks=[Layer() for _ in range(40)]
        self.w=w
        self.bad=bad
        self.seen=0
    def __call__(self):
        for i,v in enumerate(self.blocks):
            for f in v.before:f(v,())
            if i in self.w.stream:
                assert self.w.sources[i][0][0]==i
                self.seen+=1
                if i==self.bad:raise RuntimeError('injected exception')
                self.w.sources[i][0][0]=0
            for f in v.after:f(v,(),None)
        return 'ok'


def run(root,N,offset,bad=None):
    w=NS(A=5,avail=lambda:18.1,pipe=NS(src=None),R=root,pool=IOPool(),
         gpu=[20,21],host=[25,27,30,32,35],disk=list(range(20,38)),
         stream=[22,23,24,26,28,29,31,33,34,36,37],report=lambda *a:None)
    w.m=Tiny(w,bad)
    src=set(range(2,20))|set(w.host)
    w.sources=dict.fromkeys(src)
    e=Stripe.__new__(Stripe)
    e.w=w
    e.extra_local=e.slab=0
    e.bank=None
    e.steps=N
    e.alloc=lambda i:(bytearray(1),)
    e.pending={}
    e.io=IOPool()
    e.move=None
    e.log=[]
    e.prepare(2)
    e.align(offset)
    try:
        for j in range(offset,N):
            assert e.forward(j,{})=='ok'
            assert set(w.sources)==src
        assert bad is None and w.m.seen==11*(N-offset) and not e.pending
    except RuntimeError as err:
        assert bad is not None and str(err)=='injected exception'
    assert w.pipe.src is None and set(w.sources)==src
    assert not any(l.before or l.after for l in w.m.blocks)


with tempfile.TemporaryDirectory() as base:
    for steps in (8,9):
        for n in range(steps):
            run(Path(base),steps,n)
            for bad in [22,23,24,26,28,29,31,33,34,36,37]:
                run(Path(base),steps,n,bad)
print('Double.forward: 17/17 clean, 187/187 injected layer failures cleaned up')
