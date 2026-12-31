"""Offline end-to-end byte tests of the loader. No real torch, CUDA or network."""
import concurrent.futures as cf
import contextlib
import hashlib
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import patch

from elastic_cache import initial_sizes, extension_sizes, overlap_copy, spans
from qbank_data import split
from qguard_test import make, stub


class Bytes:
    """The small subset of GPU tensor operations used by Bank.copy."""
    def __init__(self, buf):
        self.buf=memoryview(buf)
        self.shape=(len(buf),)
    def __getitem__(self, region):
        return Bytes(self.buf[region])
    def copy_(self, src, non_blocking):
        assert non_blocking and self.shape == src.shape
        self.buf[:] = src.buf


class Rows:
    def __init__(self,shape):
        self.shape=shape
        self.rows=[Bytes(bytearray(shape[1])) for _ in range(shape[0])]
    def __getitem__(self, key):
        i,region=key
        return self.rows[i][region]


def exercise():
    mib=1<<20
    def first(n=181967,frames=188,free=35,res=60,peak=61,cap=512,pro=True):
        return initial_sizes(n,frames,95.59,free,res,peak,59,cap,pro6000=pro)
    assert first()==(512,384,256,128)
    assert first(cap=768)==first()
    assert first(n=182000)==first()
    assert first(n=182001)==(128,)
    assert first(n=235825,frames=250)==(128,)
    assert first(pro=False)==(128,)
    assert first(free=30)[0:1]!=(512,)
    assert first(peak=86)==(128,)
    assert first(cap=256)==(256,128)
    assert not first(free=float('nan'))
    assert extension_sizes(128,768,96,13,82,82,81)==(768,640,512,384,256)
    assert extension_sizes(128,512,96,13,82,82,81)[0]==512
    assert extension_sizes(128,768,96,13,82,85,81)[0]==384
    assert not extension_sizes(128,768,96,13,82,89,81)
    assert not extension_sizes(128,768,96,7,82,82,81)
    assert not extension_sizes(128,768,96,13,82,82,float('nan'))
    assert not extension_sizes(0,768,96,13,82,82,81)
    assert not extension_sizes(512,384,96,13,82,82,81)
    for left in range(1,5):
        for end in range(left,7):
            for start in range(end+1):
                parts=list(spans([left,6-left],end,start))
                assert [x for _,_,a,n in parts for x in range(a,a+n)]==list(range(start,end))
                assert all(offset+n <= [left,6-left][i] for i,offset,_,n in parts)
    for args in [([1,0],1),([1,2],4),([1],1,2)]:
        try: list(spans(*args))
        except ValueError:pass
        else:raise AssertionError('invalid extent')

    cuda=NS(mem_get_info=lambda:(13<<30,96<<30),memory_reserved=lambda:82<<30,
            max_memory_reserved=lambda:82<<30,max_memory_allocated=lambda:81<<30,
            current_stream=lambda:None,stream=lambda _:contextlib.nullcontext(),
            OutOfMemoryError=MemoryError)
    fake=stub('torch',cuda=cuda,uint8='uint8',frombuffer=lambda x,dtype:Bytes(x))
    source={i:b'abcdE'+bytes((k+i)%256 for k in range(58)) for i in range(2,10)}
    def read(i,parts,pool=None):
        for offset,view in parts:
            view[:]=source[i][offset:offset+len(view)]
    def digest(hdr,parts):
        return hashlib.sha256(hdr+b''.join(v for _,v in parts)).hexdigest()
    def fetch(url,n,region,i):
        if region[0]==15 and i==3:return False
        read(i,[region])
        return True
    bindings={'torch':fake,'qwide_io':stub('qwide_io',Wide=object),
              'mixed_io':stub('mixed_io',source=lambda i:('',63,hashlib.sha256(source[i]).hexdigest()),checksum=digest),
              'ring_io':stub('ring_io',bounds=lambda p,i,buf:make(buf),disk_read=lambda p,parts,pool:read(p.idx,parts))}
    ns={}
    p=Path(__file__).parent/'qguard_io.py'
    with patch.dict(sys.modules,bindings):
        exec(compile(p.read_bytes(),str(p),'exec'),ns)
    ns['split']=lambda parts,n:split(parts,n,4)
    b=object.__new__(ns['Bank'])
    b.bank=Rows((8,1))
    b.extension=None
    b.ids=tuple(range(10))
    b.closed=False
    b.slab=1
    b.elastic=True
    b.lock=threading.Lock()
    b.saved=set()
    b.verified={}
    b.retained={}
    b.stream=NS(wait_stream=lambda x:None,synchronize=lambda:None)
    b.budget=NS(read=fetch,disabled=lambda:False)
    b.stop_net=threading.Event()
    b.w=NS(report=lambda *args:None,paths=[NS(stat=lambda:NS(st_size=63),idx=i) for i in b.ids])
    b.pending={(2,0):None,(2,1):None}
    def move(i):
        buf=bytearray(63)
        row=b.move(i,buf,i-2)
        assert row['hash_ok'] and buf[5:]==source[i][5:]
        return row
    with cf.ThreadPoolExecutor(2) as io, cf.ThreadPoolExecutor(4) as pool:
        b.check=b.first=b.pool=b.net=pool
        rows=list(io.map(move,b.ids[2:]))
        assert rows[1].get('miss_count')==1 and not b.stop_net.is_set()
        assert b.saved==set(b.ids[2:])
        old=b.bank
        b.requested_slab=768
        b.slab=128*mib
        fake.empty=lambda *a,**kw:(_ for _ in ()).throw(MemoryError())
        assert b.reconsider()=='kept_after_allocation_failure'
        assert b.growth_check['attempted_MiB']==[768,640,512,384,256]
        assert b.bank is old and b.extension is None and b.slab==128*mib
        def allocate(shape,**kw):
            if shape[1]>384*mib:raise MemoryError()
            return Rows((shape[0],shape[1]//(128*mib)))
        fake.empty=allocate
        assert b.reconsider()=='appended'
        assert b.slab==512*mib and b.bank is old and b.extension.shape==(8,3)
        b.slab=4
        b.retained=dict.fromkeys(b.saved,1)
        list(io.map(move,b.ids[2:]))
        assert not b.retained
        assert all(bytes(b.bank.rows[i].buf)+bytes(b.extension.rows[i].buf)==source[i+2][48:52] for i in range(8))
        list(io.map(move,b.ids[2:]))
        assert not b.stop_net.is_set()
        b.extension=Rows((8,5))
        b.slab=6
        b.retained=dict.fromkeys(b.saved,1)
        list(io.map(move,b.ids[2:]))
        list(io.map(move,b.ids[2:]))
        assert not b.stop_net.is_set()
        b.extension.rows[0].buf[3]^=1
        assert move(2)['recovered'] and b.stop_net.is_set()
        started=threading.Event()
        release=threading.Event()
        done=threading.Event()
        def copier():
            started.set()
            assert release.wait(5)
            done.set()
        def read_failure():
            assert started.wait(5)
            release.set()
            raise IOError('simulated failure')
        try:overlap_copy(pool,copier,read_failure)
        except IOError:assert done.is_set()
        else:raise AssertionError('read error swallowed')
    print('Elastic cache: exact bytes on all eight slots, pressure, allocation fallback, growth, mixed misses, corruption and concurrent failure OK')


if __name__=='__main__':
    exercise()
