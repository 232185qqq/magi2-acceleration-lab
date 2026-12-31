"""Offline regression tests on tiny synthetic data. No requests are issued."""
from pathlib import Path
import ast
import concurrent.futures as cf
import hashlib
import sys
import types
from unittest.mock import patch
from qbank_data import split,signature,transfer

here=Path(__file__).resolve().parent
src=(here/'qguard_io.py').read_text('utf8')
ast.parse(src)
def stub(name,**fields):
    m=types.ModuleType(name)
    for k,v in fields.items():setattr(m,k,v)
    return m

def make(data):
    parts=[]
    offset=5
    for size in [2,32,1,4,16,3]:
        parts.append((offset,memoryview(data)[offset:offset+size]))
        offset+=size
    return b'abcdE',parts

def run():
    base=b'abcdE'+bytes(range(58))
    expected=hashlib.sha256(base).hexdigest()
    def check(hdr,parts):
        h=hashlib.sha256(hdr)
        for _,v in parts:h.update(v)
        return h.hexdigest()
    def get(path,parts,pool):
        for off,v in parts:v[:]=base[off:off+len(v)]
    def deliver(url,n,it):
        get(None,[it],None)
        return True
    with cf.ThreadPoolExecutor(3) as pool:
        for used in (0,1,2,3,4):
            data=bytearray(63)
            hdr,parts=make(data)
            net,disk,mem=split(parts,used,4)
            assert len(net)==9 and sum(len(v) for _,v in net)==36
            mem[:]=base[48:48+used]
            def grab(it):
                if it[0]==15:return False
                return deliver(None,0,it)
            missed=transfer(pool,net,lambda:get(None,disk,pool),grab)
            assert len(missed)==1 and missed[0][0]==15
            get(None,missed,pool)
            assert check(hdr,parts)==expected
            sig=signature(pool,hdr,parts,2)
            data[20]^=1
            assert sig!=signature(pool,hdr,parts,2)
    env={'torch':stub('torch'),'qwide_io':stub('qwide_io',Wide=object),
        'mixed_io':stub('mixed_io',source=lambda i:('',len(base),expected),checksum=check),
        'ring_io':stub('ring_io',bounds=lambda p,i,buf:make(buf),disk_read=get)}
    ns={}
    with patch.dict(sys.modules,env):
        exec(compile(src,str(here/'qbank_io.py'),'exec'),ns)
    ns['fetch']=deliver
    ns['split']=lambda p,n:split(p,n,4)
    klass=ns['Bank']
    class Test(klass):
        def __init__(self):
            self.verified={};self.saved=set();self.cache={};self.retained={}
            self.stop_net=ns['threading'].Event()
            self.slab=2
            self.budget=types.SimpleNamespace(disabled=lambda:False,read=lambda u,n,it,i:deliver(u,n,it))
            self.ids=tuple(range(10))
            self.w=types.SimpleNamespace(paths=[types.SimpleNamespace(
                stat=lambda:types.SimpleNamespace(st_size=len(base)))]*10)
        def copy(self,idx,v,fill):
            if fill:self.cache[idx]=bytes(v)
            else:v[:]=self.cache[idx]
    w=Test()
    with cf.ThreadPoolExecutor(4) as pool,cf.ThreadPoolExecutor(2) as io:
        w.pool=w.net=w.check=w.first=pool
        for _ in range(3):
            a,b=bytearray(63),bytearray(63)
            jobs=[io.submit(w.move,i,t,i-2) for i,t in [(2,a),(3,b)]]
            assert all(f.result()['hash_ok'] for f in jobs)
            assert bytes(a[5:])==bytes(b[5:])==base[5:]
        w.budget.read=lambda u,n,it,i:False if it[0]==15 else deliver(u,n,it)
        a=bytearray(63)
        s=w.move(2,a,0)
        assert s['miss_count']==1 and s['recovered'] and s['hash_ok'] and not w.stop_net.is_set()
        assert bytes(a[5:])==base[5:]
        # On growth we still consume two verified bytes, then extend to four.
        w.budget.read=lambda u,n,it,i:deliver(u,n,it)
        w.retained={i:2 for i in w.saved}
        w.slab=4
        assert w.move(2,a,0)['hash_ok'] and bytes(a[5:])==base[5:]
        assert len(w.cache[0])==4 and 2 not in w.retained and w.retained[3]==2
        assert w.move(2,a,0)['hash_ok'] and bytes(a[5:])==base[5:]
        w.cache[0]=b'XXXX'
        s=w.move(2,a,0)
        assert s['recovered'] and w.stop_net.is_set() and bytes(a[5:])==base[5:]
    print('bank reader OK: byte coverage, missed range, hash, 2 slots, bad cache recovery')

    # Emulate a completed mixed step. New slots must be repopulated before use.
    fake=types.SimpleNamespace(mem_get_info=lambda:(35<<30,96<<30),
        memory_reserved=lambda:60<<30,max_memory_reserved=lambda:84<<30,
        max_memory_allocated=lambda:81<<30,current_stream=lambda:None,
        OutOfMemoryError=MemoryError)
    test=Test()
    test.w.report=lambda *args:None
    test.requested_slab=512
    test.closed=False
    test.slab=128<<20
    class FakeBank:
        def __init__(self,shape):
            self.shape=shape
            self.rows={}
        def __getitem__(self,item):
            if isinstance(item,int):return self.rows[item]
            index,region=item
            assert region.stop==128<<20
            return types.SimpleNamespace(copy_=lambda src:self.rows.update({index:src}))
    test.bank=FakeBank((8,128<<20))
    test.bank.rows={0:'a',2:'b'}
    old=test.bank
    import contextlib
    test.stream=types.SimpleNamespace(synchronize=lambda:None,wait_stream=lambda x:None)
    fake.stream=lambda _:contextlib.nullcontext()
    test.lock=ns['threading'].Lock()
    test.saved={2,4}
    test.verified={2:'verified'}
    test.pending={(2,0):object(), (2,1):object(), (2,2):object()}
    assert test.reconsider()=='prefetch_in_progress'
    del test.pending[2,2]
    ns['torch'].cuda=fake
    ns['torch'].uint8=object()
    def fail(*a,**kw):
        raise MemoryError()
    ns['torch'].empty=fail
    assert test.reconsider()=='kept_after_allocation_failure'
    assert test.bank is old and test.saved=={2,4}
    ns['torch'].empty=lambda shape,**kw:FakeBank(shape)
    assert test.reconsider()=='expanded'
    assert test.slab==512<<20 and test.bank.shape==(8,512<<20)
    assert test.bank.rows==old.rows and test.verified=={2:'verified'}
    assert test.saved=={2,4} and test.retained=={2:128<<20,4:128<<20}
    assert test.reconsider()=='unchanged'
    print('Cache growth at step boundary: concurrent-read, OOM, partial growth and digest checks passed')

if __name__=='__main__':run()
