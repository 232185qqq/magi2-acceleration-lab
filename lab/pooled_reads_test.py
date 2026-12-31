"""Verify keep-alive pool ownership, fallback and shutdown without networking."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import io
import sys
import threading
import types
from unittest.mock import patch
from qread_limit import ReadBudget

created=[]
calls=[]
class Session:
    def __init__(self):
        self.tid=threading.get_ident()
        self.cookies={'old':'no'}
        self.closed=False
        created.append(self)
    def get(self,url,*,headers,stream,timeout):
        assert threading.get_ident()==self.tid
        assert not self.cookies and not self.closed
        self.cookies['old']='no'
        assert headers=={'Range':'bytes=2-4','Accept-Encoding':'identity'}
        assert stream and timeout==(6,12)
        calls.append(url)
        return nullcontext(types.SimpleNamespace(status_code=206 if url=='ok' else 429,
            headers={'Content-Range':'bytes 2-4/10'},raw=io.BytesIO(b'abc')))
    def close(self):
        self.closed=True


def test():
    b=ReadBudget()
    b.pooled=True
    sync=threading.Barrier(9,timeout=8)
    def worker(n):
        sync.wait()
        for _ in range(n):
            buf=bytearray(3)
            assert b.read('ok',10,(2,memoryview(buf)),33) and bytes(buf)==b'abc'
    with patch.dict(sys.modules,{'requests':types.SimpleNamespace(Session=Session)}):
        with ThreadPoolExecutor(9) as pool:
            list(pool.map(worker,[64]*9))
            assert len(created)==9 and len(calls)==576
            assert not pool.submit(b.read,'limit',10,(2,memoryview(bytearray(3))),33).result()
            assert not pool.submit(b.read,'ok',10,(2,memoryview(bytearray(3))),33).result()
            assert len(calls)==577 and b.disabled()
        b.close()
        b.close()
        assert not b.read('ok',10,(2,memoryview(bytearray(3))),33)
        assert not b.sessions and all(s.closed for s in created)
    print('576 simulated ranges, 9 worker-owned session objects, 429 fallback and shutdown OK')


if __name__=='__main__':
    test()
