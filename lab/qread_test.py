from qread_limit import ReadBudget
import io,sys,types
from unittest.mock import patch

def test():
    clock=[1.]
    obj=ReadBudget(lambda:clock[0])
    obj.fault(20,'timeout')
    assert obj.disabled()
    clock[0]+=180
    assert not obj.disabled()
    obj.fault(25,'interrupted')
    clock[0]+=10000
    assert obj.disabled()
    class Response:
        def __enter__(self):
            return self
        def __exit__(self,*args):
            return False
    r=Response()
    for status,spec,data,success,hard in [
        (206,'bytes 2-4/10',b'abc',True,False),
        (206,'bytes 2-4/10',b'a',False,False),
        (206,'bytes 3-5/10',b'abc',False,True),
        (200,'',b'abc',False,True),
        (429,'',b'',False,True),
        (403,'',b'',False,True),
        (503,'',b'',False,True),
    ]:
        budget=ReadBudget(lambda:clock[0])
        r.status_code=status
        r.headers={'Content-Range':spec}
        r.raw=io.BytesIO(data)
        out=memoryview(bytearray(3))
        mock=types.SimpleNamespace(get=lambda url,**kw:r)
        with patch.dict(sys.modules,{'requests':mock}):
            assert budget.read('example',10,(2,out),15)==success
        assert budget.disabled() is not success
        if success:assert bytes(out)==data
        clock[0]+=200
        assert budget.disabled()==hard
    print('budget OK: ranges, truncated read, permanent HTTP stop, cooldown, repeat failure')

if __name__=='__main__':
    test()
