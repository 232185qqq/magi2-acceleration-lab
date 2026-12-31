"""CPU-only schedule test with fake reads on two labelled buffers."""
import ast
from pathlib import Path
from types import SimpleNamespace

raw=Path(__file__).with_name('qstripe_io.py').read_text('utf8')
code=ast.parse(raw)
code.body=[n for n in code.body if isinstance(n,ast.ClassDef)]
ns=dict(Bank=object)
exec(compile(code,'qstripe_io.py','exec'),ns)
Stripe=ns['Stripe']

class Fake:
    def submit(self,fn,i,slot,extra):
        assert slot not in occupied
        occupied.add(slot)
        return i,slot

for steps in (8,9):
    for n in range(steps):
        occupied=set()
        engine=Stripe()
        engine.ids=[22,23,24,26,28,29,31,33,34,36,37]
        engine.slots=['a','b']
        engine.steps=steps
        engine.w=SimpleNamespace(pool=Fake())
        engine.io=Fake()
        engine.move=engine.readslot=None
        engine.origin=0
        engine.pending={}
        engine.schedule(0,0)
        engine.schedule(0,1)
        engine.align(n)
        for j in range(n,steps):
            for k,i in enumerate(engine.ids):
                actual,slot=engine.pending.pop((j,k))
                assert actual==i
                assert slot==engine.slots[(j*11+k)%2]
                assert slot==['a','b'][((j-n)*11+k)%2]
                occupied.remove(slot)
                engine.schedule(j,k+2)
        assert not occupied and not engine.pending
print('all 17 prefixes verified, 11 reads, two slots, no pending collisions')
