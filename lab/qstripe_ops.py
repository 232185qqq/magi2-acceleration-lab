"""Layout 4 retains the original sampler. Load management for layout 5 only."""
import time
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op')!='predict' or data.get('confirm')!='qstripe':
        return base_perform(w,data)
    from qpages_ops import ensure_pages
    assert w.A==5 and data['version'] in (3,4) and data['gpu']==2
    assert w.gpu==[20,21,22] and w.host==[25,27,30,32,35]
    assert not (w.R/'pause').exists() and time.time()<data['deadline']<=(time.time()+86400)
    assert w.stream==[23,24,26,28,29,31,33,34,36,37]
    ensure_pages(w)
    try:
        if data['version']==3:
            import qstripe_three
            return qstripe_three.run(w,dict(data,confirm='qrenew'))
        import qstripe_four
        return qstripe_four.run(w,dict(data,confirm='qfourmix'))
    finally:
        assert w.pipe.src is None and w.gpu==[20,21,22]
