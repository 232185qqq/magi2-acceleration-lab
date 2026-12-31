"""Layout 4 retains the original sampler. Load management for layout 5 only."""
import time
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op')!='predict' or data.get('confirm')!='qlayer':
        return base_perform(w,data)
    from qpages_ops import ensure_pages
    assert w.A==5 and data['version']==3 and data['gpu']==2
    assert w.gpu==[20,21,22] and w.host==[25,27,30,32,35]
    assert not (w.R/'pause').exists() and time.time()<data['deadline']<=(time.time()+86400)
    assert w.stream==[23,24,26,28,29,31,33,34,36,37]
    ensure_pages(w)
    try:
        import qlayer_three
        return qlayer_three.run(w,data)
    finally:
        assert w.pipe.src is None and w.gpu==[20,21,22]
