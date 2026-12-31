"""Keep per-forward objects and copy-stream events within a single step."""
import gc
import time
import torch
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op') != 'predict' or data.get('confirm')!='qbounded':
        return base_perform(w,data)
    from qpages_ops import ensure_pages
    assert w.A==5 and data['version'] in (3,4) and not (w.R/'pause').exists()
    assert time.time()<data['deadline']<=(time.time()+86400)
    ensure_pages(w)
    def fence(module,inputs):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        w.report('forward GiB',w.gib(),w.avail())
    def boundary(module,inputs):
        torch.cuda.synchronize()
        if torch.cuda.memory_allocated()>(76<<30):
            gc.collect()
    handles=[]
    try:
        handles.append(w.m.register_forward_pre_hook(fence))
        for block in w.m.blocks:
            handles.append(block.register_forward_pre_hook(boundary))
        if data['version']==3:
            import qrenew
            return qrenew.run(w,dict(data,confirm='qrenew'))
        import qfourmix
        return qfourmix.run(w,dict(data,confirm='qfourmix'))
    finally:
        for hook in reversed(handles):
            hook.remove()
