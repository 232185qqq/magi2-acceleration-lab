"""Make room for the first FP8 graph without reducing model precision.

The existing ordered ten expert reader slots do not change. The resident
expert just before that sequence uses the worker's standard file-backed
path, independently from the ten streamed blocks. Restore it at exit.
"""
import time
import gc
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op')!='predict' or data.get('confirm')!='qmargin':
        return base_perform(w,data)
    from qpages_ops import ensure_pages
    from speed_v2 import swap
    from mixed_io import source
    import qmix_attn
    assert w.A==5 and data['version'] in (3,4) and w.gpu==[20,21,22]
    assert not (w.R/'pause').exists() and time.time()<data['deadline']<=(time.time()+86400)
    ensure_pages(w)
    block=22
    disk=w.paths[block]
    assert disk==w.P/'experts-22.safetensors' and not disk.is_symlink()
    assert block not in w.sources and block not in w.stream
    assert disk.stat().st_size==source(block)[1]
    ordered=tuple(w.stream)
    assert len(ordered)==10 and min(ordered)==23
    state={'changed':False,'trace':False}
    def prepare(module,inputs):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        guard=qmix_attn.state
        assert guard is not None and w.pipe.src is None
        j=guard.j
        state['trace']=False
        if not state['changed'] and j in data['mix_steps']:
            before=w.gib()
            swap(w,2)
            assert w.gpu==[20,21] and tuple(w.stream)==(block,)+ordered
            assert isinstance(w.expert(block)._gptq_int4,w.Paged)
            assert before-w.gib()>6.5
            state['changed']=True
            state['trace']=True
            w.status('predict')
        w.report('margin step',j+1,'resident',len(w.gpu),w.gib(),w.avail())
    def boundary(i):
        def check(module,args):
            if state['trace']:
                torch.cuda.synchronize()
                before=w.gib()
                gc.collect()
                w.report('transition',i,before,w.gib())
        return check
    handles=[]
    try:
        handles.append(w.m.register_forward_pre_hook(prepare))
        for i in (0,1,2,3,4,5,6,9,14,20,22,23,37):
            handles.append(w.m.blocks[i].register_forward_pre_hook(boundary(i)))
        if data['version']==3:
            import qrenew
            return qrenew.run(w,dict(data,confirm='qrenew'))
        import qfourmix
        return qfourmix.run(w,dict(data,confirm='qfourmix'))
    finally:
        for h in reversed(handles):
            h.remove()
        if len(w.gpu)!=3:
            assert w.gpu==[20,21] and tuple(w.stream)==(block,)+ordered
            swap(w,3)
        assert w.gpu==[20,21,22] and tuple(w.stream)==ordered
