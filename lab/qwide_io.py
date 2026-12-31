"""Interleave disk-only experts with the five disk-backed RAM copies.
The module never edits a weight file, loads only verified local bytes and
preserves one-to-one layer identity on each successful single-block exchange.
"""
import hashlib, time, gc, torch
from nightio import Double
from mixed_io import load

from startup_layout import layout

def balance(w,engine,normal=False):
    assert w.A in (4,5) and w.avail()>16.75 and w.pipe.src is None
    want_host,want_stream=layout(w.disk,w.gpu,normal,paired=getattr(w,"paired",False))
    assert set(w.host)==set(w.sources).intersection(w.disk)
    assert set(w.gpu).union(w.host,w.stream)==set(w.disk)
    assert len(w.gpu)==3 and len(w.host)==5 and len(w.stream)==10 and len(w.sources)==23
    need=sorted(set(want_host)-set(w.host))
    drop=sorted(set(w.host)-set(want_host))
    assert len(need)==len(drop)
    history=[]
    if not need:return history
    # One unoccupied host buffer. Before any pointer is changed, its bytes
    # must match the source digest and its tensor shapes must match the cache.
    for new,old in zip(need,drop):
        assert not (w.R/'pause').exists() and w.avail()>16
        staging=engine.alloc(new)
        assert new in w.stream and old in w.host and old in w.sources and new not in w.sources
        assert w.paths[new].parent==w.P and w.paths[old].parent==w.P
        assert all(x.shape==y.shape and x.dtype==y.dtype and x.is_contiguous() and y.is_contiguous()
                   for x,y in zip(staging,w.sources[old])) and len(staging)==6
        assert len(w.expert(new)._gptq_int4._forward_hooks)==len(w.expert(old)._gptq_int4._forward_hooks)==0
        assert w.expert(new)._gptq_int4.i==new and w.expert(old)._gptq_int4.i==old
        row=load(w.paths[new],new,staging,engine.pool,online=False,verified=None)
        assert row['hash_ok'] and not row['download']
        host=sorted((set(w.host)-{old})|{new})
        stream=sorted((set(w.stream)-{new})|{old})
        # No GPU use during this exchange. The worker serializes all model calls.
        w.sources[new]=staging
        del w.sources[old], staging
        w.host[:]=host
        w.stream[:]=stream
        w.state.update(ram=sorted(w.sources),stream=w.stream)
        w.status('tuning')
        w.report('interleave',old,'->',new,round(row['total_s'],1),w.avail())
        history.append(dict(out_block=old,into_ram=new,verified=True,seconds=row['total_s']))
    gc.collect()
    assert want_host==w.host and want_stream==w.stream
    assert not set(w.stream).intersection(w.sources) and len(w.sources)==23
    return history

class Wide(Double):
    def prepare(self,gpu):
        self.history=balance(self.w,self,normal=False)
        super().prepare(gpu)
        self.w.report('interleaved',self.ids,'new',len(self.history))
