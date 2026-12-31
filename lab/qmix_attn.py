"""Selective FP8 SDPA, with BF16 boundaries and an error check on live tokens.

The FP8 tensors and plan never leave this process. Errors are measured on the
gated result, i.e. after MAGI's sink token. Unsupported/unsafe calls use the
ordinary dense BF16 implementation. The result and LSE types stay BF16/FP32.
"""
import json
import os
import gc
import time
from pathlib import Path
import torch
from qfrost import Plan

calls = 0
first_shape = disabled = None
state = None


def gated(tensor, lse, sink):
    gate = torch.sigmoid(lse.float() - sink.float().reshape(1, -1, 1))
    return tensor.float() * gate[..., None]


def packed(t):
    # A V view cut from a fused QKV projection can have holes between
    # consecutive tokens. FP8 pack uses empty_like, which compacts those
    # holes, so describe and pass the very same compact layout to cuDNN.
    h, n, size = t.shape[1:]
    if t.stride()[1:] == (size,h*size,1):
        return t
    out = t.transpose(1,2).contiguous().transpose(1,2)
    if out.stride()[1:] != (size,h*size,1):
        raise ValueError("unexpected SDPA projection layout")
    return out


def compare(q, k, v, y, lse, sink, idx):
    # Each sparse set of queries still attends to every key. Equal distances
    # within a step, fresh offset per layer, and samples at the reference tail.
    sub = q.index_select(2, idx)
    expected, ref_lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention.default(
        sub, k, v, 0., False)
    n = idx.numel()
    ref_lse = ref_lse[:, :, :n]
    observed = lse.index_select(2, idx)
    a = gated(expected, ref_lse, sink)
    b = gated(y.index_select(2, idx), observed, sink)
    ldiff = (observed - ref_lse).abs()
    diff = (b - a)
    dot = (a * b).sum()
    sa = a.square().sum().clamp_min(1e-12)
    sb = b.square().sum().clamp_min(1e-12)
    finite_l = torch.isfinite(torch.stack(tuple(torch.aminmax(lse)))).all()
    finite_y = torch.isfinite(torch.stack(tuple(torch.aminmax(y)))).all()
    vals = torch.stack([(diff.square().sum()/sa).sqrt(), dot/(sa*sb).sqrt(),
                        ldiff.mean(), ldiff.max(), diff.abs().max(), finite_l, finite_y])
    return vals.tolist()


def output(q, y, lse, sink, valid):
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    for i in range(0, valid, 4096):
        part = gated(y[:, :, i:i+4096], lse[:, :, i:i+4096], sink)
        result[:, i:i+part.size(2)].copy_(part.transpose(1, 2))
        del part
    if valid < q.size(1):
        result[:, valid:].zero_()
    return result


class Guard:
    def __init__(self, steps, tol, band=2):
        self.steps = frozenset(steps)
        self.tol, self.band = tol, band
        self.plan = self.h = self.key = None
        self.ahead = None
        self.build_report = {}
        self.direct_output = False
        self.rows = []
        self.blocked = set()
        self.fault = None
        self.j = -1
        self.i = 0

    def begin(self, j):
        assert j == self.j+1 and (j == 0 or self.i == 40)
        self.j, self.i = j, 0
        self.row = dict(step=j+1, accepted=0, checked=0, bf16=0, rejected=[],
                        peak_rel=0., min_cos=1., lse_max=0., max_abs=0.,
                        probe_ms=0., causes=[], fallback=self.fault)
        self.rows.append(self.row)

    def select(self):
        i = self.i
        self.i += 1
        return (self.j in self.steps and self.band <= i < 40-self.band
                and i not in self.blocked and not self.fault)

    def build(self, q, k, v):
        key = tuple((t.shape, t.stride(), t.dtype, t.device) for t in (q, k, v))
        if self.plan is not None:
            assert key == self.key
            return
        if self.ahead is not None:
            ready = self.ahead.take(key)
            if ready is not None:
                self.plan, self.h = ready
                self.key = key
                return
        opt = 'CUDNN_FRONTEND_ENABLE_FROST_ENGINES'
        previous = os.environ.get(opt)
        start = time.perf_counter()
        try:
            os.environ[opt] = '1'
            import cudnn
            self.h = cudnn.create_handle()
            self.plan = Plan(q, k, v, True, self.h)
            self.build_report['sync_build_s'] = round(time.perf_counter()-start,6)
            self.key = key
        finally:
            if previous is None:
                os.environ.pop(opt, None)
            else:
                os.environ[opt] = previous

    def close(self):
        if self.ahead is not None:
            self.ahead.close()
            self.ahead = None
        if self.h is not None:
            import cudnn
            self.plan = self.key = None
            cudnn.destroy_handle(self.h)
            self.h = None

    def run(self, q, k, v, sink, full, valid):
        q,k,v = packed(q),packed(k),packed(v)
        self.build(q, k, v)
        if self.direct_output:
            from dense_staging import pack_into
            self.plan.pack = pack_into
        y, lse = self.plan(q, k, v)
        t1 = torch.cuda.Event(enable_timing=True)
        t2 = torch.cuda.Event(enable_timing=True)
        t1.record()
        slots = torch.arange(120, device=q.device, dtype=torch.long)
        phase = (self.i*317 + self.j*911) % 1021
        idx = ((slots*1021 + phase)*valid) // (1021*120)
        idx = torch.cat((idx, torch.linspace(max(0, valid-8600), valid-1, 8,
                                            device=q.device, dtype=torch.long)))
        rel, cos, avg, worst, peak, finite_l, finite_y = compare(q, k, v, y, lse, sink, idx)
        t2.record()
        t2.synchronize()
        r = self.row
        r['probe_ms'] += round(t1.elapsed_time(t2), 3)
        r['checked'] += 1
        if not (finite_l and finite_y and 0 <= rel < 10 and -1.1 < cos < 1.1 and worst < 1e4):
            self.fault = r['fallback'] = 'nonfinite_or_out_of_range'
            return None
        if rel > self.tol or cos < 1 - .51*self.tol**2 or avg > .13 or worst > 1.25:
            r['rejected'].append(self.i-1)
            self.blocked.add(self.i-1)
            r['causes'].append([self.i-1, round(rel, 6), round(cos, 6), round(avg, 5), round(worst, 5)])
            if len(self.blocked) >= 15:
                self.fault = r['fallback'] = 'layer_error_limit'
            return None
        for name, x in [('peak_rel', rel), ('min_cos', cos), ('lse_max', worst), ('max_abs', peak)]:
            r[name] = round((min if name == 'min_cos' else max)(r[name], x), 6)
        r['accepted'] += 1
        if self.direct_output:
            from dense_staging import write_mixed
            return write_mixed(full,y,lse,sink,valid)
        return output(full, y, lse, sink, valid)


def ready(steps, tol):
    global state, calls, disabled, first_shape
    import qfast_attn
    assert state is None and sorted(set(steps)) == list(steps) and set(steps) <= set(range(1, 7))
    assert .03 <= tol <= .085 and torch.cuda.get_device_capability() == (12, 0)
    baseline = qfast_attn.ready()
    name = Path('single_v2')/'qfrost_235785_fp8-bf16.json'
    test = json.loads(name.read_text())['fp8']
    smoke = json.loads(Path('single_v2/qmix_smoke_v2.json').read_text())
    assert test['speedup'] > 1.20 and test['rel'] < .09 and test['cos'] > .995
    assert smoke['pass'] and smoke['strided_kv'] and smoke['accepted'] == 2 and smoke['fallback'] == 1
    calls, disabled, first_shape = 0, None, None
    state = Guard(steps, tol)
    return dict(reference=baseline, fp8=test, limits=dict(relative=tol, guard_layers=2,
                steps=[i+1 for i in steps], queries=128))


def close():
    global state
    if state is not None:
        state.close()
        state = None


def attn(self, q, k, v, valid, sink, **kw):
    global calls, first_shape
    assert kw.get('kv_cache') is None and q.is_cuda and q.dtype == torch.bfloat16
    assert 0 < valid <= q.shape[1] and self.dim == q.size(-1)
    Q, K, V = [t[:, :valid].transpose(1, 2) for t in (q, k, v)]
    if first_shape is None:
        first_shape = [list(Q.shape), list(K.shape), list(Q.stride())]
    calls += 1
    if state.select():
        try:
            ans = state.run(Q, K, V, sink, q, valid)
            if ans is not None:
                return ans
        except (RuntimeError, ImportError, ValueError, AttributeError, TypeError) as exc:
            msg = str(exc).lower()
            if any(t in msg for t in ('illegal memory access', 'misaligned address', 'device-side assert')):
                raise
            state.fault = state.row['fallback'] = type(exc).__name__ + ' ' + ' '.join(msg.split())[:150]
        if state.fault:
            state.close()
            gc.collect()
            torch.cuda.empty_cache()
    import qfast_attn
    state.row['bf16'] += 1
    if state.direct_output:
        from dense_staging import write_gate
        kw['_dense_writer'] = write_gate
    result = qfast_attn.attn(self, q, k, v, valid, sink, **kw)
    if state.ahead is not None and state.j == 0 and state.i == 1:
        state.ahead.start((Q,K,V))
    return result
