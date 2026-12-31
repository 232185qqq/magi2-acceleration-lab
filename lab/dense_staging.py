"""Optional dense-attention staging. Does not change attention masks or sampling.

All compiler inputs are shape metadata. Never pass a live projection to the
background builder, nor change process environment variables in its thread.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class Spec:
    shape: tuple
    strides: tuple
    dtype: object
    device: object

    def size(self, axis):
        return self.shape[axis]

    def stride(self):
        return self.strides


def packed_spec(x):
    # Mirror qmix_attn.packed, including the batch stride on sliced views.
    batch, heads, n, width = x.shape
    if batch != 1 or heads not in (8,64) or n <= 1 or width != 128:
        raise ValueError('Unsupported MAGI-2 attention shape')
    inner = (width, heads*width, 1)
    strides = tuple(x.stride())
    if strides[1:] != inner:
        strides = (n*heads*width, *inner)
    return Spec(tuple(x.shape), strides, x.dtype, x.device)


def tensor_key(tensors):
    return tuple((tuple(t.shape),tuple(t.stride()),t.dtype,t.device) for t in tensors)


def _compile(specs):
    import cudnn
    import torch
    from qfrost import Plan
    if os.environ.get('CUDNN_FRONTEND_ENABLE_FROST_ENGINES') != '1':
        raise RuntimeError('Enable FROST in the isolated child before launching')
    with torch.cuda.device(specs[0].device):
        handle = cudnn.create_handle()
        try:
            plan = Plan(*specs, True, handle, defer_scalars=True)
        except BaseException:
            cudnn.destroy_handle(handle)
            raise
        return plan, handle


def _release(pair):
    import cudnn
    import torch
    plan, handle = pair
    with torch.cuda.device(plan.device):
        cudnn.destroy_handle(handle)


class Ahead:
    """One pending plan per inference. Transfer ownership on an exact key match."""
    def __init__(self, report, build=_compile, release=_release):
        self.report = report
        self.build = build
        self.release = release
        self.pool = self.future = self.key = None
        self.launched = False
        self.report['status'] = 'not_started'

    def start(self, tensors):
        if self.launched:
            return
        self.launched = True
        try:
            specs = tuple(packed_spec(x) for x in tensors)
            self.key = tensor_key(specs)
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='magi-plan')
            self.report['status'] = 'building'
            self.future = self.pool.submit(self._timed, specs)
        except (ValueError,RuntimeError,ImportError) as exc:
            self.report.update(status='start_failed',error=type(exc).__name__)
            self._join()

    def _timed(self, specs):
        start = time.perf_counter()
        pair = self.build(specs)
        return pair, time.perf_counter()-start

    def _join(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True,cancel_futures=True)
            self.pool = None

    def take(self, key):
        if self.future is None:
            return None
        started = time.perf_counter()
        future, self.future = self.future, None
        try:
            pair, duration = future.result()
        except Exception as exc:
            if any(x in str(exc).lower() for x in ('illegal memory access','misaligned address','device-side assert')):
                raise
            self.report.update(status='build_failed',error=type(exc).__name__)
            return None
        finally:
            self._join()
            self.report['wait_s'] = round(time.perf_counter()-started,6)
        self.report['build_s'] = round(duration,6)
        if key != self.key:
            self.release(pair)
            self.report['status']='discarded_shape'
            return None
        self.report['status']='adopted'
        return pair

    def close(self):
        if self.future is not None:
            if self.future.cancel():
                self.future=None
                self.report['status']='cancelled'
            else:
                pair=self.take(self.key)
                if pair is not None:
                    self.release(pair)
                    self.report['status']='discarded_unused'
        self._join()


def pack_into(x):
    """Use the same tensor-wide scale, carrying multiplication out in FP32."""
    import torch
    if x.dtype != torch.bfloat16:
        raise TypeError('Expected BF16')
    lo, hi = torch.aminmax(x)
    step = torch.maximum(-lo,hi).float().clamp_min(1e-6) / 444.
    y = torch.empty_like(x,dtype=torch.float8_e4m3fn)
    # A non-scalar FP32 multiplier is essential for type promotion. For
    # finite BF16 input, max magnitude after scaling is <=444 plus rounding,
    # within the FP8 clamp interval of [-448,448] used by the reference.
    denom = step.reciprocal().reshape(1,1,1,1)
    for start in range(0,x.size(2),8192):
        section = slice(start,start+8192)
        chunk=x[:,:,section].float()
        chunk.mul_(denom)
        y[:,:,section].copy_(chunk)
        del chunk
    return y, step.reshape(1,1,1,1)


def write_gate(q,y,gate,valid):
    """For the BF16 branch. Keep the original FP32 sigmoid and product."""
    import torch
    if y.dtype != torch.bfloat16 or gate.dtype != torch.float32 or q.dtype!=y.dtype:
        raise TypeError('Expected BF16 values and FP32 gate')
    z=torch.empty(q.shape,dtype=q.dtype,device=q.device)
    for start in range(0,valid,4096):
        stop=min(start+4096,valid)
        block=y[:,:,start:stop].float()
        block.mul_(gate[:,:,start:stop,None])
        z[:,start:stop].copy_(block.transpose(1,2))
        del block
    if valid < q.size(1):
        z[:,valid:].zero_()
    return z


def write_mixed(q,y,lse,sink,valid):
    """For the FP8 branch. Keep exactly the original 4096-row sigmoid tiles."""
    import torch
    if y.dtype != torch.bfloat16 or q.dtype!=y.dtype:
        raise TypeError('Expected BF16 output')
    result=torch.empty_like(q,memory_format=torch.contiguous_format)
    bias=sink.float().reshape(1,-1,1)
    for start in range(0,valid,4096):
        stop=min(start+4096,valid)
        gate=torch.sigmoid(lse[:,:,start:stop].float()-bias)
        block=y[:,:,start:stop].float()
        block.mul_(gate[...,None])
        result[:,start:stop].copy_(block.transpose(1,2))
        del block
    if valid < q.size(1):
        result[:,valid:].zero_()
    return result


def check_device():
    """Require exact output for strided fixture tensors on the active device."""
    import torch
    from qfrost import Plan
    from qmix_attn import output, packed

    def compare(a,b):
        if (a.shape!=b.shape or a.stride()!=b.stride() or a.dtype!=b.dtype
                or not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))):
            raise RuntimeError('Direct write byte check failed. Use standard mode.')

    gpu=torch.device('cuda',torch.cuda.current_device())
    rng=torch.Generator(device=gpu)
    rng.manual_seed(316)
    with torch.inference_mode():
        for n,h in ((8193,8),(257,64)):
            full=torch.randn(1,n+7,h,128,device=gpu,dtype=torch.bfloat16,generator=rng)
            x=packed(full[:,:n].transpose(1,2))
            ref,scale=Plan.pack(x)
            other,divisor=pack_into(x)
            compare(ref,other)
            compare(scale,divisor)
            lse=torch.randn(1,h,n+7,device=gpu,generator=rng)[:,:,:n]
            sink=torch.linspace(-15,15,h,device=gpu)
            compare(output(full,x,lse,sink,n),write_mixed(full,x,lse,sink,n))
            gate=(lse-sink.reshape(1,-1,1)).sigmoid()
            z=torch.zeros_like(full)
            for i in range(0,n,4096):
                product=x[:,:,i:i+4096].float()*gate[:,:,i:i+4096,None]
                z[:,i:i+product.size(2)].copy_(product.transpose(1,2))
            compare(z,write_gate(full,x,gate,n))
    return dict(passed=True,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
