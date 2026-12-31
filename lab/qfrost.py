"""Explicit cuDNN SDPA plan for numerical and performance testing on SM120.
No model import, no weights, no RPC. Run only in an idle device context.
"""
import os, time, json, gc, math, statistics
from pathlib import Path
import torch

class Plan:
    def __init__(self, q, k, v, use_fp8, handle, *, defer_scalars=False):
        import cudnn
        self.h = handle
        self.fp8 = use_fp8
        self.n = q.size(-2)
        self.shape = q.shape
        self.dtype = q.dtype
        assert q.shape == (1, 64, self.n, 128)
        assert k.shape == v.shape == (1, 8, self.n, 128)
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.device == k.device == v.device
        f32, bf16, e4 = (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3)
        dt = e4 if self.fp8 else bf16
        self.g = g = cudnn.pygraph(handle=handle, io_data_type=dt, intermediate_data_type=f32, compute_data_type=f32)
        self.x = {}
        for name, val in zip(('q', 'k', 'v'), (q, k, v)):
            self.x[name] = g.tensor(name=name, dim=list(val.shape), stride=list(val.stride()), data_type=dt)
        scalar_shape, scalar_stride = [1]*4, [1]*4
        self.device = q.device
        self.ones = None
        if not defer_scalars:
            self.scalars()
        cfg = dict(generate_stats=True, attn_scale=128**-.5, use_causal_mask=False)
        if self.fp8:
            for name in ('descale_q', 'descale_k', 'descale_v', 'descale_s', 'scale_s', 'scale_o'):
                self.x[name] = g.tensor(name=name, dim=scalar_shape, stride=scalar_stride, data_type=f32)
            o, lse, _, self.amax = g.sdpa_fp8(**self.x, **cfg)
            if self.amax is not None:
                self.amax.set_output(True).set_dim(scalar_shape).set_stride(scalar_stride).set_data_type(f32)
        else:
            o, lse = g.sdpa(**self.x, **cfg)
            self.amax = None
        self.o, self.lse = o, lse
        o.set_output(True).set_dim(list(q.shape)).set_stride(list(q.stride())).set_data_type(bf16)
        lse.set_output(True).set_dim([1,64,self.n,1]).set_stride([64*self.n,self.n,1,1]).set_data_type(f32)
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        self.work = int(g.get_workspace_size())
        assert 0 <= self.work < 1024**3

    def scalars(self):
        self.ones = torch.ones([1]*4, device=self.device, dtype=torch.float32)
        self.pscale = self.ones * 448.
        self.pinv = self.ones / self.pscale

    @staticmethod
    def pack(x):
        # Single symmetric range per tensor. Use both signs without materializing abs(x).
        lo, hi = torch.aminmax(x)
        step = torch.maximum(-lo,hi).float().clamp_min(1e-6) / 444.
        y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        denom = step.reciprocal()
        for z in range(0,x.size(2),8192):
            chunk = x[:,:,z:z+8192]
            y[:,:,z:z+8192].copy_(chunk.float().mul_(denom).clamp_(-448.,448.))
        return y, step.reshape(1,1,1,1)

    def __call__(self, q, k, v):
        import cudnn
        if self.ones is None:
            self.scalars()
        if self.fp8:
            data = {'descale_s':self.pinv, 'scale_s':self.pscale, 'scale_o':self.ones}
            for name, val in zip(('q','k','v'),(q,k,v)):
                data[name], data['descale_'+name] = self.pack(val)
        else:
            data = dict(q=q,k=k,v=v)
        io = {self.x[key]:value for key, value in data.items()}
        io[self.o] = y = torch.empty_like(q)
        io[self.lse] = l = torch.empty((1,64,self.n,1),dtype=torch.float32,device=q.device)
        if self.amax is not None:
            io[self.amax] = torch.empty_like(self.ones)
        workspace = torch.empty(self.work,dtype=torch.uint8,device=q.device)
        cudnn.set_stream(handle=self.h, stream=torch.cuda.current_stream().cuda_stream)
        self.g.execute(io, workspace, handle=self.h)
        return y,l.squeeze(-1)


def check(n, handle, assess, full=True):
    q,k,v = [(torch.randn((1,n,h,128),dtype=torch.bfloat16,device='cuda')*1.3).transpose(1,2)
             for h in (64,8,8)]
    idx=torch.linspace(0,n-1,min(n,480),dtype=torch.long,device='cuda')
    sink=torch.linspace(-9,7,64,device='cuda').reshape(1,64,1)+math.log(n)
    def result(y,lse):
        assert lse.shape==(1,64,n)
        sel=lse.index_select(2,idx)
        tiny=y.index_select(2,idx).float()*torch.sigmoid(sel-sink).unsqueeze(-1)
        assert torch.isfinite(tiny).all() and torch.isfinite(lse).all()
        return tiny,sel
    def ref():
        y,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention.default(q,k,v,None,True,0.,False)
        if lse.ndim==4:lse=lse.squeeze(-1)
        return y,lse[:,:,:n]
    def timing(fn):
        warm=fn()
        torch.cuda.synchronize()
        del warm
        dt=[]
        base=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for j in range(2 if full else 3):
            start=time.perf_counter()
            y,lse=fn()
            torch.cuda.synchronize()
            dt.append(round((time.perf_counter()-start)*1000,2))
            if j+1<(2 if full else 3):del y,lse
        mem=(torch.cuda.max_memory_allocated()-base)/2**20
        return result(y,lse),dict(ms=dt,median=statistics.median(dt),mem_MiB=round(mem))
    (base,lref),ref_stats=timing(ref)
    out={'qn':n,'reference':ref_stats}
    for mode in assess:
        t=time.monotonic()
        try:
            plan=Plan(q,k,v,mode=='fp8',handle)
            (ys,l),row=timing(lambda:plan(q,k,v))
            row.update(workspace=plan.work,rel=float((ys-base).norm()/base.norm()),
                       lse_max=float((l-lref).abs().amax()),lse_avg=float((l-lref).abs().mean()),
                       cos=float(torch.nn.functional.cosine_similarity(base.flatten(),ys.flatten(),dim=0)),
                       speedup=round(ref_stats['median']/row['median'],3))
            del plan
            out[mode]=row
        except Exception as e:
            out[mode]=dict(error=type(e).__name__,message=' '.join(str(e).split())[:290])
        out[mode]['total_s']=round(time.monotonic()-t,2)
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(out),flush=True)
    return out

def main():
    os.environ['CUDNN_FRONTEND_ENABLE_FROST_ENGINES']='1'
    import cudnn, sys
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    torch.manual_seed(3731)
    assert torch.cuda.get_device_capability()==(12,0) and torch.cuda.mem_get_info()[0] > 30*(1<<30)
    n=int(sys.argv[1])
    assert n in (8193,65537,235785,235786)
    modes=sys.argv[2:]
    assert modes and set(modes).issubset({'fp8','bf16'})
    print('cuDNN',cudnn.backend_version(),n,modes,flush=True)
    clock=time.monotonic()
    h=cudnn.create_handle()
    try:
        obj=check(n,h,modes,n>100000)
        obj['total_s']=round(time.monotonic()-clock,2)
        dst=Path('single_v2')/('qfrost_%d_'%n+'-'.join(modes)+'.json')
        if not dst.exists():dst.write_text(json.dumps(obj,indent=2))
    finally:
        cudnn.destroy_handle(h)

if __name__=='__main__':
    main()
