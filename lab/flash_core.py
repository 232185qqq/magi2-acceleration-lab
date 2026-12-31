import torch,time,statistics,json
from types import SimpleNamespace as NS
calls=0
def attn(self,q,k,v,valid,sink,**kw):
 global calls
 if kw.get('kv_cache') is not None or not (q.is_cuda and q.dtype==torch.bfloat16 and 0<valid<=q.shape[1] and self.dim==q.size(-1)): raise ValueError('dense CUDA BF16 attention only')
 Q,K,V=[x[:,:valid].transpose(1,2) for x in (q,k,v)]
 if all(t.abs().amax().item()<=65504 for t in (Q,K,V)):
  Q,K,V=Q.half(),K.half(),V.half()
 else:print('FLASH BF16 range guard',flush=True)
 out,lse,*_=torch.ops.aten._scaled_dot_product_flash_attention.default(Q,K,V,0.,False)
 calls+=1
 gate=(lse[:,:,:valid].float()-sink.float().reshape(1,-1,1)).sigmoid()
 # Chunk the FP32 multiply, preserving compact KV heads.
 y=torch.empty_like(out,dtype=q.dtype)
 for start in range(0,valid,4096):
  z=out[:,:,start:start+4096]
  y[:,:,start:start+4096].copy_(z.float()*gate[:,:,start:start+4096,None])
 y=y.transpose(1,2).contiguous()
 return y if valid==q.shape[1] else torch.nn.functional.pad(y,(0,0,0,0,0,q.size(1)-valid))
def reference(self,q,k,v,valid,sink,**kw):
 assert valid==q.shape[1]
 qq=q.transpose(1,2).float()
 n=qq.size(1)//k.size(2)
 kk=k.transpose(1,2).float().repeat_interleave(n,1)
 vv=v.transpose(1,2).float().repeat_interleave(n,1)
 chunks=[]
 for qc in qq.split(384,dim=2):
  score=qc@kk.transpose(-1,-2)*self.dim**-.5
  gate=(score.logsumexp(-1).transpose(1,2)-sink).sigmoid()
  chunks.append(((score.softmax(-1)@vv).transpose(1,2)*gate.unsqueeze(-1)).to(q.dtype))
  del score
 return torch.cat(chunks,dim=1).contiguous()

def bench(T):
 torch.manual_seed(892)
 args=[NS(dim=128),*[torch.randn((1,T,h,128),device='cuda',dtype=torch.bfloat16) for h in (64,8,8)],T,torch.linspace(-2,12,64,device='cuda')]
 def measure(f):
  out=f(*args)
  torch.cuda.synchronize()
  base=torch.cuda.memory_allocated()
  torch.cuda.reset_peak_memory_stats()
  times=[]
  for _ in range(5):
   t=time.perf_counter()
   f(*args)
   torch.cuda.synchronize()
   times.append((time.perf_counter()-t)*1000)
  return out,round(statistics.median(times),4),round((torch.cuda.max_memory_allocated()-base)/2**20,2)
 y,b,bmem=measure(attn)
 x,a,amem=measure(reference)
 x=x.float()
 y=y.float()
 err=float((x-y).norm()/x.norm())
 assert err<.008 and torch.isfinite(y).all()
 return dict(T=T,rel=err,maxerr=float((x-y).abs().max()),old_ms=a,flash_ms=b,speedup=round(a/b,2),old_MiB=amem,flash_MiB=bmem)
if __name__=='__main__':
 with torch.no_grad():
  for t in [163,4123]:print(json.dumps(bench(t)))

