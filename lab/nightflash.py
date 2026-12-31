import torch,time,statistics,json
from types import SimpleNamespace as NS
calls=0
def attn(self,q,k,v,valid,sink,**kw):
 global calls
 if kw.get('kv_cache') is not None or not (q.is_cuda and q.dtype==torch.bfloat16 and 0<valid<=q.shape[1] and self.dim==q.size(-1)): raise ValueError('dense CUDA BF16 attention only')
 Q,K,V=[x[:,:valid].transpose(1,2) for x in (q,k,v)]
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

