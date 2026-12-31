"""Accuracy and wall speed at MAGI-2 GQA shapes. Independent of the model and worker."""
import torch,time,json,math,statistics,gc
from pathlib import Path
torch.set_num_threads(2)
torch.set_grad_enabled(False)
torch.manual_seed(831)
t=time.monotonic()
m=torch.cuda.mem_get_info()
assert m[0]>28*(1<<30)
print('torch',torch.__version__,torch.version.cuda,'cuDNN',torch.backends.cudnn.version(), 'sm',torch.cuda.get_device_capability(), flush=True)
unit=2**20
def bench(qn,kn,n=3):
 # Grouped query attention in transposed real layout rather than contiguous heads.
 q,k,v=[(torch.randn(1,T,h,128,dtype=torch.bfloat16,device='cuda')*1.3).transpose(1,2) for T,h in [(qn,64),(kn,8),(kn,8)]]
 sink=(torch.linspace(-10,8,64,device='cuda')+math.log(kn)).reshape(1,-1,1)
 def calc(mode):
  if mode=='flash':out,lse,*_=torch.ops.aten._scaled_dot_product_flash_attention.default(q,k,v,0.,False)
  else:out,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention.default(q,k,v,None,True,0.,False)
  if lse.ndim==4 and lse.shape[-1]==1:lse=lse.squeeze(-1)
  assert lse.ndim==3 and lse.shape[:2]==(1,64) and lse.shape[2]>=qn
  return out,lse[:,:,:qn].float()
 def test(mode):
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  baseline=torch.cuda.memory_allocated()
  torch.cuda.reset_peak_memory_stats()
  out,lse=calc(mode)
  torch.cuda.synchronize()
  del out,lse
  times=[]
  for j in range(n):
   tic=time.perf_counter()
   out,lse=calc(mode)
   torch.cuda.synchronize()
   times.append(round(1000*(time.perf_counter()-tic),3))
   if j<n-1:del out,lse
  return out,lse,dict(ms=times,median=statistics.median(times),mem=round((torch.cuda.max_memory_allocated()-baseline)/unit))
 a,l0,row=test('flash')
 b,l1,alt=test('cudnn')
 assert torch.isfinite(l1).all() and torch.isfinite(b).all()
 idx=torch.arange(0,qn,max(1,qn//384),device='cuda')[:400]
 def gather(x,l):
  return x.index_select(2,idx).float()*torch.sigmoid(l.index_select(2,idx)-sink).unsqueeze(-1)
 y0=gather(a,l0);y1=gather(b,l1)
 rel=float((y1-y0).norm()/y0.norm());ld=float((l0-l1).abs().amax())
 r=dict(qn=qn,kn=kn,flash=row,cudnn=alt,speedup=round(row['median']/alt['median'],3),rel=rel,max_abs=float((y1-y0).abs().amax()),lse_max=ld,valid=rel<.008 and ld<.025)
 print(json.dumps(r),flush=True)
 return r
data=[]
for qn,kn,n in [(235786,235786,2)]:
 try:
  row=bench(qn,kn,n)
  data.append(row)
  if not row['valid']:break
 except Exception as e:
  print(type(e).__name__,str(e)[:210],flush=True)
  data.append(dict(error=type(e).__name__,message=str(e).splitlines()[0][:210]))
  break
 gc.collect()
 torch.cuda.empty_cache()
 if time.monotonic()-t>45:break
torch.cuda.synchronize()
print('elapsed',round(time.monotonic()-t,2),flush=True)
Path('single_v2/qattn_full_results.json').write_text(json.dumps(data,indent=2))
