"""Calibrate MAGI-2 on full-length random hidden states only. No sampler or media."""
import torch, time, math, gc
import ops_v2
from head_pipeline import packed
from sglang.kernels.ops.diffusion.quantization.magi2_gptq import Magi2GptqExperts
def swap(w,n):
 assert 0<=n<=8
 torch.cuda.synchronize()
 while len(w.gpu)>n:
  i=w.gpu[-1]
  assert w.paths[i].is_file()
  w.expert(i)._gptq_int4=w.Paged(i)
  w.gpu.pop()
  w.stream.append(i)
  w.stream.sort()
  w.report('paging',i,w.gib())
 gc.collect();torch.cuda.empty_cache()
 while len(w.gpu)<n:
  i=min(w.stream)
  assert torch.cuda.mem_get_info()[0]>8.1*w.G and i not in w.sources
  vals=tuple(t.cuda(non_blocking=True) for t in packed(w.paths[i],i))
  torch.cuda.synchronize()
  w.expert(i)._gptq_int4=Magi2GptqExperts(vals)
  w.gpu.append(i);w.stream.remove(i)
  w.advise(w.paths[i])
  w.report('restored',i,w.gib())
 w.state.update(gpu=w.gpu,ram=sorted(w.sources),stream=w.stream)
 w.status('tuning')
def trial(w,grid,extra):
 # Extra token budget simulates reference positions only; inputs are random.
 device=w.device
 audio=431
 text=256
 grid=(grid[0]+extra,*grid[1:])
 v=math.prod(grid)
 T=v+audio+text
 modes=torch.full((T,),2,device=device,dtype=torch.long)
 modes[:v]=0;modes[v:v+audio]=1
 coords=w.dn._coordinates(grid,audio,text,0,device,fps=12.5)
 layout=w.m._packed_layout(torch.zeros(text,5120,device=device),coords,modes,T)
 rope=w.b._rope(coords,w.m.bands)
 torch.cuda.reset_peak_memory_stats()
 x=torch.randn(T,4,6144,dtype=torch.bfloat16,device=device)
 result={}
 for i in (0,w.gpu[0] if w.gpu else w.ram[-1],w.ram[0]):
  if i in result:continue
  w.status('tuning')
  t=[]
  for r in range(2):
   x.normal_()
   torch.cuda.synchronize()
   start=time.perf_counter()
   with ops_v2.context():
    x=w.m.blocks[i](x,modes,rope,T,slice(None),slice(None),reuse=True,video_prefix_len=layout.video_prefix_len,sol_modality_valid=modes,sol_force_mask_cache={},global_unsorted=layout.global_unsorted,has_nonvideo=layout.has_nonvideo,attn_nonvideo_span=layout.attn_nonvideo_span,moe_nonvideo_spans=layout.moe_nonvideo_spans)
   torch.cuda.synchronize()
   t.append(round(time.perf_counter()-start,4))
   assert torch.isfinite(x[:256]).all()
  result[i]=t
  w.report('LONG',T,i,t,round(torch.cuda.max_memory_allocated()/w.G,2),round(torch.cuda.max_memory_reserved()/w.G,2))
 return dict(tokens=T,peak=round(torch.cuda.max_memory_allocated()/w.G,3),reserved=round(torch.cuda.max_memory_reserved()/w.G,3),times=result,base=w.gib()-x.nbytes/w.G)
def test(w,data):
 assert data['mode'] in ('calibrate','resize')
 if data['mode']=='resize':
  swap(w,int(data['n']))
  return dict(gpu=w.gpu,stream=w.stream)
 grid=(32,34,60) if w.A==4 else (32,45,80)
 n=5 if w.A==4 else 3
 for i in (0,1,38,39):w.m.blocks[i].mlp.chunk_rows=8192
 while n>=0:
  swap(w,n)
  try:
   result=trial(w,grid,2)
   break
  except torch.cuda.OutOfMemoryError:
   w.report('lower GPU cache',n)
   w.pipe.src=None
   n-=1
  gc.collect();torch.cuda.empty_cache()
 else:raise RuntimeError('long calibration exceeds device')
 gc.collect();torch.cuda.empty_cache()
 target=max(0,min(8,n+math.floor((90.5-result['peak'])/6.5625)))
 result['calibration_slots']=n
 result['target_slots']=target
 swap(w,target)
 # Check the new physical reader against the same reference as the 40-layer pass.
 idx=w.stream[-1]
 w.report('readtest',idx)
 w.sources[idx],result['disk_s']=ops_v2.load_disk(w,idx)
 try:
  from types import SimpleNamespace as NS
  torch.manual_seed(123)
  device=w.device;m=w.m;dn=w.dn;b=w.b
  T=163
  modes=torch.full((T,),2,device=device,dtype=torch.long)
  modes[:120]=0;modes[120:138]=1
  coords=dn._coordinates((2,6,10),18,25,0,device,fps=12.5)
  layout=m._packed_layout(torch.zeros(25,5120,device=device),coords,modes,T)
  ids=modes
  rope=b._rope(coords,m.bands)
  perm=inv=slice(None)
  x=torch.randn(T,4,6144,dtype=torch.bfloat16,device=device)
  chain=x.clone()
  stats=[]
  def block(hidden):
   hidden=m.blocks[i](hidden,ids,rope,T,perm,inv,reuse=False,video_prefix_len=layout.video_prefix_len,sol_modality_valid=modes,sol_force_mask_cache={},global_unsorted=layout.global_unsorted,has_nonvideo=layout.has_nonvideo,attn_nonvideo_span=layout.attn_nonvideo_span,moe_nonvideo_spans=layout.moe_nonvideo_spans)
   assert torch.isfinite(hidden).all()
   return hidden
 
  i=idx
  with ops_v2.context():sig=ops_v2.digest(block(x))
  assert sig==ops_v2.expected[str(i)],sig
  result['disk_match']=True
 finally:w.sources.pop(idx,None)
 return result
