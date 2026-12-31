"""One synthetic packed forward only. No prompt, image, sampler, decoding, or latent output."""
import torch,math,time,gc
from ops_v2 import context,Preload,digest
from speed_v2 import swap
def measure(w,data):
 grid=(32,34,60) if w.A==4 else (32,45,80)
 device=w.device
 al=431;tl=256;v=math.prod(grid)
 ts=w.dn._clip_seconds(grid,al,12.5)
 torch.manual_seed(109)
 images=[torch.randn(48,1,*grid[1:],device=device) for _ in range(2)]
 refs=list(w.dn._reference_rows({'ref_images':images},tl,ts))
 coords=w.dn._coordinates(grid,al,tl,0,device,refs,fps=12.5,seconds=ts,group_by_modality=True)
 pos=v+sum(len(q) for tag,q,c in refs)
 n=pos+tl+al
 ids=torch.full((n,),2,device=device,dtype=torch.long)
 ids[:pos]=0;ids[pos:pos+al]=1
 tag=ids.clone();tag[v:pos]=2
 x=torch.randn(n,64,device=device)
 text=torch.randn(tl,5120,device=device)
 features=torch.randn(3,w.m.config.time_channel_dim,device=device).index_select(0,tag)
 assert n==len(coords)
 for i in (0,1,38,39):w.m.blocks[i].mlp.chunk_rows=8192
 torch.cuda.reset_peak_memory_stats()
 clock=time.monotonic()
 stage=Preload(w)
 hooks=[]
 times=[]
 def pre(i):
  def hook(mod,args):
   t=time.monotonic()
   stage.before(i)
   times.append(dict(layer=i,t=t,wait=round(time.monotonic()-t,3)))
  return hook
 def post(i):
  def hook(mod,args,y):
   stage.after(i)
   ts=times[-1]
   ts['s']=round(time.monotonic()-ts.pop('t'),4)
   if i in w.stream or i%5==0 or i==39:
    w.status('synthetic')
    w.report('synthetic',n,i,ts['s'],ts['wait'],round(torch.cuda.max_memory_allocated()/w.G,2),w.avail())
  return hook
 try:
  for i in range(40):
   hooks.append(w.m.blocks[i].register_forward_pre_hook(pre(i)))
   hooks.append(w.m.blocks[i].register_forward_hook(post(i)))
  with context():
   y=w.m(x,text,coords,ids,features,n)
  torch.cuda.synchronize()
  seconds=time.monotonic()-clock
  assert y.shape==x.shape and torch.isfinite(y).all() and y[:v].std()>0 and len(times)==40
  return dict(tokens=n,times=times,reads=stage.times,slots=len(w.gpu),seconds=round(seconds,3),peak=round(torch.cuda.max_memory_allocated()/w.G,3),reserved=round(torch.cuda.max_memory_reserved()/w.G,3),signature=digest(y),shape=list(y.shape))
 finally:
  for h in hooks:h.remove()
  stage.close()
def run(w,data):
 initial=time.monotonic()
 for _ in range(3):
  try:
   result=measure(w,data)
   result['including_retries']=round(time.monotonic()-initial,3)
   return result
  except torch.cuda.OutOfMemoryError:
   w.pipe.src=None
   w.report('retry with fewer GPU experts',len(w.gpu))
  gc.collect();torch.cuda.empty_cache()
  swap(w,len(w.gpu)-1)
 raise RuntimeError('long probe exceeded memory budget')
