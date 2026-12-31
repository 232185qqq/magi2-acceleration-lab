"""Two CPU buffers for early expert blocks. Prefetch the next step during the resident tail."""
from io_original import Lake
from ring_io import counter
import torch,ops_v2,time
from mixed_io import load
class Double(Lake):
 def __init__(self,w,steps):
  super().__init__(w)
  self.verified={}
  self.pending={}
  self.online=bool(getattr(w, 'allow_hybrid',False))
  self.steps=steps
  self.slots=[]
 def readslot(self,i,buf,local):
  if local or not self.online:
   return dict(total_s=super().read(i,buf),download=0,online=False)
  row=load(self.w.paths[i],i,buf,self.pool,online=True,verified=self.verified)
  if row['recovered']:self.online=False
  return row
 def schedule(self,j,k):
  if k>=len(self.ids):j,k=j+1,k-len(self.ids)
  if j>=self.steps:return
  i=self.ids[k]
  assert (j,k) not in self.pending
  self.pending[j,k]=self.w.pool.submit(self.readslot,i,self.slots[(j*len(self.ids)+k)%2],(k<2 and (j>0 or self.w.A==5)) or (k in (len(self.ids)-5,len(self.ids)-4) and self.extra_local>=(1 if k==len(self.ids)-5 else 2)))
 def prepare(self,gpu):
  w=self.w
  assert w.A in (4,5) and len(w.gpu)==gpu and gpu in (1,2,3) and w.avail()>17.1
  self.ids=tuple(w.stream)
  assert len(self.ids)==13-gpu and sorted(self.ids)==list(self.ids)
  buf=self.alloc(self.ids[0])
  self.slots=[buf,tuple(torch.empty_like(t) for t in buf)]
  for k in range(2):self.schedule(0,k)
  if w.A==4:
   for k in range(2):self.pending[0,k].result()
  w.report('double ready',self.ids,w.avail())
 def forward(self,j,inputs):
  w=self.w;hooks=[];stats=[];waits={};touched=set()
  prev=counter()
  def before(k,i):
   if w.avail()<3 or (w.R/'pause').exists():raise RuntimeError('memory/pause')
   assert k==len(stats) and i not in w.sources
   start=time.monotonic()
   stats.append(self.pending.pop((j,k)).result())
   waits[i]=round(time.monotonic()-start,3)
   w.sources[i]=self.slots[(j*len(self.ids)+k)%2];touched.add(i)
  def after(k,i):
   assert i in touched and w.pipe.src is None
   w.sources.pop(i);touched.remove(i)
   self.schedule(j,k+2)
  try:
   for k,i in enumerate(self.ids):
    hooks.append(w.m.blocks[i].register_forward_pre_hook(lambda m,a,k=k,i=i:before(k,i)))
    hooks.append(w.m.blocks[i].register_forward_hook(lambda m,a,y,k=k,i=i:after(k,i)))
   with ops_v2.context(j):out=w.m(**inputs)
   torch.cuda.synchronize()
   assert len(stats)==len(self.ids) and not touched
   self.log.append(dict(step=j+1,gpu=len(w.gpu),host=len(w.sources),wait=waits,available=w.avail(),
    physical_GiB=(counter()-prev)/2**30,net_GiB=sum(x['download'] for x in stats)/2**30,hybrid=stats))
   return out
  finally:
   for h in hooks:h.remove()
   for i in touched:w.sources.pop(i,None)
   w.pipe.src=None
 def close(self):
  for f in self.pending.values():f.cancel()
  for f in self.pending.values():
   if not f.cancelled():f.exception()
  self.pending.clear()
  self.slots.clear()
  super().close()

