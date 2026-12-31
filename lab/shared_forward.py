"""Layer-by-layer independent requests. Every stream keeps its own layout, hidden state, attention, audio, conditioning and RNG."""
import hashlib,os,time,json,torch,contextlib,concurrent.futures as cf
from head_pipeline import packed
from speed_v2 import swap
import ops_v2
from sglang.multimodal_gen.runtime.models.dits import magi2_base as b
from types import SimpleNamespace as NS
from pathlib import Path
def read_bytes():
 return int(next(s.split()[1] for s in Path('/proc/self/io').read_text().splitlines() if s.startswith('read_bytes:')))
def pack(m,q):
 assert m.size==1 and q['valid']==len(q['x'])
 valid=q['valid'];x=q['x'];text=q['text'];ids=q['modality'];coords=q['coords']
 layout=m._packed_layout(text,coords,ids,valid)
 h,si,rope,perm,inv,streams=m._prepare_direct_input(x,text,coords,ids,q['time_features'],layout)
 kw=dict(reuse=m._reuse_streams(),video_prefix_len=layout.video_prefix_len,
    sol_modality_valid=ids[:valid],sol_force_mask_cache={},global_unsorted=layout.global_unsorted,
    force_dense_video_ranges=m._resolve_sol_anchor_ranges(None,valid=valid,plan_ranges=None),has_nonvideo=layout.has_nonvideo,
    attn_nonvideo_span=layout.attn_nonvideo_span,moe_nonvideo_spans=layout.moe_nonvideo_spans)
 return NS(h=h,args=(si,rope,valid,perm,inv),kw=kw,streams=streams,inv=inv)
def project(m,s,n,capture):
 h=s.h;s.h=None
 if not isinstance(s.inv,slice):h=h.index_select(0,s.inv)
 flat=h.flatten(1)
 out=flat.new_zeros(len(flat),64,dtype=torch.float32)
 for name,index in s.streams:
  proj=getattr(m.post_adapter,"final_linear_"+name)
  b._project_post_adapter(proj,flat,out,index,64)
 # First n positions are generated video, never include references.
 z=None
 if capture:
  z=b._rms(flat[:n]).reshape(n,4,6144).mean(dim=1).bfloat16()
 return out,z
class Lake:
 def __init__(self,w):
  self.w=w
  self.cached=None
  self.buf=None
  self.log=[]
  self.pool=cf.ThreadPoolExecutor(4)
 def read(self,i,buf):
  w=self.w
  t=time.monotonic()
  p=w.paths[i]
  with p.open('rb',buffering=0) as f:
   h=int.from_bytes(f.read(8),'little')
   assert 0<h<1<<20
   info=json.loads(f.read(h))
   jobs=[]
   keys=('w13_q','w13_s','w13_z','w2_q','w2_s','w2_z')
   for k,z in zip(keys,buf):
    item=info[f'block.layers.{i}.mlp.moe_mlp.experts.'+k]
    lo,hi=item['data_offsets']
    assert list(z.shape)==item['shape'] and z.nbytes==hi-lo and z.is_contiguous()
    sl=memoryview(z.view(torch.uint8).numpy()).cast('B')
    size=64<<20
    for off in range(0,len(sl),size):
     jobs.append((lo+8+h+off,sl[off:off+size]))
   def piece(item):
    off,view=item
    while view:
     got=os.preadv(f.fileno(),[view],off)
     if got<=0:raise IOError('short read')
     off+=got;view=view[got:]
   pending=[self.pool.submit(piece,j) for j in sorted(jobs,key=lambda j:j[0])]
   cf.wait(pending)
   for j in pending:j.result()
  w.advise(p)
  return time.monotonic()-t
 def alloc(self,i):
  if self.w.avail()<10.7:raise MemoryError('insufficient RAM')
  return tuple(torch.empty_like(x) for x in packed(self.w.paths[i],i))
 def prepare(self):
  w=self.w
  if len(w.gpu)!=6:swap(w,6)
  if w.avail()>17.8 and len(w.stream)>=2:
   i=w.stream[-1]
   x=self.alloc(i)
   s=self.read(i,x)
   w.sources[i]=x;w.stream.remove(i);self.cached=i
   w.report('lake warm CPU',i,round(s,3),w.avail())
  self.buf=self.alloc(w.stream[0])
  w.report('lake placement',len(w.gpu),len(w.sources),w.stream)
 def close(self):
  w=self.w
  self.pool.shutdown(wait=True)
  self.buf=None
  if self.cached is not None:
   w.sources.pop(self.cached,None)
   w.stream.append(self.cached);w.stream.sort()
  w.pipe.src=None
  w.state.update(gpu=w.gpu,ram=sorted(w.sources),stream=w.stream)

 def forward(self,j,inputs,n,capture=False,serial=False):
  w=self.w;m=w.m
  assert w.pipe.src is None and not getattr(m,'_sglang_asym_cache_controller',None)
  torch.cuda.synchronize()
  start=time.monotonic();counter=read_bytes()
  queue=list(w.stream)
  io={};wait={};pending={};hooks=[]
  def issue():
   if queue:
    i=queue.pop(0)
    pending[i]=w.pool.submit(self.read,i,self.buf)
  def before(i):
   if w.avail()<3 or (w.R/'pause').exists():raise RuntimeError('memory or pause')
   t=time.monotonic()
   io[i]=round(pending.pop(i).result(),3)
   wait[i]=round(time.monotonic()-t,3)
   assert i not in w.sources
   w.sources[i]=self.buf
  def after(i):
   w.sources.pop(i)
   issue()
  try:
   issue()
   with ops_v2.context(j):
    if serial:
     for i in w.stream:
      hooks.append(m.blocks[i].register_forward_pre_hook(lambda mod,a,i=i:before(i)))
      hooks.append(m.blocks[i].register_forward_hook(lambda mod,a,y,i=i:after(i)))
     results=[(m(**inputs[0]),None)]
    else:
     streams=[pack(m,q) for q in inputs]
     for i,block in enumerate(m.blocks):
      if i in w.stream:before(i)
      for s in streams:
       s.h=block(s.h,*s.args,**s.kw)
      if i in w.stream:after(i)
     results=[project(m,s,n,capture) for s in streams]
   assert not pending and not queue
   torch.cuda.synchronize()
   self.log.append(dict(j=j,seconds=round(time.monotonic()-start,3),serial=serial,batch=len(results),
     host=len(w.sources),gpu=len(w.gpu),read_seconds=io,wait=wait,physical_GiB=round((read_bytes()-counter)/2**30,4),
     logical_GiB=6.5625*len(io),free=w.avail()))
   return results
  finally:
   for h in hooks:h.remove()
   for i in w.stream:w.sources.pop(i,None)
   for future in pending.values():future.result()

