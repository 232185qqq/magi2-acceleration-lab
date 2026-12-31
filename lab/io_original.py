"""Reversible LoRA on 4 dense projections per expert block + bounded striped disk IO."""
import hashlib,os,time,json,torch,contextlib,concurrent.futures as cf
from safetensors.torch import load_file
import torch.nn.functional as F
from head_pipeline import packed
from speed_v2 import swap
import ops_v2
from collections import Counter
SHA='585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091'
@contextlib.contextmanager
def adapters(w,enabled):
 handles=[];hits=Counter()
 try:
  if enabled:
   p=w.R/'dmd2-v3-g0042.safetensors'
   assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==SHA
   d=load_file(p,device='cuda')
   assert len(d)==288
   def hook(key,a,b,att):
    def add(mod,args,y):
     x=args[0]
     assert x.shape[-1]==a.shape[1] and y.shape[-1]==b.shape[0]
     if key.endswith('linear_qkv') and att._qkv_q_grouped:
      raise RuntimeError('unexpected Q layout')
     xy=x.view(-1,x.shape[-1]) if x.is_contiguous() else x.reshape(-1,x.shape[-1])
     yy=y.view(-1,y.shape[-1]) if y.is_contiguous() else y.contiguous().view(-1,y.shape[-1])
     assert len(xy)==len(yy)
     for start in range(0,len(xy),4096):
      h=F.linear(xy[start:start+4096].to(a.dtype),a)
      yy[start:start+4096].add_(F.linear(h,b).to(yy.dtype))
     hits[key]+=1
     return yy.view_as(y)
    return add
   for i in range(2,38):
    block=w.m.blocks[i]
    for k in ('attention.linear_proj','attention.linear_qkv','mlp.shared_gate_up_proj','mlp.shared_down_proj'):
     prefix=f'block.layers.{i}.{k}'
     a,b=d[prefix+'.lora_A'],d[prefix+'.lora_B']
     mod=block.get_submodule(k)
     assert a.shape[0]==b.shape[1]==32 and tuple(mod.weight.shape[-2:])==(b.shape[0],a.shape[1])
     handles.append(mod.register_forward_hook(hook(prefix,a,b,block.attention)))
   assert len(handles)==144
   w.report('DMD2 ready',len(handles),SHA[:10])
  yield hits
 finally:
  for h in handles:h.remove()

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
  if len(w.gpu)!=5:swap(w,5)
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
 def forward(self,j,inputs):
  w=self.w;todo=list(w.stream);hooks=[];io={};waits={}
  pending={}
  def issue():
   if todo:
    i=todo.pop(0)
    pending[i]=w.pool.submit(self.read,i,self.buf)
  def before(i):
   if w.avail()<3 or (w.R/'pause').exists():raise RuntimeError('memory/pause')
   t=time.monotonic()
   io[i]=round(pending.pop(i).result(),3)
   waits[i]=round(time.monotonic()-t,3)
   assert i not in w.sources
   w.sources[i]=self.buf
  def after(i):
   w.sources.pop(i)
   issue()
  try:
   issue()
   for i in w.stream:
    hooks.append(w.m.blocks[i].register_forward_pre_hook(lambda m,a,i=i:before(i)))
    hooks.append(w.m.blocks[i].register_forward_hook(lambda m,a,y,i=i:after(i)))
   with ops_v2.context(j):out=w.m(**inputs)
   assert not pending and not todo
   self.log.append(dict(step=j+1,gpu=len(w.gpu),host=len(w.sources),reads=io,wait=waits,available=w.avail()))
   return out
  finally:
   for h in hooks:h.remove()
   for i in w.stream:w.sources.pop(i,None)
   for future in pending.values():future.result()

