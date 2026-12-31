"""One local worker per G4, no inter-host communications. Only validation and packed tensor operations."""
from pathlib import Path
import os,json,time,hashlib,re
from types import SimpleNamespace as NS
import torch
from safetensors.torch import load_file,save_file
import flash_core
from sglang.multimodal_gen.runtime.models.dits import magi2_base as b
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_denoising as dn
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
expected={"0":"507d564a9484897c","1":"d20dbe291f39f94c","2":"5252614a84f470f9","3":"e326234ce0208cdd","4":"8bbe35ab06e214a8","5":"e5bb779677647a61","6":"dd48291526c766ee","7":"95d880debd6080ef","8":"cff8b988ee9ad9b4","9":"f866da80b73f5fc0","10":"de970f45c6069e7c","11":"7f7cf81105f08aef","12":"23b67973cc10bee6","13":"f669dc4706b19f0e","14":"cc57f6a85c96f3d4","15":"6b8d32fe633fa090","16":"da7b7efab7f55634","17":"207e3f45e6b333fe","18":"3c5be352534d81cd","19":"e7e5508b1d749919","20":"3607998847ceee1c","21":"1923022089591f0c","22":"ddb6b861dfe95b80","23":"15c2586d05b8c520","24":"ceabd686d89e5b3e","25":"850a7c180fb9528d","26":"4ff3e0a5681ede31","27":"02985455127c525e","28":"bb848cb63c33a990","29":"705c8e3374587c16","30":"5d7bfbb2bca0152a","31":"1750afa31db32a48","32":"4a5d8aeacfba2b7c","33":"1b3110ad2fd0bfcd","34":"462f698379dd97f2","35":"73119ad06f350b9d","36":"61c3503c873a55b5","37":"447ce160a391ab16","38":"076d4d4e27f036e9","39":"db66923ec6f08352"}
def context(step=0):
 return set_forward_context(current_timestep=step,attn_metadata=None,forward_batch=NS(sampling_params=NS(quality='high')),quality='high')
def digest(x):return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]
def load_disk(w,i):
 # Transfer into private RAM once. The OS page cache can evict cold pages immediately.
 from head_pipeline import packed
 t=time.monotonic()
 p=w.paths[i]
 assert w.avail()>10
 with torch.no_grad():
  values=packed(p,i)
  tensors=tuple(torch.empty_like(x) for x in values)
  # Copy in storage order, in bounded chunks. Avoid faulting the same file twice.
  with p.open('rb',buffering=0) as f:
   raw=f.read(8)
   h=int.from_bytes(raw,'little')
   assert 1<=h<1048576
   table=json.loads(f.read(h))
   keys=('w13_q','w13_s','w13_z','w2_q','w2_s','w2_z')
   targets={f'block.layers.{i}.mlp.moe_mlp.experts.'+k:v for k,v in zip(keys,tensors)}
   work=sorted((table[key]['data_offsets'],v) for key,v in targets.items())
   for (lo,hi),value in work:
    assert value.is_contiguous() and value.nbytes==hi-lo
    dest=memoryview(value.view(torch.uint8).numpy()).cast('B')
    f.seek(h+8+lo)
    off=0
    while off<len(dest):
     got=f.readinto(dest[off:off+(16<<20)])
     if not got:raise IOError('short tensor read')
     off+=got
   assert w.avail()>5
  w.advise(p)
 return tensors,round(time.monotonic()-t,3)
class Preload:
 def __init__(self,w):
  self.w=w
  self.times={}
  self.stream=w.stream[:]
  self.live=None
  self.future=None
  self.next()
 def next(self):
  if self.stream:
   self.live=self.stream.pop(0)
   self.future=self.w.pool.submit(load_disk,self.w,self.live)
  else:self.live=None
 def before(self,i):
  w=self.w
  if (w.R/'pause').exists() or w.avail()<5:raise RuntimeError('paused or low host memory')
  if i in w.stream:
   assert i==self.live and i not in w.sources
   w.sources[i],self.times[i]=self.future.result()
   self.future=None
 def after(self,i):
  if i in self.w.stream:
   self.w.sources.pop(i,None)
   self.next()
 def close(self):
  if self.future:
   if not self.future.cancel():self.future.result()
   self.future=None
  if self.live is not None:self.w.sources.pop(self.live,None)
def validate(w):
 m=w.m;device=w.device
 torch.manual_seed(123)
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
 calls=flash_core.calls
 t0=time.monotonic()
 io=Preload(w)
 with context():
  for i in range(40):
   t=time.monotonic()
   io.before(i)
   delay=time.monotonic()-t
   y=block(x.clone())
   sig=digest(y)
   assert sig==expected[str(i)],(i,sig)
   chain=block(chain)
   torch.cuda.synchronize()
   info=dict(layer=i,match=True,digest=sig,rms=float(chain.float().square().mean().sqrt()),seconds=round(time.monotonic()-t,4),wait_s=round(delay,3),peakGiB=round(torch.cuda.max_memory_allocated()/w.G,3))
   stats.append(info)
   w.report('PASS',i,info['seconds'],info['peakGiB'],w.avail())
   w.status('validate')
   io.after(i)
   del y
 assert flash_core.calls-calls==80
 return dict(seconds=round(time.monotonic()-t0,3),layers=stats,flash=flash_core.calls-calls,read=io.times,final=digest(chain))
def predict(w,data):
 # Explicit request only. A single model forward, never a sampler or a decoder.
 if data.get('confirm')!='packed_input':raise ValueError('missing input confirmation')
 key=data['id']
 if not re.fullmatch('[0-9a-f]{32}',key):raise ValueError('id')
 p=w.R/(key+'.input.safetensors')
 out=w.R/(key+'.result.safetensors')
 if p.is_symlink() or not p.is_file() or p.stat().st_size>256<<20 or out.exists():raise ValueError('input or output')
 d=load_file(p,device='cpu')
 assert set(d)=={'x','text','coords','modality','time_features'}
 n=len(d['x'])
 assert 0<n<=4096 and d['x'].shape==(n,64) and d['text'].shape[1:]==(5120,)
 d={k:v.to(w.device) for k,v in d.items()}
 stage=Preload(w)
 hooks=[]
 try:
  for i in w.stream:
   hooks.append(w.m.blocks[i].register_forward_pre_hook(lambda mod,args,i=i:stage.before(i)))
   hooks.append(w.m.blocks[i].register_forward_hook(lambda mod,args,y,i=i:stage.after(i)))
  with context(int(data.get('step',0))):
   y=w.m(**d,valid=n)
  assert torch.isfinite(y).all()
  save_file({'prediction':y.cpu().contiguous()},str(out))
  return dict(output=out.name,shape=list(y.shape))
 finally:
  for hook in hooks:hook.remove()
  stage.close()
def perform(w,data):
 op=data['op']
 if op=='validate':return validate(w)
 if op=='predict':
  if data.get('confirm')=='qphase':
   import importlib,qphase
   return importlib.reload(qphase).run(w,data)
  if data.get('confirm')=='qfast':
   import importlib,qfast
   return importlib.reload(qfast).run(w,data)
  if data.get('confirm')=='qwide':
   import importlib,qwide
   return importlib.reload(qwide).run(w,data)
  if data.get('confirm')=='qtail':
   import importlib,qtail
   return importlib.reload(qtail).run(w,data)
  if data.get('confirm') in ('quality720','qdecode'):
   import importlib,quality720
   module=importlib.reload(quality720)
   return module.run(w,data) if data['confirm']=='quality720' else module.redecode(w,data)
  if data.get('confirm')=='night720':
   import importlib,night720
   return importlib.reload(night720).run(w,data)
  if data.get('confirm')=='ten720':
   import importlib,ring_io,dmd_ab,ten720
   importlib.reload(ring_io);importlib.reload(dmd_ab)
   return importlib.reload(ten720).run(w,data)
  if data.get('confirm')=='run_reference_16':
   from refjob_v2 import run
   from speed_v2 import swap
   if len(w.gpu)>2:swap(w,2)
   return run(w,data)
  return predict(w,data)
 if op=='features':
  from encoder_refs_v2 import encode
  from speed_v2 import swap
  if len(w.gpu)>3:swap(w,2)
  return encode(w,data)
 if op=='benchmark':
  if data.get('confirm')=='io720_v1':
   import importlib,ring_io,io_original,io720
   importlib.reload(ring_io);importlib.reload(io_original)
   return importlib.reload(io720).run(w,data)
  if data.get('confirm')=='iobench_v1':
   import importlib,ring_io,paired_io,io_bench
   importlib.reload(ring_io);importlib.reload(paired_io)
   return importlib.reload(io_bench).run(w,data)
  if data.get('mode')=='synthetic':
   from packed_probe_v2 import run
   return run(w,data)
  from speed_v2 import test
  return test(w,data)
 raise ValueError('unsupported')



