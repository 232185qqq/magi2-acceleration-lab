from types import SimpleNamespace as NS
import sys,time,math,json,os,hashlib
from pathlib import Path
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from sglang.multimodal_gen.runtime.models.dits import magi2_base as b
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import _base_checkpoint_key
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_denoising as dn
from sglang.kernels.ops.diffusion.quantization.magi2_gptq import Magi2GptqExperts
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

import flash_core,fcntl,traceback,re,gc,importlib,concurrent.futures as cf
from head_pipeline import HeadPipeline,packed
if __name__=='__main__':raise SystemExit('Use replay.py. No standalone daemon.')
if os.environ.get('MAGI_LAB_RUN')!='enabled':raise RuntimeError('Use replay.py --execute')
A=int(os.environ['MAGI_LAB_LAYOUT']);assert A in (4,5)
os.umask(0o077)
R=Path('single_v2')
assert R.resolve()==Path.cwd()/'single_v2'
lock=(R/'worker.lock').open('a+')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
G=2**30
device=torch.device('cuda')
t0=time.monotonic()
P=Path('model/base')
idx=json.loads((P/'model.safetensors.index.json').read_text())['weight_map']
def avail():return round(int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/2**20,2)
def atomic(p,d):
 tmp=p.with_suffix('.new')
 tmp.write_text(json.dumps(d));tmp.replace(p)
def report(*args):print(round(time.monotonic()-t0,2),*args,flush=True)
def gib():return round(torch.cuda.memory_allocated()/G,3)
state={'account':A,'pid':os.getpid(),'jobs':0}
def status(phase):
 state.update(state=phase,updated=time.time(),uptime=round(time.monotonic()-t0,2),allocated_GiB=gib(),available_GiB=avail())
 atomic(R/'worker.json',state)
def path(name):
 for base in (P,Path('solo'+str(A)),Path('/dev/shm/magi_solo'+str(A))):
  file=base/name
  if file.exists():
   if base!=P:assert file.with_suffix('.verified').is_file()
   return file
 raise FileNotFoundError(name)
def expert(i):return m.blocks[i].mlp.moe_mlp.experts
def dispatch(self,*args,**kwargs):return flash_core.attn(self,*args,**kwargs)
b._Attention._attend_group=dispatch
torch.set_grad_enabled(False);torch.set_num_threads(8)
assert torch.cuda.mem_get_info()[0]>93*G
status('allocating')
with torch.device('meta'):m=b.Magi2BaseDiT(b.Magi2BaseConfig())
m.eval().requires_grad_(False)
for i in range(2,38):expert(i)._maybe_release_bf16_weights(True)
m.to_empty(device=device)
m.post_load_weights()
report('dense allocated',gib())
def advise(p):
 with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
def load_dense():
 todo={}
 for target,dest in m.state_dict().items():
  if '.experts.' in target:continue
  key=_base_checkpoint_key(target)
  todo.setdefault(idx[key],{})[key]=dest
 for name in sorted(todo):
  p=path(name)
  with safe_open(p,framework='pt',device='cpu') as f:
   for key in f.offset_keys() if hasattr(f,'offset_keys') else f.keys():
    if key not in todo[name]:continue
    dest=todo[name].pop(key)
    t=f.get_tensor(key)
    assert dest.shape==t.shape and dest.dtype==t.dtype
    dest.copy_(t,non_blocking=True)
    del t
   assert not todo[name],name
  torch.cuda.synchronize()
  report('loaded',name,gib(),avail());status('dense')
load_dense()
# Public single-machine runner uses an already verified local checkpoint.
# Keep the historical logical layout, without depending on another process's FDs.
paths={i:P/f'experts-{i:02d}.safetensors' for i in range(2,38)}
for i,p in paths.items():assert p.stat().st_size>6.56*G
disk=list(range(2,20) if A==4 else range(20,38))
from startup_layout import initial, checked_host
direct=os.environ.get('MAGI_LAB_DIRECT')=='1'
if direct and A!=5:raise ValueError('Unexpected worker layout')
paired=os.environ.get('MAGI_LAB_PAIRED')=='1'
gpu,host,stream=initial(disk,direct,paired=paired)
state['paired_io']=paired
state['direct_layout']=direct
state['startup_experts']=gpu+host
if direct:
 from mixed_io import load as read_host
ram=[i for i in paths if i not in disk]
sources={}
for i in gpu+host:
 assert avail()>14
 p=paths[i]
 values=packed(p,i)
 if i in gpu:
  vals=tuple(t.cuda(non_blocking=True) for t in values)
  torch.cuda.synchronize()
  expert(i)._gptq_int4=Magi2GptqExperts(vals)
  del vals
 elif direct:
  with cf.ThreadPoolExecutor(4) as readers:
   sources[i]=checked_host(p,i,values,allocate=torch.empty_like,reader=read_host,pool=readers)
 else:sources[i]=tuple(t.clone() for t in values)
 del values
 advise(p)
 state.update(last_loaded=i)
 report('expert',i,'gpu' if i in gpu else 'cpu',gib(),avail());status('experts')
for i in ram:sources[i]=packed(paths[i],i)
pipe=HeadPipeline(sources[ram[0]])
pipe.src=None
pool=cf.ThreadPoolExecutor(1)
class Paged(nn.Module):
 def __init__(self,i):
  super().__init__()
  self.i=i
 def forward(self,head,device):
  if head==0:
   pipe.next_index=0
   pipe.src=sources.get(self.i)
   if pipe.src is None:pipe.src=packed(paths[self.i],self.i)
  out=pipe(head,device)
  if head==15:pipe.src=None
  return out
for i in sources.keys()|set(stream):expert(i)._gptq_int4=Paged(i)
state.update(gpu=gpu,ram=sorted(sources),stream=stream,shards=41)
gc.collect();torch.cuda.empty_cache()
report('READY',gib(),avail(),state)
# No request spool or background service in the public build.
