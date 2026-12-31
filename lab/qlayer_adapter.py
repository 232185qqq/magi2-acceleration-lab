"""Reversible LoRA on 4 dense projections per expert block + bounded striped disk IO."""
import hashlib,os,time,json,torch,contextlib,concurrent.futures as cf
from safetensors.torch import load_file
import torch.nn.functional as F
from head_pipeline import packed
from speed_v2 import swap
import ops_v2
from collections import Counter
from qlayer_scales import group
SHA='585b6825aece1ddd41f399cbbce8c6ce0b1e72c09ab2717adb2a31f92e521091'
@contextlib.contextmanager
def adapters(w,version,alpha):
 enabled=True
 assert version==3 and len(alpha)==2
 sha=SHA if version==3 else 'e198caa3ecdb6d060848178d4d678e0f052827eafc632502df1edb4aa67b990c'
 handles=[];hits=Counter()
 try:
  if enabled:
   p=w.R/('dmd2-v3-g0042.safetensors' if version==3 else 'dmd2-v4-g0120.safetensors')
   assert not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==sha
   d=load_file(p,device='cuda')
   assert len(d)==(288 if version==3 else 432)
   def hook(key,a,b,att):
    family=group(key)
    def add(mod,args,y):
     x=args[0]
     assert x.shape[-1]==a.shape[-1] and y.shape[-1]==b.shape[-2]
     if key.endswith('linear_qkv') and att._qkv_q_grouped:
      raise RuntimeError('unexpected Q layout')
     xy=x.view(-1,x.shape[-1]) if x.is_contiguous() else x.reshape(-1,x.shape[-1])
     yy=y.view(-1,y.shape[-1]) if y.is_contiguous() else y.contiguous().view(-1,y.shape[-1])
     assert len(xy)==len(yy)
     if a.ndim==3:
      from sglang.multimodal_gen.runtime.models.dits.magi2_layers import modality_runs
      ids=args[1];assert ids.numel() in (1,len(xy))
      runs=modality_runs(ids) if ids.numel()>1 else [(0,len(xy),int(ids.item()))]
     else:runs=[(0,len(xy),None)]
     for lo,length,idx in runs:
      aa,bb=(a,b) if idx is None else (a[idx],b[idx])
      for start in range(lo,lo+length,4096):
       stop=min(start+4096,lo+length)
       h=F.linear(xy[start:stop].to(aa.dtype),aa)
       yy[start:stop].add_(F.linear(h,bb).to(yy.dtype),alpha=alpha[family])
     hits[key]+=1
     return yy.view_as(y)
    return add
   for i in range(2,38):
    block=w.m.blocks[i]
    for k in ('attention.linear_proj','attention.linear_qkv','mlp.shared_gate_up_proj','mlp.shared_down_proj')+(('mlp.modality_gate_up_proj','mlp.modality_down_proj') if version==4 else ()):
     prefix=f'block.layers.{i}.{k}'
     a,b=d[prefix+'.lora_A'],d[prefix+'.lora_B']
     mod=block.get_submodule(k)
     assert a.shape[-2]==b.shape[-1]==32 and tuple(mod.weight.shape[-2:])==(b.shape[-2]*mod.num_modality,a.shape[-1])
     handles.append(mod.register_forward_hook(hook(prefix,a,b,block.attention)))
   assert len(handles)==144 and sum(group(k[:-7]) for k in d if k.endswith(".lora_A"))==72
   w.report('DMD2 ready',len(handles),sha[:10])
  yield hits
 finally:
  for h in handles:h.remove()




