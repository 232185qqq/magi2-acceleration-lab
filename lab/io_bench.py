import torch,os,gc,json,time,hashlib,concurrent.futures as cf
from pathlib import Path
from ring_io import Ring,bounds,byteview,counter,G,load_layer
from paired_io import load
from head_pipeline import packed
from ops_v2 import dn,b,context,digest,expected
from speed_v2 import swap
def verify(w,ring,i):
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

 with context():
  t=time.monotonic();cnt=counter()
  with ring.stage([i]):y=block(x.clone())
  torch.cuda.synchronize()
  dt=time.monotonic()-t
  sig=digest(y)
  assert sig==expected[str(i)],(i,sig)
  return dict(layer=i,sig=sig,seconds=dt,read=ring.read[i],wait=ring.wait[i],GiB=(counter()-cnt)/G,free=w.avail())
def clean():
 torch.cuda.synchronize()
 gc.collect()
 torch.cuda.empty_cache()
def run(w,data):
 assert data['confirm']=='iobench_v1'
 assert not (w.R/'pause').exists()
 begin=time.monotonic()
 m=w.m
 before=(list(w.gpu),sorted(w.sources),list(w.stream))
 assert len(w.gpu)==int(data['placement']) and len(w.sources)==23 and w.pipe.src is None
 i=w.stream[1];p=w.paths[i]
 assert p.parent==w.P and not p.is_symlink()
 assert w.avail()>16
 test=dict(layer=i,account=w.A,baseline=[],hybrid=[],ring=[])
 def save():
  w.status('benchmark')
  w.atomic(w.R/'iobench_v1.json',test)
 buf=tuple(torch.empty_like(x) for x in packed(p,i))
 with cf.ThreadPoolExecutor(4) as pool:
  for online in (False,True,True):
   w.advise(p)
   t=load(p,i,buf,pool,online)
   test['hybrid' if online else 'baseline'].append(t)
   w.report('pair-bench',online,t)
   save()
 del buf
 clean()
 ring=Ring(w,slots=3)
 try:
  # Test the identical head order and slices used in full video inference.
  ring.prepare(len(w.gpu))
  test['cached']=list(ring.extra)
  for ix in w.stream[:2]:
   w.advise(w.paths[ix])
   row=verify(w,ring,ix)
   test['ring'].append(row)
   w.report('ring-bench',row)
   save()
 finally:
  ring.close()
  clean()
 assert before==(w.gpu,sorted(w.sources),w.stream)
 test.update(restored=True,elapsed=time.monotonic()-begin)
 save()
 return test

