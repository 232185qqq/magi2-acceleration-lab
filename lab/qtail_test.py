"""Exact continuation of a synthetic Euler sequence, CPU only."""
import tempfile,torch,json
from types import SimpleNamespace as NS
from pathlib import Path
import qtail_state as t
class Euler:
 def step(self,j,video,audio,dv,da,*,dt_v,dt_a):
  return video-dv*dt_v,audio-da*dt_a
def base(indices):
 s=Euler()
 c=NS(video=torch.randn(48,2,3,3),audio=torch.randn(7,64),sch=s,v=18,pos=21,al=7)
 n=len(indices)-1
 t.schedule(c,indices,7.,n,8,lambda d,t:t)
 h=dict(steps=n,schedule=s.video.tolist(),timecodes=s.audio.tolist(),scales=[1.0]*n,seed=279,account=5,model=3,bf16=True,grid=[2,3,3],condition_hash='hello',prompt_hash='test',input_refs=['x','y'],attention_backend='flash',fps=25,rows=[dict(seconds=2)]*n)
 return c,h
for dtype in (torch.bfloat16,torch.float):
 with tempfile.TemporaryDirectory() as tp:
  d=Path(tp)
  orig=d/'q0main'
  orig.mkdir()
  c,h=base(list(range(0,17,2)))
  x=torch.linspace(1,0,9)
  assert torch.equal(c.sch.video,7*x/(1+6*x))
  assert torch.equal(c.sch.audio,3*x/(1+2*x))
  vel=torch.randn(35,64,dtype=dtype)
  t.snapshot(c,vel,orig,h,7)
  (orig/'timing.json').write_text(json.dumps(h))
  for k in (14,14.375):
   f,h2=base([0,2,4,6,8,10,12,k,15,16])
   video,audio=c.sch.step(6,c.video,c.audio,vel[:c.v,:48].T.reshape_as(c.video),vel[c.pos:c.pos+c.al],
      dt_v=(f.sch.video[6]-f.sch.video[7]),dt_a=(f.sch.audio[6]-f.sch.audio[7]))
   assert t.load(f,d/'q0child',h2,orig.name)==7
   assert torch.equal(video,f.video) and torch.equal(audio,f.audio) and h2['inherited_seconds']==14.
   for field in ('account','seed','model','input_refs','condition_hash','prompt_hash','attention_backend'):
    try:t.load(f,d/'q0child',{**h2,field:'other'},orig.name)
    except AssertionError:pass
    else:raise RuntimeError('fingerprint:'+field)
   h2['scales'][6]=0.
   try:t.load(f,d/'q0child',h2,orig.name)
   except AssertionError:pass
   else:raise RuntimeError('wrong scale')
   mock=NS(ids=list(range(10)),pending={(0,0):1,(0,1):2})
   t.align(mock,7)
   assert mock.pending=={(7,0):1,(7,1):2}
  print('PASS',dtype,'identical 8 / 8+1 progression, fractional, mismatch rejected',flush=True)
