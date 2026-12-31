# Generated locally from the matched qphase runner by qflow_build.py
"""Alternative acceleration trials. Shared Euler states are verified before continuation."""
from quality720 import (torch,json,time,math,re,gc,os,subprocess,hashlib,Path,contextlib,dn,
                        clean,make,feed,advance,decode,trywan,save_file,flash_core,nightflash,dmd,swap)
import qtail_state as tail
from qflow import Correction
def run(w,data):
 assert data['confirm']=='qflow' and w.A==5 and data['double'] and data['bf16']
 key=data['id']
 assert re.fullmatch('[0-9a-f]{32}',key) and (w.R/(key+'.text.safetensors')).is_file()
 seed=int(data['seed'])
 assert 0<seed<2147483647
 gpu=int(data['gpu'])
 assert gpu==3
 strength=float(data['strength'])
 shift=float(data['shift'])
 assert 0<=strength<=1.15 and 4<=shift<=8
 deadline=float(data['deadline'])
 assert time.time()<deadline<=(time.time()+86400)
 scale=[strength]
 folder0=w.R/key
 folder0.mkdir(exist_ok=True)
 assert not folder0.is_symlink()
 ticket=hashlib.sha256((key+'features').encode()).hexdigest()[:32]
 receipt=w.R/(ticket+'.out')
 info=json.loads(receipt.read_text())
 assert info['ok'] and info['result']['file']==key+'.text.safetensors'
 begin=float((w.R/(key+'.start')).read_text())
 enc=receipt.stat().st_mtime-begin
 assert 0<enc<800
 version=int(data['version'])
 steps=int(data['steps'])
 assert (w.A==5 and version in (3,4) and 8<=steps<=14) or (w.A==4 and version==0 and steps==16)
 assert version==3 and steps in (8,9,10) and not data.get('save_at')
 assert 0 < data['gain'] <= .4 and .001 <= data['bound'] <= .04
 checkpoint=data.get('save_at',0)
 parent=data.get('parent','')
 assert (not parent or not checkpoint) and (checkpoint==0 or 2<=checkpoint<=min(8,steps-1))
 backend=data.get('attention_backend','flash')
 assert backend=='flash' or (backend=='cudnn' and version==3 and w.A==5)
 use_alt=backend=='cudnn'
 probe=None
 if use_alt:
  import qfast_attn
  probe=qfast_attn.ready()
 weights=data['scales']
 assert len(weights)==steps and all(0<=f<=1.15 for f in weights)
 assert (version!=0 or (not any(weights) and not data['indices'] and shift==7))
 assert json.loads((w.R/(key+'.meta.json')).read_text())['refs']==2
 name=data['label']
 assert re.fullmatch('q[0-9a-z-]{2,34}',name)
 folder=w.R/key/name
 folder.mkdir(exist_ok=True)
 p=folder/'timing.json'
 assert not p.exists() and not (folder/'clip.mp4').exists() and not folder.is_symlink()
 prev=len(w.gpu)
 from qwide_io import Wide
 engine=Wide(w,steps)
 engine.extra_local=int(data["local"])
 start=time.monotonic()
 # Charge the full prior input encoding overhead even though the exact embedding is reused.
 h=dict(model=version,steps=steps,rows=[],seed=seed,encoding=enc,decode_allowance=18.,budget=2960.,account=w.A,refs=2,wall_start=begin,start=time.time())
 h.update(shards_in=prev,attention_backend=backend,probe=probe,reused=0,inherited_seconds=0.,strength=strength,shift=shift,bf16=data['bf16'],gpu=gpu,local=data['local'],taper=data['taper'])
 prevflash=flash_core.attn
 flash_core.attn=qfast_attn.attn if use_alt else nightflash.attn
 success=False
 def mark():
  w.atomic(p,h)
  w.status('predict')
 try:
  mark()
  swap(w,gpu)
  c=make(w,key,seed,steps,shift,[])
  tail.schedule(c,data['indices'],shift,steps,w.m.config.time_channel_dim,dn.sinusoidal_embedding_1d)
  clean()
  engine.prepare(gpu)
  h['ram_changes']=engine.history
  h['stream']=list(w.stream)
  clean()
  with (dmd.adapters(w,version,scale) if version else contextlib.nullcontext({})) as hits:
   h['schedule']=c.sch.video.tolist()
   h['timecodes']=c.sch.audio.tolist()
   flow=Correction(h['schedule'],data['gain'],data['bound'])
   h.update(solver='damped-flow-v1',correction=flow.rows,flow_gain=flow.gain,flow_bound=flow.bound)
   h['prompt_hash']=hashlib.sha256((w.R/(key+'.prompt.txt')).read_bytes()).hexdigest()
   h['condition_hash']=info['result']['digest']
   h['input_refs']=json.loads((w.R/(key+'.meta.json')).read_text())['images']
   h['scales']=weights
   h['fps']=25;h['frames']=250;h['grid']=[63,45,80]
   offset=tail.load(c,folder,h,parent) if parent else 0
   tail.align(engine,offset)
   h['prep']=time.monotonic()-start
   mark()
   for j in range(offset,steps):
    if (w.R/'pause').exists():raise RuntimeError('paused')
    if time.time()+max(330,h['rows'][-1]['seconds'] if j else 330)+25>=deadline:
     h['deadline_stop']=True
     mark()
     return dict(passed=False,deadline=True,completed=j)
    scale[0]=weights[j]
    hits.clear()
    t=time.monotonic()
    calls=qfast_attn.calls if use_alt else nightflash.calls
    out=engine.forward(j,feed(c,j))
    if use_alt:
     if qfast_attn.disabled:
      assert not parent
      h.update(attention_backend='flash',unavailable=qfast_attn.disabled)
     h.update(cudnn_calls=qfast_attn.calls,attention_shape=qfast_attn.first_shape)
     if not qfast_attn.disabled:assert qfast_attn.calls>calls
    else:assert nightflash.calls>calls
    if version:assert len(hits)==(144 if version==3 else 216) and min(hits.values())>=1
    else:assert not hits
    if checkpoint and j+1==checkpoint:
     save_start=time.monotonic()
     tail.snapshot(c,out,folder,h,checkpoint)
     h['save_seconds']=time.monotonic()-save_start
    flow.apply(advance,c,j,out)
    del out
    row=engine.log[-1]
    h['rows'].append(dict(layer_wait=row['wait'],seconds=time.monotonic()-t,scale=scale[0],modules=len(hits),GiB=row['physical_GiB'],wait=sum(row['wait'].values()),gpu=row['gpu'],ram=row['host'],network=row.get('net_GiB',0),hybrid=row.get('hybrid',[])))
    h['peak_GiB']=round(torch.cuda.max_memory_allocated()/2**30,3)
    h['estimated']=h['encoding']+h['prep']+steps*sum(x['seconds'] for x in h['rows'])/(j+1)+h['decode_allowance']
    w.report(name,j+1,h['rows'][-1]['seconds'],h['estimated'])
    if j==1:
     h['passed2']=h['estimated']<=h['budget']
     if not h['passed2'] and version and data.get('gate',True):
      h['stopped_after_two']=True
      mark()
      return dict(passed=False,projected=h['estimated'],completed=2)
    mark()
   clean()
   assert len(flow.rows)==steps-offset and sum(row['factor']>0 for row in flow.rows)>=1
   assert flow.previous is None
   video=c.video
   del c
   engine.close()
   engine=None
   clean()
   assert torch.isfinite(video).all()
   save_file({'video':video.cpu().contiguous()},str(folder/'final.safetensors'))
   h['predecode']=time.monotonic()-start
   decode(w,video,folder/'clip.mp4')
   h['elapsed']=time.monotonic()-start
   h['with_encoding']=h['elapsed']+h['encoding']
   h['first_total']=time.time()-h['start']
   h['run_kind']='wide' if data.get('double') else 'mixed'
   h['turbo_seconds']=h['elapsed']-h['predecode']
   mark()
   if data.get('full',True):trywan(w,video,folder,h)
   h['real_elapsed']=time.monotonic()-start
   h['adjusted_seconds']=h['with_encoding']+h['inherited_seconds']
   h['passed']=h['adjusted_seconds']<=h['budget']
   success=True
   h['keep_resident']=bool(data.get('resident',True))
   mark()
   return dict(passed=h['passed'],elapsed=h['elapsed'],with_encoding=h['with_encoding'],reused=offset,adjusted=h['adjusted_seconds'])
 finally:
  flash_core.attn=prevflash
  if engine is not None:engine.close()
  w.pipe.src=None
  clean()
  if not (success and h['keep_resident'] and len(w.gpu)==3):swap(w,prev)

