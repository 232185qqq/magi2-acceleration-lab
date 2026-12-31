"""Single-host reference-only MAGI-2 procedure. No job runs on import."""
import torch,json,time,math,re,gc,os,subprocess,hashlib
from pathlib import Path
from safetensors.torch import load_file,save_file
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2BaseWanLoader,Magi2BaseTurboLoader
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import base_denoising as dn,base_references as br,base_media
from sglang.multimodal_gen.configs.pipeline_configs.magi2 import Magi2BasePipelineConfig
from sglang.multimodal_gen.configs.models.vaes.base import get_channelwise_decode_scale_and_shift
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_decoding import _video_frames
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import use_vae_decode_quality
import ops_v2
from speed_v2 import swap
def clean():
 torch.cuda.synchronize()
 gc.collect()
 torch.cuda.empty_cache()
def references(w,key,count):
 vae=Magi2BaseWanLoader.load_vae(Path('model/vae')).eval().requires_grad_(False).to(device='cuda',dtype=torch.float32)
 images=[]
 for i in range(count):
  src=w.R/(key+f'.ref{i}.png')
  assert src.is_file() and not src.is_symlink()
  rgb=base_media.prepare_reference_image(str(src))
  z=br.Magi2BaseReferenceStage._encode_visual_item_gpu(vae,'ref_image',rgb,w.device)
  assert z.shape[0]==48 and torch.isfinite(z).all()
  w.report('reference',i,tuple(z.shape))
  images.append(z.float())
 return images
import io_original as old
import ring_io as fast
from types import SimpleNamespace as NS
def make(w,key,seed):
 grid=(32,45,80);steps=12;count=2
 textfile=w.R/(key+'.text.safetensors')
 text=load_file(textfile)['text'].cuda().float()
 images=references(w,key,count)
 clean()
 v=math.prod(grid);al=math.ceil(5*44100/1024)
 secs=dn._clip_seconds(grid,al,25.0)
 refs=list(dn._reference_rows({'ref_images':images},len(text),secs))
 assert len(refs)==count and all(tag==0 for tag,_,_ in refs)
 pos=v+sum(len(rows) for tag,rows,c in refs)
 T=pos+al+len(text)
 coords=dn._coordinates(grid,al,len(text),0,w.device,refs,fps=25.0,seconds=secs,group_by_modality=True)
 modes=torch.full((T,),2,device=w.device,dtype=torch.long)
 modes[:pos]=0;modes[pos:pos+al]=1
 tid=modes.clone();tid[v:pos]=2
 x=torch.zeros((T,64),device=w.device)
 offset=v
 for tag,rows,c in refs:
  x[offset:offset+len(rows),:rows.shape[1]]=rows
  offset+=len(rows)
 sampler=dn.Magi2EulerScheduler(steps,7.,3.)
 times=torch.stack([sampler.video[:-1],sampler.audio[:-1],torch.zeros(steps)],1).cuda()
 features=dn.sinusoidal_embedding_1d(w.m.config.time_channel_dim,times*1000)
 video=torch.randn(48,*grid,generator=dn._generator(seed,'base_video')).cuda()
 audio=torch.randn(al,64,generator=dn._generator(seed,'base_audio')).cuda()

 return NS(x=x,v=v,pos=pos,al=al,features=features,tid=tid,video=video,audio=audio,grid=grid,sch=sampler,inputs=dict(x=x,text=text,coords=coords,modality=modes,valid=T))
def feed(c,j):
 c.x[:c.v,:48]=c.video.flatten(1).T
 c.x[c.pos:c.pos+c.al]=c.audio
 return dict(c.inputs,time_features=c.features[j].index_select(0,c.tid))

def advance(c,j,out,end):
 s=c.sch
 vv=out[:c.v,:48].T.reshape_as(c.video)
 va=out[c.pos:c.pos+c.al]
 c.video,c.audio=s.step(j,c.video,c.audio,vv,va,dt_v=(s.video[j]-s.video[end]).cuda(),dt_a=(s.audio[j]-s.audio[end]).cuda())
 assert torch.isfinite(c.video).all() and torch.isfinite(c.audio).all()
def one(w,c,engine,mode,hits,j=0):
 t=time.monotonic()
 hits.clear()
 torch.cuda.reset_peak_memory_stats()
 size=fast.counter()
 feeds=feed(c,j)
 out=engine.forward(j,feeds)
 assert len(hits)==144 and min(hits.values())>=1
 assert torch.isfinite(out).all()
 torch.cuda.synchronize()
 row=dict(mode=mode,seconds=time.monotonic()-t,physical=(fast.counter()-size)/2**30,
    peak=torch.cuda.max_memory_allocated()/2**30,gpu=len(w.gpu),host=len(w.sources),
    layers=len(w.stream),wait=sum(engine.log[-1]['wait'].values()),coverage=len(hits))
 if mode=='ring':advance(c,j,out,j+1)
 w.report('timing',row)
 return row,out.cpu()
def run(w,data):
 assert data['confirm']=='io720_v1'
 key=data['id']
 assert re.fullmatch('[a-f0-9]{32}',key)
 assert (w.R/key/'output.mp4').is_file()
 path=w.R/key/'io720.json'
 save=w.R/key/'io720-baseline.safetensors'
 results=json.loads(path.read_text()) if path.exists() else dict(runs=[],errors=[],seed=4217)
 def checkpoint():
  w.atomic(path,results)
  w.status('benchmark')
 start=time.monotonic()
 prev=len(w.gpu)
 assert prev in (5,6,8)
 try:
  swap(w,5)
  c=make(w,key,4217)
  clean()
  with old.adapters(w,True) as hits:
   if not save.exists() or not results['runs']:
    engine=old.Lake(w)
    try:
     begin=time.monotonic()
     engine.prepare();clean()
     prep=time.monotonic()-begin
     row,baseline=one(w,c,engine,'existing',hits)
     save_file({'out':baseline.contiguous()},save)
     results['runs'].append(dict(row,prep=prep))
     checkpoint()
    finally:
     engine.close()
     del engine
     clean()
   else:baseline=load_file(save)['out']
   for n in [6,5]:
    engine=fast.Ring(w,slots=3)
    try:
     begin=time.monotonic()
     engine.prepare(n)
     clean()
     prep=time.monotonic()-begin
     row,out=one(w,c,engine,'ring',hits)
     row.update(prep=prep,equal=torch.equal(out,baseline),maxerr=float((out-baseline).abs().max()))
     w.report('io comparison',row['equal'],row['maxerr'])
     results['runs'].append(row)
     checkpoint()
     assert row['equal']
     del out,baseline
     row,out=one(w,c,engine,'ring',hits,1)
     results['runs'].append(row)
     results['mean_s']=sum(q['seconds'] for q in results['runs'][-2:])/2
     results['project_s']=241.24+12*results['mean_s']
     results['pass']=results['project_s']<=1480
     assert save.is_file() and not save.is_symlink() and save.resolve().parent==(w.R/key).resolve()
     save.unlink()
     checkpoint()
     break
    except torch.cuda.OutOfMemoryError:
     if n<=5 or len(results["runs"])>1:raise
     w.report('ring gpu6 capacity, retry gpu5')
     results['errors'].append('gpu6 OOM')
     checkpoint()
    finally:
     w.pipe.src=None
     engine.close()
     del engine
     clean()
 finally:
  clean()
  swap(w,prev)
  results['elapsed']=time.monotonic()-start
  checkpoint()
 return results

