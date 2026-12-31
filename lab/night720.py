"""Single-host two-reference MAGI-2 procedure. No job runs on import."""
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
import ring_io as acc
import mixed_io,importlib
importlib.reload(mixed_io)
import nightadapter as dmd
import flash_core,nightflash
from types import SimpleNamespace as NS
def decode(w,z,output):
 m=Magi2BaseTurboLoader.load_vae(Path('model/turbo_vae')).eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
 cfg=Magi2BasePipelineConfig()
 z=z.unsqueeze(0).to(next(m.parameters()))
 scale,shift=get_channelwise_decode_scale_and_shift(cfg.vae_config.arch_config,z.device,torch.float32)
 with use_vae_decode_quality(m,'high'):
  pix=m.decode((z/scale+shift).to(z.dtype),group=None,return_uint8_thwc=True)
  rgb=_video_frames(pix,25.0)
 n,h,x,c=rgb.shape
 assert n==250 and c==3 and (x,h) in ((960,544),(1280,720)) and rgb[::8].std()>1 and (rgb[0]!=rgb[-1]).any()
 tmp=output.with_suffix('.tmp.mp4')
 subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x}x{h}','-r','25','-i','pipe:','-vf','crop=960:540:0:2' if h==544 else 'null','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],input=rgb.tobytes(),check=True)
 tmp.replace(output)
 return output.stat().st_size
def make(w,key,seed,steps,shift):
 grid=(63,45,80);count=2
 textfile=w.R/(key+'.text.safetensors')
 text=load_file(textfile)['text'].cuda().float()
 images=references(w,key,count)
 clean()
 v=math.prod(grid);al=math.ceil(10*44100/1024)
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
 sampler=dn.Magi2EulerScheduler(steps,shift,3.)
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

def run(w,data):
 assert data['confirm']=='night720' and w.A in (4,5)
 key=data['id']
 assert re.fullmatch('[0-9a-f]{32}',key) and (w.R/(key+'.text.safetensors')).is_file()
 seed=int(data['seed'])
 assert 0<seed<2147483647
 gpu=int(data['gpu'])
 assert gpu in (2,3)
 strength=float(data['strength'])
 shift=float(data['shift'])
 assert 0.80<=strength<=1.15 and 5<=shift<=8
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
 assert version in (3,4) and steps in (8,9,10)
 assert json.loads((w.R/(key+'.meta.json')).read_text())['refs']==2
 name=f'night-a{w.A}-{seed}'
 folder=w.R/key/name
 folder.mkdir(exist_ok=True)
 p=folder/'timing.json'
 assert not p.exists() and not (folder/'clip.mp4').exists() and not folder.is_symlink()
 prev=len(w.gpu)
 if data.get('double'):
  from nightio import Double
  engine=Double(w,steps)
  engine.extra_local=int(data["local"])
 else:engine=mixed_io.Mixed(w) if data.get('hybrid') else acc.Ring(w,slots=3)
 start=time.monotonic()
 # Charge the full prior input encoding overhead even though the exact embedding is reused.
 h=dict(model=version,steps=steps,rows=[],seed=seed,encoding=enc,decode_allowance=18.,budget=2960.,account=w.A,refs=2,wall_start=begin,start=time.time())
 h.update(strength=strength,shift=shift,bf16=data['bf16'],gpu=gpu,local=data['local'],taper=data['taper'])
 prevflash=flash_core.attn
 if data['bf16']:flash_core.attn=nightflash.attn
 def mark():
  w.atomic(p,h)
  w.status('predict')
 try:
  mark()
  swap(w,gpu)
  c=make(w,key,seed,steps,shift)
  clean()
  engine.prepare(gpu)
  clean()
  with dmd.adapters(w,version,scale) as hits:
   h['fps']=25;h['frames']=250;h['grid']=[63,45,80]
   h['prep']=time.monotonic()-start
   for j in range(steps):
    if (w.R/'pause').exists():raise RuntimeError('paused')
    if time.time()+max(330,h['rows'][-1]['seconds'] if j else 330)+25>=deadline:
     h['deadline_stop']=True
     mark()
     return dict(passed=False,deadline=True,completed=j)
    if data['taper'] and j>=steps-2:scale[0]=strength*(.95 if j==steps-2 else .88)
    hits.clear()
    t=time.monotonic()
    out=engine.forward(j,feed(c,j))
    assert len(hits)==(144 if version==3 else 216) and min(hits.values())>=1
    advance(c,j,out,j+1)
    del out
    row=engine.log[-1]
    h['rows'].append(dict(seconds=time.monotonic()-t,scale=scale[0],modules=len(hits),GiB=row['physical_GiB'],wait=sum(row['wait'].values()),gpu=row['gpu'],ram=row['host'],network=row.get('net_GiB',0),hybrid=row.get('hybrid',[])))
    h['peak_GiB']=round(torch.cuda.max_memory_allocated()/2**30,3)
    h['estimated']=h['encoding']+h['prep']+steps*sum(x['seconds'] for x in h['rows'])/(j+1)+h['decode_allowance']
    w.report(name,j+1,h['rows'][-1]['seconds'],h['estimated'])
    if j==1:
     h['passed2']=h['estimated']<=h['budget']
     if not h['passed2']:
      h['stopped_after_two']=True
      mark()
      return dict(passed=False,projected=h['estimated'],completed=2)
    mark()
   clean()
   video=c.video
   del c
   engine.close()
   engine=None
   clean()
   assert torch.isfinite(video).all()
   decode(w,video,folder/'clip.mp4')
   h['elapsed']=time.monotonic()-start
   h['with_encoding']=h['elapsed']+h['encoding']
   h['first_total']=time.time()-h['start']
   h['run_kind']='double' if data.get('double') else 'mixed'
   h['passed']=h['with_encoding']<=h['budget']
   mark()
   return dict(passed=h['passed'],elapsed=h['elapsed'],with_encoding=h['with_encoding'])
 finally:
  flash_core.attn=prevflash
  if engine is not None:engine.close()
  w.pipe.src=None
  clean()
  swap(w,prev)

