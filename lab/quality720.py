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
import contextlib
import nightadapter as dmd
import flash_core,nightflash
from types import SimpleNamespace as NS
def decode(w,z,output,frames=250):
 m=Magi2BaseTurboLoader.load_vae(Path('model/turbo_vae')).eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
 cfg=Magi2BasePipelineConfig()
 z=z.unsqueeze(0).to(next(m.parameters()))
 scale,shift=get_channelwise_decode_scale_and_shift(cfg.vae_config.arch_config,z.device,torch.float32)
 with use_vae_decode_quality(m,'high'):
  pix=m.decode((z/scale+shift).to(z.dtype),group=None,return_uint8_thwc=True)
  rgb=_video_frames(pix,25.0)
  if frames==188:
   assert len(rgb)==190
   rgb=rgb[:frames]
 n,h,x,c=rgb.shape
 assert n==frames and c==3 and (x,h) in ((960,544),(1280,720)) and rgb[::8].std()>1 and (rgb[0]!=rgb[-1]).any()
 tmp=output.with_suffix('.tmp.mp4')
 subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x}x{h}','-r','25','-i','pipe:','-vf','crop=960:540:0:2' if h==544 else 'scale=in_range=full:out_range=limited:out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','10','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],input=rgb.tobytes(),check=True)
 tmp.replace(output)
 return output.stat().st_size
def full_decode(w,video,output,precision='float',frames=250):
 from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
 from sglang.multimodal_gen.configs.models.vaes.magi2 import Magi2VideoVAEConfig
 from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import remap_wan_pth_state_dict
 config=Magi2VideoVAEConfig(load_encoder=False,load_decoder=True,use_parallel_encode=False,use_parallel_decode=False)
 with torch.device('meta'):m=AutoencoderKLWan(config)
 archive=torch.load('model/vae/Wan2.2_VAE.pth',map_location='cpu',weights_only=True)
 weights=remap_wan_pth_state_dict({k:t for k,t in archive.items() if not k.startswith('encoder.')})
 m.load_state_dict(weights,strict=True,assign=True)
 m.eval().requires_grad_(False)
 m=m.to(device=w.device,dtype=torch.float32 if precision=='float' else torch.bfloat16)
 del weights,archive
 m.use_feature_cache=True
 m.use_tiling=False
 clean()
 cfg=Magi2BasePipelineConfig()
 z=video.unsqueeze(0).float()
 scale,shift=get_channelwise_decode_scale_and_shift(cfg.vae_config.arch_config,z.device,torch.float32)
 x=(z/scale+shift).to(next(m.parameters()).dtype)
 w.report('WAN full decode',x.dtype,tuple(x.shape))
 with use_vae_decode_quality(m,'high'):
  pixels=m.decode(x)
 assert frames in (188,250)
 assert tuple(pixels.shape)==(1,3,189 if frames==188 else 249,720,1280) and torch.isfinite(pixels[:,:,::4]).all()
 rgb=_video_frames(pixels,25.0)
 if frames==188:
  assert len(rgb)==190
  rgb=rgb[:frames]
 del pixels,m
 assert rgb.shape==(frames,720,1280,3) and rgb[::9].std()>3
 tmp=output.with_suffix('.tmp.mp4')
 proc=subprocess.Popen(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','25','-i','pipe:','-an','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','10','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
 try:
  for fr in rgb:proc.stdin.write(fr.tobytes())
 finally:
  proc.stdin.close()
  status=proc.wait()
 assert status==0 and tmp.stat().st_size>90000
 tmp.replace(output)
 return output.stat().st_size
def trywan(w,z,folder,h,frames=250):
 t=time.monotonic();clean()
 try:
  size=full_decode(w,z,folder/'wan.mp4',frames=frames)
  h.update(wan_bytes=size,wan=True)
 except Exception as err:
  import traceback
  traceback.print_exc()
  h.update(wan=False,wan_error=str(err)[:240])
 clean()
 h['wan_seconds']=time.monotonic()-t
def make(w,key,seed,steps,shift,indices,frames=250):
 assert frames in (188,250)
 grid=(48 if frames==188 else 63,45,80);count=2
 textfile=w.R/(key+'.text.safetensors')
 text=load_file(textfile)['text'].cuda().float()
 images=references(w,key,count)
 clean()
 v=math.prod(grid);al=math.ceil((4*grid[0]-2)*44100/(25*1024))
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
 if indices:
  assert len(indices)==steps+1 and indices[0]==0 and indices[-1]==16 and all(i<j for i,j in zip(indices,indices[1:]))
  parent=dn.Magi2EulerScheduler(16,shift,3.)
  sampler.video=parent.video[indices]
  sampler.audio=parent.audio[indices]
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
 assert data['confirm']=='quality720' and w.A in (4,5)
 key=data['id']
 assert re.fullmatch('[0-9a-f]{32}',key) and (w.R/(key+'.text.safetensors')).is_file()
 seed=int(data['seed'])
 assert 0<seed<2147483647
 gpu=int(data['gpu'])
 assert gpu in (2,3)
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
 assert (version==0 and steps==16) or (version in (3,4) and 8<=steps<=14)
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
  c=make(w,key,seed,steps,shift,data['indices'])
  clean()
  engine.prepare(gpu)
  clean()
  with (dmd.adapters(w,version,scale) if version else contextlib.nullcontext({})) as hits:
   h['schedule']=c.sch.video.tolist()
   h['timecodes']=c.sch.audio.tolist()
   h['prompt_hash']=hashlib.sha256((w.R/(key+'.prompt.txt')).read_bytes()).hexdigest()
   h['condition_hash']=info['result']['digest']
   h['input_refs']=json.loads((w.R/(key+'.meta.json')).read_text())['images']
   h['scales']=weights
   h['fps']=25;h['frames']=250;h['grid']=[63,45,80]
   h['prep']=time.monotonic()-start
   for j in range(steps):
    if (w.R/'pause').exists():raise RuntimeError('paused')
    if time.time()+max(330,h['rows'][-1]['seconds'] if j else 330)+25>=deadline:
     h['deadline_stop']=True
     mark()
     return dict(passed=False,deadline=True,completed=j)
    scale[0]=weights[j]
    hits.clear()
    t=time.monotonic()
    out=engine.forward(j,feed(c,j))
    if version:assert len(hits)==(144 if version==3 else 216) and min(hits.values())>=1
    else:assert not hits
    advance(c,j,out,j+1)
    del out
    row=engine.log[-1]
    h['rows'].append(dict(seconds=time.monotonic()-t,scale=scale[0],modules=len(hits),GiB=row['physical_GiB'],wait=sum(row['wait'].values()),gpu=row['gpu'],ram=row['host'],network=row.get('net_GiB',0),hybrid=row.get('hybrid',[])))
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
   h['run_kind']='double' if data.get('double') else 'mixed'
   h['turbo_seconds']=h['elapsed']-h['predecode']
   mark()
   if data.get('full',True):trywan(w,video,folder,h)
   h['real_elapsed']=time.monotonic()-start
   h['passed']=h['with_encoding']<=h['budget']
   mark()
   return dict(passed=h['passed'],elapsed=h['elapsed'],with_encoding=h['with_encoding'])
 finally:
  flash_core.attn=prevflash
  if engine is not None:engine.close()
  w.pipe.src=None
  clean()
  swap(w,prev)

def redecode(w,data):
 folder=w.R/data['id']/data['label']
 assert (folder/'final.safetensors').is_file() and not folder.is_symlink()
 video=load_file(str(folder/'final.safetensors'),device='cuda')['video']
 assert tuple(video.shape)==(48,63,45,80)
 d={}
 assert not (folder/'wan.mp4').exists()
 trywan(w,video,folder,d)
 w.atomic(folder/'decoder-log.json',d)
 return d

