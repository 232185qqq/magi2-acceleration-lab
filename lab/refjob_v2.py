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
def predict_step(w,step,inputs):
 stage=ops_v2.Preload(w)
 hooks=[]
 try:
  for i in w.stream:
   hooks.append(w.m.blocks[i].register_forward_pre_hook(lambda mod,args,i=i:stage.before(i)))
   hooks.append(w.m.blocks[i].register_forward_hook(lambda mod,args,y,i=i:stage.after(i)))
  with ops_v2.context(step):return w.m(**inputs)
 finally:
  for hook in hooks:hook.remove()
  stage.close()
def decode(w,z,output):
 m=Magi2BaseTurboLoader.load_vae(Path('model/turbo_vae')).eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
 cfg=Magi2BasePipelineConfig()
 z=z.unsqueeze(0).to(next(m.parameters()))
 scale,shift=get_channelwise_decode_scale_and_shift(cfg.vae_config.arch_config,z.device,torch.float32)
 with use_vae_decode_quality(m,'high'):
  pix=m.decode((z/scale+shift).to(z.dtype),group=None,return_uint8_thwc=True)
  rgb=_video_frames(pix,12.5)
 n,h,x,c=rgb.shape
 assert n==125 and c==3 and (x,h) in ((960,544),(1280,720)) and rgb[::8].std()>1 and (rgb[0]!=rgb[-1]).any()
 tmp=output.with_suffix('.tmp.mp4')
 subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x}x{h}','-r','12.5','-i','pipe:','-vf','crop=960:540:0:2' if h==544 else 'null','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],input=rgb.tobytes(),check=True)
 tmp.replace(output)
 return output.stat().st_size
def run(w,data):
 key=data['id'];count=data['refs']
 assert re.fullmatch('[0-9a-f]{32}',key) and 2<=count<=8
 assert data.get('confirm')=='run_reference_16' and data['height']=={4:540,5:720}[w.A]
 folder=w.R/key
 folder.mkdir(mode=0o700,exist_ok=True)
 assert not folder.is_symlink()
 output=folder/'output.mp4'
 assert not output.exists()
 grid=(32,34,60) if w.A==4 else (32,45,80)
 seed=int(data['seed'])
 t0=time.monotonic()
 textfile=w.R/(key+'.text.safetensors')
 manifest=dict(grid=list(grid),seed=seed,steps=16,digests=[hashlib.sha256(p.read_bytes()).hexdigest() for p in [textfile]+[w.R/(key+f'.ref{i}.png') for i in range(count)]])
 if (folder/'manifest.json').exists():assert manifest==json.loads((folder/'manifest.json').read_text())
 else:w.atomic(folder/'manifest.json',manifest)
 text=load_file(textfile)['text'].cuda().float()
 images=references(w,key,count)
 clean()
 v=math.prod(grid);al=math.ceil(10*44100/1024)
 secs=dn._clip_seconds(grid,al,12.5)
 refs=list(dn._reference_rows({'ref_images':images},len(text),secs))
 assert len(refs)==count and all(tag==0 for tag,_,_ in refs)
 pos=v+sum(len(rows) for tag,rows,c in refs)
 T=pos+al+len(text)
 coords=dn._coordinates(grid,al,len(text),0,w.device,refs,fps=12.5,seconds=secs,group_by_modality=True)
 modes=torch.full((T,),2,device=w.device,dtype=torch.long)
 modes[:pos]=0;modes[pos:pos+al]=1
 tid=modes.clone();tid[v:pos]=2
 x=torch.zeros((T,64),device=w.device)
 offset=v
 for tag,rows,c in refs:
  x[offset:offset+len(rows),:rows.shape[1]]=rows
  offset+=len(rows)
 sampler=dn.Magi2EulerScheduler(16,7.,3.)
 times=torch.stack([sampler.video[:-1],sampler.audio[:-1],torch.zeros(16)],1).cuda()
 features=dn.sinusoidal_embedding_1d(w.m.config.time_channel_dim,times*1000)
 video=torch.randn(48,*grid,generator=dn._generator(seed,'base_video')).cuda()
 audio=torch.randn(al,64,generator=dn._generator(seed,'base_audio')).cuda()
 checkpoint=folder/'latest.safetensors'
 begin=0
 if checkpoint.exists():
  state=load_file(checkpoint,device='cuda')
  video,audio,begin=state['video'],state['audio'],int(state['step'])
  del state
 prep=time.monotonic()-t0;durations=[]
 for j in range(begin,16):
  if (w.R/'pause').exists():raise RuntimeError('paused before step')
  tick=time.monotonic()
  x[:v,:48]=video.flatten(1).T
  x[pos:pos+al]=audio
  while True:
   try:
    out=predict_step(w,j,dict(x=x,text=text,coords=coords,modality=modes,time_features=features[j].index_select(0,tid),valid=T))
    break
   except torch.cuda.OutOfMemoryError:
    if not w.gpu:raise
    w.report('paging at step',j);w.pipe.src=None
   clean();swap(w,len(w.gpu)-1)
  video,audio=sampler.step(j,video,audio,out[:v,:48].T.reshape_as(video),out[pos:pos+al])
  del out
  assert torch.isfinite(video).all() and torch.isfinite(audio).all()
  tmp=folder/'latest.tmp'
  save_file(dict(video=video.contiguous().cpu(),audio=audio.contiguous().cpu(),step=torch.tensor([j+1])),tmp)
  tmp.replace(checkpoint)
  durations.append(round(time.monotonic()-tick,3))
  w.report('sample',key,j+1,T,durations[-1])
  w.atomic(folder/'progress.json',dict(step=j+1,seconds=durations,tokens=T,prep=prep))
  w.status('predict')
 clean();tick=time.monotonic()
 size=decode(w,video,output)
 return dict(output=output.name,bytes=size,steps_s=durations,total_s=time.monotonic()-t0,decode_s=time.monotonic()-tick,prep_s=prep)

