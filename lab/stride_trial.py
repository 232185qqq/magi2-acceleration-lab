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
import shared_forward as acc
import stride_lora as lr
from types import SimpleNamespace as NS
def decode(w,z,output):
 m=Magi2BaseTurboLoader.load_vae(Path('model/turbo_vae')).eval().requires_grad_(False).to(device='cuda',dtype=torch.bfloat16)
 cfg=Magi2BasePipelineConfig()
 z=z.unsqueeze(0).to(next(m.parameters()))
 scale,shift=get_channelwise_decode_scale_and_shift(cfg.vae_config.arch_config,z.device,torch.float32)
 with use_vae_decode_quality(m,'high'):
  pix=m.decode((z/scale+shift).to(z.dtype),group=None,return_uint8_thwc=True)
  rgb=_video_frames(pix,12.5)
 n,h,x,c=rgb.shape
 assert n==65 and c==3 and (x,h)==(768,432) and rgb[::8].std()>1 and (rgb[0]!=rgb[-1]).any()
 tmp=output.with_suffix('.tmp.mp4')
 subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{x}x{h}','-r','13','-i','pipe:','-vf','crop=960:540:0:2' if h==544 else 'null','-c:v','libx264','-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],input=rgb.tobytes(),check=True)
 tmp.replace(output)
 return output.stat().st_size

KEYS=['TRAIN_SCENE_A','TRAIN_SCENE_B','EVAL_SCENE']
def make(w,key,seed):
 grid=(17,27,48);steps=16;count=2
 textfile=w.R/(key+'.text.safetensors')
 text=load_file(textfile)['text'].cuda().float()
 images=references(w,key,count)
 clean()
 v=math.prod(grid);al=math.ceil(5.2*44100/1024)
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
def dump(p,things):
 tmp=p.with_suffix('.part')
 save_file({k:v.detach().cpu().contiguous().clone() for k,v in things.items()},tmp);tmp.replace(p)
def reproduce(w,engine,cs,folder,student):
 name='student' if student else 'teacher'
 report=folder/(name+'.json')
 history=json.loads(report.read_text()) if report.exists() else dict(rows=[],fits=[],mode=name)
 plan=[j for j in range(16) if not student or j-1 not in lr.PAIRS]
 def stepfile(j):return folder/(name+str(j)+'.safetensors')
 if student:weights=load_file(folder/'MAGI2-16to12-R16-v1.safetensors',device='cuda')
 n=cs[0].v
 if history['rows']:
  prev=history['rows'][-1]['j']
  data=load_file(stepfile(prev),device='cuda')
  for i,c in enumerate(cs):c.video,c.audio=data[f'v{i}'],data[f'a{i}']
  del data
 for j in plan[len(history['rows']):]:
  if (w.R/'pause').exists():raise RuntimeError('paused')
  start=time.monotonic()
  q=[feed(c,j) for c in cs]
  if j==0 and not student:
   if not (folder/'serial.safetensors').exists():
    y=engine.forward(j,q,n,serial=True)[0][0]
    dump(folder/'serial.safetensors',{'out':y})
    history['serial']=engine.log[-1]
    w.atomic(report,history)
    w.report('serial',history['serial']['seconds'])
    del y
  samples=engine.forward(j,q,n,capture=(j in lr.PAIRS))
  if j==0 and not student:
   original=load_file(folder/'serial.safetensors',device='cuda')['out']
   delta=(original-samples[0][0]).abs()
   history['parity']=dict(equal=bool(torch.equal(original,samples[0][0])),maxerr=float(delta.max()))
   w.report('parity',history['parity'])
   w.atomic(report,history)
   assert history['parity']['equal']
   del original,delta
  s=cs[0].sch
  if not student and j in lr.PAIRS:
   saved={}
   for i,(o,z) in enumerate(samples):
    saved[f'z{i}']=z;saved[f'o{i}']=o[:n,:48]
   dump(folder/'pair.safetensors',saved)
   del saved,o,z
  if not student and j-1 in lr.PAIRS:
   pair=load_file(folder/'pair.safetensors',device='cuda')
   coef=float((s.video[j]-s.video[j+1])/(s.video[j-1]-s.video[j+1]))
   ys=[(o[:n,:48]-pair[f'o{i}'])*coef for i,(o,_) in enumerate(samples)]
   metrics=lr.learn([pair[f'z{i}'] for i in range(3)],ys,j-1,folder)
   history['fits'].append(metrics)
   w.report('fit',metrics)
   del pair,ys
  merged=student and j in lr.PAIRS
  ck={}
  for i,(out,z) in enumerate(samples):
   if merged and i==0:out[:n,:48].add_(lr.apply(weights,j,z))
   advance(cs[i],j,out,j+1+int(merged))
   ck[f'v{i}']=cs[i].video;ck[f'a{i}']=cs[i].audio
  dump(stepfile(j),ck)
  del ck,q,samples,out,z
  history['rows'].append(dict(engine.log[-1],wall=round(time.monotonic()-start,3)))
  w.atomic(report,history)
  w.report(name,j,len(history['rows']),engine.log[-1]['seconds'],w.avail())
  w.status('predict')
 if not student:
  lr.build(folder)
  dump(folder/'truth.safetensors',{'video':cs[2].video})
  clean();decode(w,cs[2].video,folder/'teacher.mp4')
 else:
  truth=load_file(folder/'truth.safetensors',device='cuda')['video']
  history['final_rmse']=[lr.loss(c.video,truth) for c in cs]
  w.atomic(report,history)
  for i,f in enumerate(('own','naive')):
   clean();decode(w,cs[i].video,folder/(f+'.mp4'))
 return dict(steps=len(plan),elapsed=sum(r['wall'] for r in history['rows']),phase=name)

def run(w,data):
 assert w.A==5 and data['confirm']=='stride_v1'
 folder=w.R/'stride_r16_v1'
 folder.mkdir(exist_ok=True)
 assert not folder.is_symlink() and not (folder/'naive.mp4').exists()
 engine=acc.Lake(w)
 try:
  engine.prepare()
  w.status('predict')
  a=None
  if not (folder/'teacher.mp4').is_file():
   cs=[make(w,k,seed) for k,seed in zip(KEYS,[871,193,4217])]
   a=reproduce(w,engine,cs,folder,False)
   del cs
   clean()
  cs=[make(w,KEYS[-1],4217) for i in range(2)]
  b=reproduce(w,engine,cs,folder,True)
  return dict(teacher=a,student=b)
 finally:
  engine.close()

