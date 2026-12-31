"""720p YUV video finishing pass, preserving decoded timing, colour matrix and focus changes.
No generative filters or frame interpolation. Use immediately neighbouring frames with occlusion checks.
"""
import numpy as np, cv2 as cv, subprocess as sp, os,time,sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
cv.setNumThreads(2)
W,H=1280,720
def mesh(w,h):return np.dstack(np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)))
HALF=mesh(640,360)
FULL=mesh(W,H)
def warp(x,m):
 return cv.remap(x,m,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
def clip(x):return np.clip(x,0,1)
def g(x,r):return cv.GaussianBlur(x,(0,0),r)
def box(x,s):return cv.boxFilter(x,-1,(s,s))
def mag(x):return cv.magnitude(cv.Sobel(x,-1,1,0,scale=.125),cv.Sobel(x,-1,0,1,scale=.125))
def small(x):return cv.resize(x,(640,360),interpolation=cv.INTER_AREA)
def large(x):return cv.resize(x,(W,H))
def tone(y):
 # 8-pixel phase correction. Never remove a full phase mean in flat gradients.
 e=mag(g(y,1.2))
 low=clip((5-e)/4.5)
 residual=np.clip(y-g(y,1.2),-2.5,2.5)
 phase=lambda img:img.reshape(90,8,160,8).mean((0,2))
 bias=phase(residual*low)/(phase(low)+.08)
 bias-=bias.mean()
 return np.clip(bias,-.65,.65)
@dataclass
class Picture:
 y:object
 uv:object
 thumb:object
def parse(b):
 n=W*H;q=n//4
 a=np.frombuffer(b,dtype=np.uint8)
 y=a[:n].reshape(H,W)
 uv=np.stack([a[n:n+q].reshape(360,640),a[n+q:].reshape(360,640)],-1)
 return Picture(y.astype(np.float32),uv.astype(np.float32),small(y))
def pair(a,b):
 if a is None or b is None:return None
 if cv.absdiff(a.thumb,b.thumb).mean()>23:return None
 f=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
 return f.calc(a.thumb,b.thumb,None),f.calc(b.thumb,a.thumb,None)
def aligned(src,dst,flow):
 f,b=flow
 m=f+HALF
 err=f+warp(b,m)
 ok=(m[:,:,0]>1)&(m[:,:,0]<638)&(m[:,:,1]>1)&(m[:,:,1]<358)
 diff=warp(src.thumb,m).astype(np.float32)-dst.thumb
 confidence=ok*np.exp(-(err*err).sum(axis=-1)*1.1-box(diff*diff,3)/96)
 fullmap=FULL+2*large(f)
 return warp(src.y,fullmap),warp(src.uv,m),confidence
def clean(frame,l,r,f,gflow,strength,clarity):
 y=frame.y;uv=frame.uv
 ysum=np.zeros_like(y);yw=np.ones_like(y)
 csum=np.zeros_like(uv);cw=np.ones_like(uv)
 for ref,field in [(l,f),(r,gflow)]:
  if field is None:continue
  ty,tuv,trust=aligned(ref,frame,field)
  dy=ty-y;dc=tuv-uv
  weight=large(trust)*np.exp(-(dy*dy)/86)
  ysum+=dy*weight;yw+=weight
  weight=trust[:,:,None]*np.exp(-(dc*dc)/58)
  csum+=dc*weight;cw+=weight
 # Low-contrast gradients retain temporal detail. Taper changes near real edges.
 y0=y+ysum/yw*min(1,strength)
 uv0=uv+csum/cw*min(1,strength)
 bias=tone(y0)
 y0=y0-.85*np.tile(bias,(90,160))
 low=g(y0,1.05);grad=mag(low)
 flat=g(clip(1-(grad/4.4)**2),1.25)
 flat*=clip((y-18)/20)*clip((234-y)/23)
 edge=g(clip((grad-1.3)/6.0),.8)
 # Isolate fine chroma errors while keeping colour changes at object boundaries.
 c_low=g(uv0,2.6)
 cw=small(flat)[:,:,None]*np.exp(-((uv0-c_low)/6)**2)
 uv1=uv0+strength*(.62*cw*(c_low-uv0)+.10*(g(uv0,.65)-uv0))
 # Mid-frequency, low slope variations are often perceived as coloured surface speckles.
 cb,cr=cv.split(uv0)
 warm=large(clip((cr-129)/7)*clip((164-cr)/13)*clip((137-cb)/13)*clip((cb-86)/21))
 warm=g(warm,1.8)
 smooth=g(y0,3.0)
 err=smooth-y0
 consistency=np.exp(-(err/7.6)**2)
 denoise=strength*(flat*(.19*(low-y0)+(.14+.40*warm)*consistency*err))
 fine=g(y0,.60)-g(y0,1.55)
 # Only boost pre-existing local contours, not synthetic skin, shadow or defocused background.
 enhance=clarity*edge*np.clip(fine*.32,-3.8,3.8)
 y1=y0+denoise+enhance
 out=[np.rint(np.clip(p,0,255)).astype(np.uint8).tobytes() for p in (y1,uv1[:,:,0],uv1[:,:,1])]
 return b''.join(out),float(np.mean(np.abs(y1-y))),float(np.abs(uv1-uv).mean()),float(np.std(bias))
def main(p,target,strength=1.,clarity=1.,start=0,end=250,cleaner=clean,method='temporal-v1',five=False,crf=10,steady_qp=None,indexed=False,independent_at=None,prepare=None):
 assert type(crf)==int and 1<=crf<=18
 assert steady_qp is None or (type(steady_qp)==int and 4<=steady_qp<=18)
 mode=['-crf',str(crf)] if steady_qp is None else ['-qp',str(steady_qp),'-x264-params','ipratio=1:pbratio=1:aq-mode=0:psy=0:mbtree=0']
 if independent_at is not None:
  assert start<independent_at<end
  mode.extend(['-forced-idr','1','-force_key_frames',f'expr:eq(n,{independent_at-start})'])
 assert 0<=start<end<=250 and not target.exists()
 t=time.monotonic()
 spec=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=color_space,width,height,r_frame_rate,pix_fmt,nb_frames','-of','json',str(p)]))['streams'][0]
 assert (spec['width'],spec['height'],spec['r_frame_rate'],spec['pix_fmt'])==(1280,720,'25/1','yuv420p') and int(spec['nb_frames'])==250
 # Mark the raw input as well as the output. On recent FFmpeg versions an
 # untagged pipe is interpreted as BT.601 when exporting to tagged BT.709,
 # changing already-correct YUV samples a second time.
 transfer=['-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv'] if spec.get('color_space')=='bt709' else []
 src=sp.Popen(['ffmpeg','-nostdin','-loglevel','error','-threads','4','-ss',str(start/25),'-i',str(p),'-frames:v',str(end-start),'-an','-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE)
 tmp=target.with_suffix('.writing.mp4')
 dst=sp.Popen(['ffmpeg','-nostdin','-y','-loglevel','error','-f','rawvideo','-pix_fmt','yuv420p','-s','1280x720','-r','25',*transfer,'-i','-','-an','-c:v','libx264','-threads','5',*mode,'-preset','fast',*transfer,'-movflags','+faststart',str(tmp)],stdin=sp.PIPE)
 def get():
  b=src.stdout.read(W*H*3//2)
  if not b:return None
  parsed=parse(b)
  return parsed if prepare is None else prepare(parsed)
 logs=[];pending=[]
 def emit(f):
  buf,y,c,b=f.result()
  dst.stdin.write(buf)
  logs.append((y,c,b))
 try:
  with ThreadPoolExecutor(max_workers=3) as pool:
   l=None;mid=get();r=get()
   left=None
   far_left=None;link_left=None
   far_right=get() if five else None
   right=pair(mid,r)
   seq=start
   while mid is not None:
    link_right=pair(r,far_right) if five else None
    extra=(far_left,far_right,link_left,link_right) if five else ()
    where=dict(index=seq) if indexed else {}
    pending.append(pool.submit(cleaner,mid,l,r,left,right,strength,clarity,*extra,**where))
    seq+=1
    if len(pending)>=5:emit(pending.pop(0))
    far_left,link_left=l,left
    left=(right[1],right[0]) if right is not None else None
    if five:
     l,mid,r,far_right=mid,r,far_right,get()
     right=link_right
    else:
     l,mid,r=mid,r,get()
     right=pair(mid,r)
   for f in pending:emit(f)
 finally:
  src.stdout.close()
  dst.stdin.close()
  a=src.wait();b=dst.wait()
 assert a==b==0 and len(logs)==end-start
 verification=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=color_range,color_space,color_transfer,color_primaries,nb_frames','-of','json',str(tmp)]))['streams'][0]
 assert int(verification['nb_frames'])==len(logs)
 if transfer:assert verification['color_range']=='tv' and all(verification[k]=='bt709' for k in ('color_space','color_primaries','color_transfer'))
 tmp.replace(target)
 report=dict(method=method,strength=strength,clarity=clarity,seconds=round(time.monotonic()-t,2),frames=len(logs),change=np.mean(logs,axis=0).tolist(),input_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 report['color']=verification
 if steady_qp is None:report['crf']=crf
 else:report['steady_qp']=steady_qp
 if independent_at is not None:report['idr_frame']=independent_at
 target.with_suffix('.pass.json').write_text(json.dumps(report,indent=2))
 print(target.name,report)
if __name__=='__main__':
 main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]))


