"""Inspect 720p25 decoded video without editing source files."""
from pathlib import Path
import sys,json,cv2 as cv,numpy as np,hashlib,time
cv.setNumThreads(3)
def g(x,s):
 return cv.GaussianBlur(x,(0,0),s)
def grad(y):
 return cv.magnitude(cv.Sobel(y,cv.CV_32F,1,0,ksize=3,scale=.125),cv.Sobel(y,cv.CV_32F,0,1,ksize=3,scale=.125))
def warp(x,m):
 return cv.remap(x,m,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
def mesh(w,h):
 return np.dstack(np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)))
def q(x,p):
 return float(np.percentile(x,p)) if x.size else np.nan
def frame_stats(yuv,last=None,mv=None):
 y=yuv[:,:,0].astype(np.float32)
 uv=yuv[:,:,1:].astype(np.float32)
 low=g(y,1.3)
 fine=g(y,.65)
 broad=g(y,3.6)
 v=grad(low)
 # Quantify edge acutance separately from fine noise in pixels without strong structure.
 flat=(v<1.8)&(grad(broad)<1.5)&(broad>=18)&(broad<233)
 strong=(v>11)&(v<45)
 hf=y-fine
 ac=grad(fine)
 mid=fine-low
 band=low-broad
 out=dict(flat_fraction=float(np.mean(flat)),edge_fraction=float(np.mean(strong)),noise=q(np.abs(hf[flat]),87),edge_ratio=q((ac[strong]+.1)/(v[strong]+.1),80),contrast=q(np.abs(mid[strong]),75),mottle=q(np.abs(band[flat]),87),chroma=q(np.abs((uv-g(uv,2))[flat]),90))
 # Energy locked to the decoder lattice. Standard deviations of phase profiles in luma.
 h=((y.shape[0]-32)//16)*16
 u=((y.shape[1]-32)//16)*16
 z=(y-g(y,1.7))[16:h+16,16:u+16]
 z=np.clip(z,-6.,6.)
 out['periodic']=float(z.reshape(h//16,16,u//16,16).mean((0,2)).std())
 if last is not None and mv is not None:
  m,ok=mv
  diff=y-warp(last,m)
  accepted=flat&ok&(np.abs(g(diff,2.5))<5)&(np.abs(diff)<20)
  out['temporal']=q(np.abs((diff-g(diff,1.6))[accepted]),85)
  out['drift']=q(np.abs(g(diff,1.5)[accepted]),85)
  out['valid']=float(np.mean(accepted))
 return out
def examine(path):
 v=cv.VideoCapture(str(path));assert v.isOpened()
 assert v.get(cv.CAP_PROP_FPS)==25 and v.get(cv.CAP_PROP_FRAME_WIDTH)==1280 and v.get(cv.CAP_PROP_FRAME_HEIGHT)==720
 d=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
 coords=mesh(640,360);full=mesh(1280,720)
 small=prev=None;last=None;rows=[];cuts=[];tiles=[];i=0;repeats=[]
 while True:
  ret,img=v.read()
  if not ret:break
  yuv=cv.cvtColor(img,cv.COLOR_BGR2YCrCb)
  y=yuv[:,:,0]
  small=cv.resize(y,(640,360),interpolation=cv.INTER_AREA)
  if prev is not None:
   delta=float(cv.absdiff(prev,small).mean());cuts.append(delta)
   if delta<.2:repeats.append(i)
  if i%4==2 or i%4==3:
   mv=None
   if prev is not None and cuts[-1]<29:
    f=d.calc(small,prev,None)
    b=d.calc(prev,small,None)
    grid=coords+f
    agree=f+warp(b,grid)
    ok=(grid[:,:,0]>3)&(grid[:,:,0]<636)&(grid[:,:,1]>3)&(grid[:,:,1]<356)&(np.sum(agree**2,axis=-1)<.8)
    mv=full+2*cv.resize(f,(1280,720)),cv.resize(ok.astype('uint8'),(1280,720),interpolation=cv.INTER_NEAREST)>0
   data=frame_stats(yuv,last,mv)
   rows.append(dict(n=i,**data))
  if i in (0,28,55,80,105,120,128,140,152,165,178,192,202,214,229,246):
   tile=cv.resize(img,(352,198),interpolation=cv.INTER_AREA)
   cv.putText(tile,f'{i/25:.2f}',(8,188),cv.FONT_HERSHEY_SIMPLEX,.45,(10,10,10),2,cv.LINE_AA)
   cv.putText(tile,f'{i/25:.2f}',(8,188),cv.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv.LINE_AA)
   tiles.append(tile)
  prev=small;last=y.astype(np.float32);i+=1
 assert i==250 and len(tiles)==16
 v.release()
 def aggregate(lo,hi):
  rs=[r for r in rows if lo<=r['n']<hi]
  out={}
  for k in set().union(*[r.keys() for r in rs])-{'n'}:
   values=[r[k] for r in rs if k in r and np.isfinite(r[k])]
   if values:out[k]=round(float(np.median(values)),4)
  return out
 result=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=i,repeats=repeats,front=aggregate(0,113),end=aggregate(150,249),all=aggregate(0,249),motion=round(float(np.median(cuts)),3),shifts=[(int(j)+1,round(cuts[j],2)) for j in np.argsort(cuts)[-6:][::-1]])
 path.with_suffix('.stats.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
 board=np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,16,4)])
 path.with_suffix('.sheet.jpg').write_bytes(cv.imencode('.jpg',board,[cv.IMWRITE_JPEG_QUALITY,95])[1].tobytes())
 print(path.name,result['end'],result['shifts'][:2],flush=True)
if __name__=='__main__':
 for f in sys.argv[1:]:examine(Path(f))

