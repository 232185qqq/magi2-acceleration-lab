"""R07 only. Measure high-frequency variation after motion compensation, not a noise or quality score."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np

cv.setNumThreads(4)
cv.ocl.setUseOpenCL(False)
def evaluate(gray,prev):
 h,w=gray.shape
 x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
 flow=dis.calc(gray.copy(),prev.copy(),None)
 x+=flow[:,:,0];y+=flow[:,:,1]
 def hp(a):
  a=a.astype('f')
  return a-cv.GaussianBlur(a,(7,7),1.15)
 high=hp(gray)
 d=abs(cv.remap(hp(prev),x,y,cv.INTER_LINEAR)-high)
 m=(x>4)&(x<w-5)&(y>4)&(y<h-5)
 m[:6]=False;m[-6:]=False;m[:,:6]=False;m[:,-6:]=False
 g=cv.GaussianBlur(gray,(9,9),1.8).astype('f')
 edge=cv.magnitude(cv.Sobel(g,-1,1,0),cv.Sobel(g,-1,0,1))/8.
 return [d[m].mean(),d[m&(edge<2)].mean(),d[m&(edge>=2)].mean(),abs(high[m]).mean(),(d[m]>6).mean()*100]
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)

if __name__ == "__main__":
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("files",type=Path,nargs='+')
 print('file region mean_abs_delta flat_delta edge_delta mean_abs_detail pct_over_6')
 for f in parser.parse_args().files:
    cap=cv.VideoCapture(str(f))
    if not cap.isOpened() or [int(cap.get(k)) for k in (cv.CAP_PROP_FRAME_WIDTH,cv.CAP_PROP_FRAME_HEIGHT,cv.CAP_PROP_FPS,cv.CAP_PROP_FRAME_COUNT)] != [1280,720,25,250]:
        raise ValueError('Expected 720p25 and 250 frames')
    stats={}
    for start,end,regions in [(0,75,dict(towers=(484,57,744,200),pillars=(190,135,450,365),water=(230,418,1120,684),light=(885,55,1205,323))),(155,235,dict(face=(335,110,674,340),near=(300,75,905,560)))]:
        cap.set(cv.CAP_PROP_POS_FRAMES,start)
        for i in range(start,end):
            ret,bgr=cap.read()
            if not ret:raise ValueError(f'Cannot decode frame {i}')
            gray=cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
            for loc,(x,y,u,v) in regions.items():
                if i>start:stats.setdefault(loc,[]).append(evaluate(gray[y:v,x:u],prev[y:v,x:u]))
            prev=gray
    cap.release()
    for loc,vals in stats.items():
        print(f.name,loc,*np.round(np.mean(vals,axis=0),3))
