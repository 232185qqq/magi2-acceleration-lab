"""Measure shot discontinuities, forward-backward tracks and frame repeats for manual review."""
import cv2 as cv, numpy as np
from pathlib import Path
import json,sys
cv.setNumThreads(3)
def thumb(frame):
    img=cv.resize(frame,(480,270),interpolation=cv.INTER_AREA)
    mono=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    # Chroma and value changes are less sensitive than L1 to foreground occlusion.
    h=cv.calcHist([cv.cvtColor(img,cv.COLOR_BGR2Lab)],[0,1,2],None,[12,10,10],[0,256,64,192,64,192])
    return mono,h/max(1.,float(h.sum()))
def measure(p,n):
    a,h=p;b,k=n
    pix=cv.absdiff(a,b)
    d=float(pix.mean())
    hist=float(cv.compareHist(h,k,cv.HISTCMP_BHATTACHARYYA))
    pts=cv.goodFeaturesToTrack(a,160,.006,8,blockSize=9)
    if pts is None:return (d,hist,0,0,0,0)
    kwargs=dict(winSize=(15,15),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,18,.045))
    dest,x,er=cv.calcOpticalFlowPyrLK(a,b,pts,None,**kwargs)
    check,y,ber=cv.calcOpticalFlowPyrLK(b,a,dest,None,**kwargs)
    ok=(x.ravel()>0)&(y.ravel()>0)&(er.ravel()<22)&(np.linalg.norm((pts-check).reshape(-1,2),axis=1)<.75)
    if ok.sum()<5:return (d,hist,float(ok.mean()),0,0,0)
    flow=(dest-pts).reshape(-1,2)[ok]*(1280/480)
    mag=np.linalg.norm(flow,axis=1)
    return d,hist,float(ok.mean()),float(np.median(mag)),float(np.percentile(mag,90)),float(np.linalg.norm(np.median(flow,axis=0)))
def analyse(path):
    f=cv.VideoCapture(str(path));assert f.isOpened()
    prev=None;vals=[];long=[];queue=[]
    while True:
        ok,img=f.read()
        if not ok:break
        now=thumb(img)
        if prev is not None:vals.append(measure(prev,now))
        if len(queue)==9:long.append(measure(queue.pop(0),now))
        queue.append(now)
        prev=now
    f.release()
    assert len(vals)==249
    m=np.array(vals)
    gap=m[:,0];color=m[:,1];inliers=m[:,2]
    cuts=np.sqrt(np.clip(gap/43,0,1))*np.clip(1-inliers,0,1)*np.clip(.3+color*1.6,0,1)
    peaks=[]
    for j in np.argsort(cuts)[::-1]:
        if len(peaks)==4:break
        if any(abs(j+1-c['frame'])<9 for c in peaks):continue
        peaks.append(dict(frame=int(j+1),at=round((int(j)+1)/25,2),change=round(float(cuts[j]),3),flow_match=round(float(inliers[j]),3)))
    def describe(start,end):
        v=m[start:end]
        return dict(mean_frame_diff=round(float(v[:,0].mean()),2),track_fraction=round(float(np.median(v[:,2])),3),median_pixel_motion=round(float(np.median(v[:,3])),2),fast_pixel_motion=round(float(np.median(v[:,4])),2),global_vector=round(float(np.median(v[:,5])),2))
    z=np.array(long)
    net=np.sqrt(np.clip(z[:,0]/48,0,1))*(1-z[:,2])*np.clip(.15+z[:,1]*1.6,0,1)
    wide=[]
    for k in np.argsort(net[68:165])[::-1]:
        pos=int(k)+68
        if len(wide)==3:break
        if any(abs(z['frame']-(pos+5))<12 for z in wide):continue
        wide.append(dict(frame=pos+5,span=round(float(net[pos]),3),near=round(float(max(cuts[pos:pos+9])),3)))
    data=dict(wide=wide,peaks=peaks,repeats=[int(x+1) for x in np.flatnonzero(gap<.18)],first=describe(0,105),last=describe(150,248))
    path.with_suffix('.motion.json').write_text(json.dumps(data,indent=2),'utf-8')
    print(path.name,wide,peaks[:1],data['repeats'][:8],data['first']['median_pixel_motion'],data['last']['median_pixel_motion'],flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:analyse(Path(p))