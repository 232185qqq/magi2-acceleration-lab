"""Close shot focus and temporal texture checks. The detector finds eye/cheek
regions on synthetic video only. No identification, embeddings, or face matching.
Outputs are limited to aggregate metrics and region coordinates for inspection.
"""
import hashlib,sys,json,os
import cv2 as cv,numpy as np,subprocess as sp
from pathlib import Path
from qmetrics import mesh,warp,grad,g
cv.setNumThreads(3)
f=Path(__file__).with_name('face_detection_yunet_2023mar.onnx')
assert hashlib.sha256(f.read_bytes()).hexdigest()=='8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
network=cv.FaceDetectorYN.create(str(f),'',(640,360),.62)
half=mesh(640,360);full=mesh(1280,720)
def quant(a,n):return round(float(np.percentile(a,n)),3)
def roi(x,rows):
    eyes=x[4:8].reshape(2,2)
    nose=x[8:10]
    lips=x[10:14].reshape(2,2)
    d=float(np.linalg.norm(eyes[1]-eyes[0]))
    if d<46 or d>405:return
    theta=float(np.rad2deg(np.arctan2(*(eyes[1]-eyes[0])[::-1])))
    cheek=np.zeros((720,1280),np.uint8)
    detail=np.zeros_like(cheek)
    def area(dst,xy,a,b):
        cv.ellipse(dst,tuple(np.rint(xy).astype(int)),(round(a*d),round(b*d)),theta,0,360,1,-1)
    for j,e in enumerate(eyes):
        area(detail,e,.32,.155)
        centre=e*.53+lips[j]*.47+(e-eyes[1-j])*.14
        area(cheek,centre,.174,.182)
    area(cheek,eyes.mean(axis=0)*1.4-nose*.4,.21,.12)
    return cheek.astype(bool),detail.astype(bool),d,eyes.mean(axis=0)
def examine(path):
    process=sp.Popen(['ffmpeg','-loglevel','error','-nostdin','-threads','3','-ss','4.8','-i',str(path),'-frames:v','130','-an','-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE)
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    rows=[];test=[];previous=None
    try:
        for i in range(120,250):
            frame=process.stdout.read(720*1280*3//2)
            yuv=np.frombuffer(frame,np.uint8).reshape(1080,1280)
            y=yuv[:720]
            low=cv.resize(y,(640,360),interpolation=cv.INTER_AREA)
            last=previous;previous=(low,y)
            if i<126 or i%4!=2:continue
            test.append(i)
            rgb=cv.cvtColor(yuv,cv.COLOR_YUV2BGR_I420)
            ok,boxes=network.detect(cv.resize(rgb,(640,360),interpolation=cv.INTER_AREA))
            if boxes is None:continue
            hit=boxes[0]
            found=roi(hit[:-1]*2,rows)
            if not found:continue
            skin,eyes,d,centre=found
            if eyes.sum()<250:continue
            y=y.astype(np.float32)
            fine=g(y,.65);mid=g(y,1.28);big=g(y,3.5)
            fg=grad(fine);mg=grad(mid)
            eye_slope=quant(fg[eyes],90)
            sharp=quant(abs(fine-mid)[eyes],88)
            row=dict(n=i,eye_xy=[round(float(k)) for k in centre],eye_span=round(d),eye_grad=eye_slope,eye_sharp=sharp,score=round(float(hit[14]),3))
            rows.append(row)
            fl=skin&(mg<3.4)&(grad(big)<2.75)&(y>28)&(y<228)
            if fl.sum()<340:continue
            row.update(flat_pixels=int(fl.sum()),fine=quant(abs(y-fine)[fl],85),mottle=quant(abs(fine-big)[fl],85))
            a=low;b=last[0]
            fw=dis.calc(a,b,None);bw=dis.calc(b,a,None)
            maps=half+fw
            err=fw+warp(bw,maps)
            valid=cv.resize((np.sum(err**2,axis=2)<.7).astype('uint8'),(1280,720),interpolation=cv.INTER_NEAREST)>0
            diff=y-warp(last[1].astype(np.float32),full+2*cv.resize(fw,(1280,720)))
            join=fl&valid&(np.abs(diff)<19)&(np.abs(g(diff,3))<6)
            if join.sum()>280:
                row.update(twitch=quant(abs(diff-g(diff,2))[join],85),wave=quant(abs(g(diff,2))[join],85))
    finally:
        process.stdout.close();assert process.wait()==0
    def summarise(lo,hi):
        ss=[x for x in rows if lo<=x['n']<hi]
        out={'detected':len(ss),'checks':len([x for x in test if lo<=x<hi])}
        for k in ('eye_grad','eye_sharp','eye_span','fine','mottle','twitch','wave'):
            vals=[x[k] for x in ss if k in x]
            if vals:out[k]=quant(np.asarray(vals),50)
        return out
    times={s:summarise(25*s,25*s+25) for s in range(5,10)}
    main=summarise(125,249)
    path.with_suffix('.face.json').write_text(json.dumps(dict(sha=hashlib.sha256(path.read_bytes()).hexdigest(),overall=main,seconds=times,samples=rows),indent=2),'utf8')
    print(path.name,main,'eye/s',[x.get('eye_grad') for x in times.values()],flush=True)
if __name__=='__main__':
    for path in sys.argv[1:]:examine(Path(path))