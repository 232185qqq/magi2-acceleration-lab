"""Track a blue butterfly for reviewing sample crops.

Sizes describe the visible coloured footprint in an image, not a real-world
dimension. Never render, move, resize or repair the source footage here.
"""
from pathlib import Path
import sys, json
import numpy as np
import cv2 as cv
from qaudit import digest

cv.setNumThreads(2)


def blobs(bgr, close, eye, pale=False):
    img = cv.resize(bgr,(640,360),interpolation=cv.INTER_AREA)
    hh,ss,vv = cv.split(cv.cvtColor(img,cv.COLOR_BGR2HSV))
    if close and pale:
        mask = (hh>=98)&(hh<=131)&(ss>=54)&(vv>=154)
    elif pale:
        mask = (hh>=94)&(hh<=131)&(ss>=62)&(vv>=201)
    elif close:
        mask = (hh>=100)&(hh<126)&(ss>=119)&(vv>=79)
    else:
        mask = (hh>=96)&(hh<126)&(ss>=154)&(vv>=114)
    score = mask.astype('f')*(.52+.48*vv/255.)
    if eye is not None and close:
        x,y,d = eye
        cv.ellipse(score,(round(x/2),round(y/2)),(int(d*.97),int(d*1.27)),0,0,360,0.,-1)
        if pale:
            if x<600: score[:,:int(x/2)+4]=0
            if x>680: score[:,int(x/2)-4:]=0
        mask &= score>0
    grow=11 if close or pale else 7
    bitmap = cv.dilate(mask.astype(np.uint8),np.ones((grow,grow),np.uint8))
    num,_,boxes,_=cv.connectedComponentsWithStats(bitmap, connectivity=8)
    out=[]
    for x,y,w,h,count in boxes[1:]:
        if count < (130 if close else 75) or w>300 or h>270: continue
        xs,ys=slice(x,x+w),slice(y,y+h)
        area=float(score[ys,xs].sum())
        if area<(45 if close else 7): continue
        cx,cy=int(x*2+w),int(y*2+h)
        footprint=int((max(w,h)-grow+1)*2)
        feather=float(np.mean(vv[ys,xs]<77))
        colour=float(np.mean((hh[ys,xs]>96)&mask[ys,xs]))
        vivid=float(np.mean(score[ys,xs]))
        value=np.log1p(area)+min(1.,feather*6.)+min(1.,colour*3.)+min(.65,vivid*2.5)
        if not close:
            value-=((cx-640.)/497.)**2+((cy-345.)/385.)**2
        elif eye:
            value-=min(1.6,abs(cy-eye[1]-92.)/245.)
        out.append([cx,cy,footprint,round(area,3),round(float(value),3)])
    return sorted(out,key=lambda a:-a[-1])[:9]


def trace(frames, start, end):
    indices=[t for t in range(start,end) if frames[t]]
    if not indices: return []
    costs=[];links=[]
    for j,t in enumerate(indices):
        group=np.array(frames[t],dtype=float)
        if not j:
            costs.append(group[:,-1])
            links.append(None)
            continue
        last=np.array(frames[indices[j-1]],dtype=float)
        delta=np.linalg.norm(group[:,None,:2]-last[None,:,:2],axis=-1)/(t-indices[j-1])
        size=abs(np.log((group[:,None,2]+12)/(last[None,:,2]+12)))
        penalty=np.minimum(8.,delta/44.+size*.46)
        cum=costs[-1][None,:]-penalty
        links.append(cum.argmax(1))
        costs.append(group[:,-1]+cum.max(1))
    k=int(costs[-1].argmax())
    result=[]
    for j in range(len(indices)-1,-1,-1):
        i=indices[j]
        result.append([i,*frames[i][k]])
        if j:k=links[j][k]
    return list(reversed(result))


def focus(path,pale=False):
    faces=json.loads(path.with_suffix('.face.json').read_text('utf8'))['samples']
    cut=json.loads(path.with_suffix('.edges.json').read_text('utf8'))['transition']
    split=cut.get('index',cut.get('center',125))
    eyes={r['n']:[*r['eye_xy'],r['eye_span']] for r in faces}
    cap=cv.VideoCapture(str(path))
    frames=[]
    for t in range(250):
        ok,img=cap.read()
        assert ok
        near=min(eyes,key=lambda k:abs(k-t)) if eyes else None
        pupil=eyes[near] if near and abs(near-t)<9 else None
        frames.append(blobs(img,t>=split,pupil,pale))
    cap.release()
    far=trace(frames,0,split)
    close=trace(frames,split,249)
    after=[x for x in close if x[0]>185]
    ratio=[x[3]/eyes[x[0]][2] for x in after if x[0] in eyes]
    result={'hash':digest(path),'pale':pale,'cut':split,'eyes':eyes,'far':far,'near':close,
        'late_footprint_per_eye_span':round(float(np.median(ratio)),3) if ratio else None}
    path.with_suffix('.wing.json').write_text(json.dumps(result,separators=(',',':')),'utf8')
    print(path.stem,'cut',split,'tracked',len(far),len(close),'late footprint/eye span',result['late_footprint_per_eye_span'])
    print('flight',*[p[:4] for p in far if p[0]%16==0])
    print('close',*[p[:4] for p in close if p[0]%15==0])


if __name__=='__main__':
    for f in sys.argv[1:]:
        if f!='--pale':focus(Path(f),'--pale' in sys.argv)
