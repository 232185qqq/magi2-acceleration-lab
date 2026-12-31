"""Check low-contrast, persistent detail independently from spatial noise.

The sampled masks, registration and reference template come from the
untreated file. A larger response can include stronger existing artifacts.
These are proxy measurements only, never a quality ranking.
"""
import sys
import json
from pathlib import Path
import numpy as np
from qaudit import W,H,FULL,HALF,cv,open_frames,load_frame,small,large,digest,box,g,warp,mag
from qface import network,roi


def position(cur):
    pixels=np.concatenate([cur.y.ravel(),cur.uv[:,:,0].ravel(),cur.uv[:,:,1].ravel()])
    thumb=small(cv.cvtColor(pixels.astype('uint8').reshape(H*3//2,W),cv.COLOR_YUV2BGR_I420))
    _,boxes=network.detect(thumb)
    if boxes is None or boxes[0][-1]<.82:
        return None
    reg=roi(2.*boxes[0][:-1],[])
    if reg is None or reg[2]<53:
        return None
    skin,eyes,d,centre=reg
    x,y=centre
    area=(np.square((FULL[...,0]-x)/(2.1*d))+np.square((FULL[...,1]-y)/(1.62*d))<1.)
    return area,skin,eyes


def register(cur,ref):
    # Farneback provides an independent registration check on the closer
    # frames. Only consider tracks with consistent motion in both directions.
    def flow(a,b):
        return cv.calcOpticalFlowFarneback(a.thumb,b.thumb,None,.5,4,13,3,5,1.1,0)
    u,v=flow(cur,ref),flow(ref,cur)
    err=np.square(u+warp(v,HALF+u)).sum(-1)
    shift=FULL+2*large(u)
    delta=cur.y-warp(ref.y,shift)
    good=(large(err)<.19)&(abs(g(delta,1.15))<4.1)&(abs(delta)<9.)
    return shift,good


def band(y):
    return g(y,.76)-g(y,1.96)


def support(raw):
    a,cur,b=raw
    masks=position(cur)
    if masks is None:
        return
    area,skin,eyes=masks
    u,l=register(cur,a)
    v,r=register(cur,b)
    left,right=warp(band(a.y),u),warp(band(b.y),v)
    base=.5*(left+right)
    energy=box(np.square(base),7)
    agree=box(np.square(left-right),7)<.50*energy
    power=mag(g(cur.y,.98))
    guide=(power<7.5)&(energy>.64)&(energy<13.)&agree&area&r&l
    focus=(abs(base)>.65)&guide
    patches=skin&r&l&(power<3.45)
    if focus.sum()<325 or patches.sum()<330:
        return
    return u,v,base[focus],focus,patches


def record(rows,s):
    prev,cur,nxt=rows
    u,v,template,focus,patches=s
    residual=band(cur.y)[focus]
    gain=float((residual*template).sum()/(template*template).sum())
    angular=float((residual*template).sum()/max(.00001,np.linalg.norm(residual)*np.linalg.norm(template)))
    phase=cur.y-.5*(warp(prev.y,u)+warp(nxt.y,v))
    mid=(g(phase,.75)-g(phase,2.5))[patches]
    roll=g(phase,2.5)[patches]
    # Compare chroma at half native resolution in both temporal directions.
    z=cur.uv-.5*(warp(prev.uv,(small(u)-.5)*.5)+warp(nxt.uv,(small(v)-.5)*.5))
    block=small(patches.astype('f'))>.75
    chroma=np.linalg.norm(g(z,.88)[block],axis=-1)
    rms=lambda a:float(np.mean(np.square(a))**.5)
    return dict(response=gain,alignment=angular,texture_error=rms(residual-gain*template),
                diffuse=rms(mid),pulse=rms(roll),colour_ripple=rms(chroma))


def evaluate(paths):
    source=paths[0]
    assert source.stem.endswith('-wan')
    source_sha=digest(source)
    for path in paths[1:]:
        assert json.loads(path.with_suffix('.pass.json').read_text('utf8'))['input_sha256']==source_sha
    cut=json.loads(source.with_suffix('.edges.json').read_text('utf8'))['transition']
    first=max([132,cut['index']+7]+[i+7 for i in cut.get('overlap') or []])
    pick=set(range(first,248,5))
    selected={t+j for t in pick for j in [-1,0,1]}
    streams=[open_frames(path) for path in paths]
    samples=[[] for _ in paths]
    seen=[]
    frames=[]
    try:
        for t in range(250):
            if t not in selected:
                for stream in streams:
                    assert len(stream.stdout.read(W*H*3//2))==W*H*3//2
                frames=[]
                continue
            frames.append([load_frame(stream) for stream in streams])
            if t-1 not in pick:
                continue
            triplets=list(zip(*frames))
            region=support(triplets[0])
            if region is None:
                continue
            seen.append([t-1,int(region[3].sum()),int(region[4].sum())])
            for row,seq in zip(samples,triplets):
                row.append(record(seq,region))
    finally:
        for stream in streams:
            stream.stdout.close()
            assert stream.wait()==0
    if len(seen)<5:
        print('Not enough tracked samples',len(seen))
        return
    for path,rows in zip(paths,samples):
        med={k:round(float(np.median([row[k] for row in rows])),5) for k in rows[0]}
        ratio={k:round(float(np.median([b[k]/a[k] for a,b in zip(samples[0],rows)])),5) for k in rows[0]}
        result=dict(sha=digest(path),source_sha=source_sha,method='aligned_triplets_v1',
                    samples=seen,metrics=med,paired_ratio=ratio,rows=rows)
        path.with_suffix('.texture.json').write_text(json.dumps(result,allow_nan=False),'utf8')
        print(path.stem,len(seen),med)


if __name__=='__main__':
    evaluate([Path(f) for f in sys.argv[1:]])
