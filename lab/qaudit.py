"""Compare a finish against its own master, under identical raw pixel masks.

These are descriptive checks of unwanted changes, not a quality score. Each
pair uses the original motion field, one frame number and one set of regions.
The test has no access to a different seed, a target photograph, or a face ID.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from qfinish import cv, W, H, parse, g, box, mag, small, large, FULL, HALF, warp
import subprocess as sp

def load_frame(stream):
    buf = stream.stdout.read(W*H*3//2)
    if len(buf) != W*H*3//2:
        raise IOError('short video')
    return parse(buf)

def open_frames(path):
    return sp.Popen(['ffmpeg','-nostdin','-v','error','-threads','3','-i',str(path),
                     '-pix_fmt','yuv420p','-an','-f','rawvideo','-'],stdout=sp.PIPE)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def sample(i,a,b,pre_a,pre_b):
    x,y = a.y,b.y
    result = {'i':i,'bias':float((y-x).mean()),'chroma_bias':float(abs((b.uv-a.uv).mean((0,1))).max())}
    fine = g(x,.8)
    mid = g(x,2.)
    edge = mag(fine)
    after = mag(g(y,.8))
    rim = (edge>8)&(edge<55)
    border = (x>21)&(x<230)
    flat = (mag(mid)<1.95)&(box(np.minimum(edge,10.),7)<1.92)&border
    quiet = (mag(mid)<3.4)&(mag(g(x,3.6))<2.9)&border
    lines = (edge>2.2)&(edge<7.5)&(mag(mid)>1.3)&border
    delta = y-x
    result['boundary'] = float(np.mean((np.abs(delta)>4)&(edge<1.3)))
    result['clipping'] = float(np.mean(((y<=16)|(y>=235))&border))
    if rim.sum()>140:
        result['rim_gain'] = float(after[rim].mean()/edge[rim].mean())
        overshoot = np.maximum(y-cv.dilate(x,None),cv.erode(x,None)-y)
        result['halo'] = float((overshoot[rim]>3).mean())
    if lines.sum()>140:
        result['weak_gain'] = float(after[lines].mean()/edge[lines].mean())
    def ratio(first,second,region):
        return float(np.mean(abs(second[region]))/max(.01,np.mean(abs(first[region]))))
    if flat.sum()>900:
        result['micro'] = ratio(x-fine,y-g(y,.8),flat)
        result['mid'] = ratio(fine-g(x,3.6),g(y,.8)-g(y,3.6),flat)
    if cv.absdiff(a.thumb,pre_a.thumb).mean()>20:
        return result
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fwd=dis.calc(a.thumb,pre_a.thumb,None)
    bwd=dis.calc(pre_a.thumb,a.thumb,None)
    consistency=fwd+warp(bwd,HALF+fwd)
    motion=FULL+2*large(fwd)
    dx=x-warp(pre_a.y,motion)
    dy=y-warp(pre_b.y,motion)
    stable=(large((consistency**2).sum(-1))<.52)&(box(abs(dx),5)<7.)&border
    if (stable&quiet).sum()>500:
        result['shimmer'] = ratio(dx-g(dx,2.5),dy-g(dy,2.5),stable&quiet)
    if (stable&rim).sum()>100:
        result['rim_motion'] = ratio(dx,dy,stable&rim)
    return result

def median(rows):
    return {k:round(float(np.median([r[k] for r in rows if k in r])),5)
            for k in sorted(set().union(*(r.keys() for r in rows))-{'i'})}

def compare(master,test):
    assert master != test
    metadata=json.loads(test.with_suffix('.pass.json').read_text('utf8'))
    assert metadata['input_sha256']==digest(master) and metadata['frames']==250
    a,b=open_frames(master),open_frames(test)
    rows=[]
    selected=set(range(3,247,7))|{16,17,18,120,121,122,123,124,125,246}
    needed=selected|{i-1 for i in selected}
    try:
        for i in range(250):
            if i not in needed:
                for p in (a,b):
                    assert len(p.stdout.read(W*H*3//2))==W*H*3//2
                continue
            first,second=load_frame(a),load_frame(b)
            if i in selected:
                rows.append(sample(i,first,second,prev_a,prev_b))
            prev_a,prev_b=first,second
    finally:
        a.stdout.close()
        b.stdout.close()
        ac,bc=a.wait(),b.wait()
    assert ac==bc==0 and len(rows)==len(selected)
    result={'master':master.name,'master_sha':metadata['input_sha256'],'edited':test.name,'sha':digest(test),
            'wide':median([r for r in rows if 25<=r['i']<116]),
            'near':median([r for r in rows if r['i']>=143]),'all':median(rows),
            'max_mean_luma_bias':round(max(abs(r['bias']) for r in rows),4),
            'max_mean_chroma_bias':round(max(abs(r['chroma_bias']) for r in rows),4),
            'frames':len(rows),'samples':rows}
    test.with_suffix('.audit.json').write_text(json.dumps(result,indent=2),'utf8')
    print(test.stem,result['all'],result['max_mean_luma_bias'],result['max_mean_chroma_bias'],flush=True)

if __name__=='__main__':
    for test in sys.argv[2:]:
        compare(Path(sys.argv[1]),Path(test))
