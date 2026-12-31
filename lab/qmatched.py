"""Compare close shots at corresponding times, with small pose/scale changes.

The before-vs-after measurements elsewhere use identical tracked regions.
Here generations can differ in framing, blinking, light and expression. The
figures are diagnostic only. Do not compute a combined quality score.
"""
import sys,json,math,os
from pathlib import Path
import numpy as np
from qportrait import (cv,roi,network,small,mask,compute,digest,load_frame,
                       open_frames, W,H)


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def write(path,obj):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False),'utf8')
    tmp.replace(path)


def sample(files):
    master=files[0]
    assert master.stem.endswith('-wan') and all(f.parent==master.parent for f in files)
    edits=read(master.with_suffix('.edges.json'))['transition']
    assert not edits.get('unresolved')
    first=max([132,edits['index']+8]+[i+8 for i in edits.get('overlap') or []])
    assert first<=206
    source=digest(master)
    nominal=read(master.with_name(master.stem[:-4]+'.json'))
    assert nominal['frames']==250 and nominal['fps']==25 and nominal['wan']
    dates={t for t in range(first,249) if t%2==0 and t%25 not in (12,13)}
    for f in files[1:]:
        assert read(f.with_suffix('.pass.json'))['input_sha256']==source
    records=[{} for _ in files]
    pipes=[open_frames(file) for file in files]
    try:
        prior=None
        for t in range(250):
            if t not in dates and t+1 not in dates:
                for handle in pipes:
                    assert len(handle.stdout.read(W*H*3//2))==W*H*3//2
                prior=None
                continue
            now=[load_frame(handle) for handle in pipes]
            if t not in dates:
                prior=now
                continue
            assert prior is not None
            key=now[0]
            pixels=np.concatenate([q.ravel() for q in (key.y,key.uv[:,:,0],key.uv[:,:,1])])
            bgr=cv.cvtColor(pixels.astype('uint8').reshape(H*3//2,W),cv.COLOR_YUV2BGR_I420)
            _,boxes=network.detect(small(bgr))
            if boxes is None or boxes[0][-1]<.81:continue
            points=2.*boxes[0][4:14].reshape(5,2)
            direction=points[1]-points[0]
            span=float(np.linalg.norm(direction))
            if not 52<=span<=185:continue
            ex=direction/span
            ey=np.array((-ex[1],ex[0]))
            offset=(points[2]-points[:2].mean(0))/span
            axis=np.arctan2(*direction[::-1])
            descriptor=[span,float(axis),float(ex@offset),float(ey@offset)]
            masks=mask(key,prior[0],min_span=52)
            if masks is None: continue
            for cur,prev,rows in zip(now,prior,records):
                vals=compute(cur,prev,*masks)
                if not all(math.isfinite(z) and z>1.e-5 for z in vals.values()):continue
                rows[t]=[descriptor,{k:round(z,5) for k,z in vals.items()}]
    finally:
        for handle in pipes:
            handle.stdout.close()
            assert handle.wait()==0
    for pic,rows in zip(files,records):
        data=dict(method='matched-time-v1',source=source,sha=digest(pic),values=rows,
                  inputs=[nominal[k] for k in ('seed','condition_hash','input_refs','prompt_hash')])
        write(pic.with_suffix('.correspondence.json'),data)
        print(pic.stem,'eligible',len(rows))


def compare(p,q):
    a,b=[read(x.with_suffix('.correspondence.json')) for x in (p,q)]
    assert a['inputs']==b['inputs'] and a['method']==b['method']=='matched-time-v1'
    assert a['sha']==digest(p) and b['sha']==digest(q)
    accepted=[]
    keys=[]
    for i in sorted(set(a['values'])&set(b['values']),key=int):
        da,x=a['values'][i]
        db,y=b['values'][i]
        if abs(math.log(da[0]/db[0]))>math.log(1.10):continue
        if abs(da[1]-db[1])>.13:continue
        if math.hypot(da[2]-db[2],da[3]-db[3])>.145:continue
        keys.append(int(i))
        accepted.append({k:100*(y[k]/v-1.) for k,v in x.items()})
    if len(keys)<10 or max(keys)-min(keys)<42:
        return dict(samples=len(keys),eligible=False,keys=keys)
    return dict(samples=len(keys),eligible=True,keys=keys,ratios={
        k:[round(float(v),1) for v in np.percentile([g[k] for g in accepted],[25,50,75])]
        for k in accepted[0]})


if __name__=='__main__':
    if sys.argv[1]=='sample':
        sample([Path(x) for x in sys.argv[2:]])
    elif sys.argv[1]=='compare':
        left=Path(sys.argv[2])
        for name in sys.argv[3:]:
            b=Path(name)
            v=compare(left,b)
            v.pop('keys')
            print(left.stem,b.stem,v)
    else:raise ValueError('mode')
