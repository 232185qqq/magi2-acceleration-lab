"""Measure how an individual finish changes the close-up of its own source.

Measurements always sample the same tracked pixels in both versions. SNR
cannot be inferred from these quantities alone. Only evaluate the stable
close-up after the first edit. Face landmarks are used for masks, never ID.
"""
import json
import sys
from pathlib import Path

import numpy as np
from qaudit import W, H, cv, digest, g, mag, warp, small, large, FULL, HALF, open_frames, load_frame
from qface import network, roi


def mask(frame, prev,*,min_span=60):
    raw = np.concatenate([a.reshape(-1) for a in (frame.y, frame.uv[...,0], frame.uv[...,1])])
    bgr = cv.cvtColor(raw.reshape(H * 3//2,W).astype(np.uint8), cv.COLOR_YUV2BGR_I420)
    _, boxes = network.detect(small(bgr))
    if boxes is None or boxes[0][-1]<.79:
        return
    detail = roi(boxes[0][:-1]*2,[])
    if detail is None:
        return
    skin, eyes, span, _ = detail
    if span < min_span or eyes.sum()<380:
        return
    y = frame.y
    smooth = (mag(g(y,1.28))<3.4) & (mag(g(y,3.5))<2.75) & (y>28)&(y<228)
    region = smooth & skin
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    a = flow.calc(frame.thumb,prev.thumb,None)
    b = flow.calc(prev.thumb,frame.thumb,None)
    error = np.square(a+warp(b,HALF+a)).sum(-1)
    field = FULL+2*large(a)
    residual = y-warp(prev.y,field)
    stable = region & (large(error)<.65) & (abs(residual)<12.) & (abs(g(residual,3.))<4.)
    if stable.sum()<350:
        return
    return region,eyes,field,stable


def compute(frame, prev, region, eyes, field, stable):
    y=frame.y
    detail=g(y,.65)
    medium=g(y,3.50)
    motion=y-warp(prev.y,field)
    hi=motion-g(motion,2.)
    dc=frame.uv-g(frame.uv,3.)
    chroma=small(region.astype('f'))>.85
    at=lambda x,n=85: float(np.percentile(np.abs(x),n))
    return dict(grain=at((y-detail)[region]),
                mottle=at((detail-medium)[region]),
                color=at(np.linalg.norm(dc[chroma],axis=-1)),
                eye=at(mag(detail)[eyes],90),
                lash=at((detail-g(y,1.28))[eyes],88),
                shimmer=at(hi[stable]),
                light_change=at(g(motion,2.)[stable]))


def audit(source,others):
    edge=json.loads(source.with_suffix('.edges.json').read_text('utf8'))['transition']
    end=max(edge.get('overlap') or [edge.get('index',125)])
    start=max(132,end+7)
    assert start<231 and others
    files=[source,*others]
    for p in others:
        record=json.loads(p.with_suffix('.pass.json').read_text('utf8'))
        assert record['input_sha256']==digest(source)
    streams=[open_frames(p) for p in files]
    values=[[] for _ in files]
    samples=[]
    used=set(k for k in range(start,249) if (k%4==2 and k%25 not in (12,13)))
    try:
        for t in range(250):
            if t not in used and t+1 not in used:
                for stream in streams:
                    assert len(stream.stdout.read(W*H*3//2))==W*H*3//2
                continue
            current=[load_frame(s) for s in streams]
            if t not in used:
                previous=current
                continue
            m=mask(current[0],previous[0])
            if m is None:
                continue
            samples.append(t)
            for now,then,rows in zip(current,previous,values):
                rows.append(compute(now,then,*m))
    finally:
        for proc in streams:
            proc.stdout.close()
            assert proc.wait()==0
    if len(samples)<5:
        print('insufficient samples',samples)
        return
    results=[]
    for p,rows in zip(files,values):
        current={k:round(float(np.median([r[k] for r in rows])),4) for k in rows[0]}
        report=dict(sha256=digest(p),source=digest(source),method="matched-close-v1",
                    start=start,frames=samples,medians=current,rows=rows)
        if results:
            report['paired_ratio']={k:round(float(np.median([a[k]/max(.001,b[k])
                    for a,b in zip(rows,values[0])])),4) for k in rows[0]}
        results.append(report)
        p.with_suffix('.portrait.json').write_text(json.dumps(report,allow_nan=False),'utf8')
        print(p.stem,len(samples),current,flush=True)


if __name__=='__main__':
    audit(Path(sys.argv[1]),[Path(name) for name in sys.argv[2:]])
