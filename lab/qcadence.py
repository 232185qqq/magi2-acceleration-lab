"""Measure pauses in the unprocessed Wan decode without changing any frames."""
import hashlib
import json
import subprocess as sp
from pathlib import Path
import sys
import numpy as np

def inspect(p):
    fp=hashlib.sha256(p.read_bytes()).hexdigest()
    out=p.with_suffix('.cadence.json')
    if out.is_file():
        old=json.loads(out.read_text('utf8'))
        if fp==old.get('sha256'):
            return old
    proc=sp.Popen(['ffmpeg','-v','error','-nostdin','-threads','3','-i',str(p),
                   '-an','-vf','extractplanes=y','-pix_fmt','gray','-f','rawvideo','-'],
                  stdout=sp.PIPE)
    y1=None
    diffs=[]
    try:
        for index in range(250):
            y=np.frombuffer(proc.stdout.read(1280*720),np.uint8)
            assert y.size==1280*720
            if index:
                diffs.append(float(abs(y.astype('i2')-y1).mean()))
            y1=y
        assert not proc.stdout.read(1)
    finally:
        proc.stdout.close()
        code=proc.wait()
    assert code==0
    d=np.array([0.,*diffs])
    tests=[]
    for i in range(3,247):
        local=np.median(d[[i-2,i-1,i+1,i+2]])
        if local<.6:continue
        tests.append((i,float(d[i]/local)))
    # Compare phases of the 25-fps video, excluding the padded tail.
    values={k:[r for i,r in tests if i%25==k] for k in range(25)}
    phase=min((k for k in values if len(values[k])>=5),key=lambda k:np.median(values[k]))
    report=dict(sha256=fp,method='y_mae_over_neighbour_median',fps=25,
                phase=phase,ratio=round(float(np.median(values[phase])),4),
                low_frames=[i for i,r in tests if r<.25],
                dips=[[i,round(r,3)] for i,r in tests if i%25==phase],
                last=round(float(d[249]),4))
    out.write_text(json.dumps(report,indent=1),'utf8')
    return report

if __name__=='__main__':
    for name in sys.argv[1:]:
        item=Path(name)
        result=inspect(item)
        print(item.stem,result['phase'],result['ratio'],len(result['low_frames']))
