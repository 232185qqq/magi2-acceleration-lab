"""Check a regular pause in these 25 fps samples and test an optional 24 fps copy.

Accept exactly ten strongly supported pauses, one per second in the same
phase. No motion synthesis, no source overwrites. Exclude the padded final
frame from motion statistics. The 25 fps masters are kept for comparisons.
"""
import hashlib
import json
import subprocess as sp
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np

cv.setNumThreads(2)
size = 1280 * 720


def sig(file):
    with file.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def inspect(path, fps):
    stream = json.loads(sp.check_output([
        'ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,avg_frame_rate,nb_frames,duration,color_space,pix_fmt',
        '-of','json',str(path)
    ]))['streams'][0]
    assert stream['width'] == 1280 and stream['height'] == 720
    assert stream['avg_frame_rate'] == f'{fps}/1' and stream['nb_frames'] == str(fps*10)
    assert stream['color_space']=='bt709' and stream['pix_fmt']=='yuv420p'
    assert abs(float(stream['duration']) - 10.) < .0001
    proc=sp.Popen(['ffmpeg','-nostdin','-v','error','-threads','3','-i',str(path),
                   '-an','-vf','extractplanes=y','-pix_fmt','gray',
                   '-f','rawvideo','-'],stdout=sp.PIPE)
    previous = None
    delta, movement, thumbs = [0.], [0.], []
    try:
        for i in range(fps*10):
            b = proc.stdout.read(size)
            assert len(b) == size
            yy = np.frombuffer(b, np.uint8).reshape(720,1280)
            low = cv.resize(yy,(640,360),interpolation=cv.INTER_AREA)
            thumbs.append(cv.resize(low,(160,90),interpolation=cv.INTER_AREA))
            if previous is not None:
                delta.append(float(cv.mean(cv.absdiff(low,previous))[0]))
                points=cv.goodFeaturesToTrack(previous, 380,.008,11)
                assert points is not None and len(points)>40
                kw=dict(winSize=(17,17),maxLevel=3,minEigThreshold=.0002)
                dest,ok,e=cv.calcOpticalFlowPyrLK(previous,low,points,None,**kw)
                src,valid,_=cv.calcOpticalFlowPyrLK(low,previous,dest,None,**kw)
                consistency = np.linalg.norm(src-points,axis=-1)
                mask = (ok==1)&(valid==1)&(consistency<.5)&(e<20.)
                if mask.sum()<28:
                    movement.append(None)
                else:
                    value = np.linalg.norm(dest-points,axis=-1)[mask]
                    movement.append(round(float(2*np.percentile(value,75)),5))
            previous = low
        assert proc.stdout.read(1)==b''
    finally:
        proc.stdout.close()
        status=proc.wait()
    assert status==0
    d = np.asarray(delta)
    v = np.asarray(movement,dtype=float)
    ratios, motion_ratios = {},{}
    for i in range(3,len(delta)-3):
        j=[i-2,i-1,i+1,i+2]
        typical=np.median(d[j])
        speed=np.nanmedian(v[j])
        if typical>.52:
            ratios[i]=round(float(d[i]/typical),4)
        if np.isfinite(v[i]) and speed>.45:
            motion_ratios[i]=round(float(v[i]/speed),4)
    # A one-frame mix before the strongest cut can inflate two of the
    # four local differences. Preserve the first moving pair in the new
    # shot if *both* flow and luma agree on the incoming side. Do not
    # remove any additional frame or extrapolate through the edit.
    k=int(d.argmax())
    after=k+1
    kept={}
    if 3<=k<len(d)-10 and ratios.get(after,1.)<.24:
        level=float(np.median(d[k+2:k+8]))
        track=v[k+2:k+8]
        if (level>1. and np.isfinite(track).all() and float(np.median(track))>.5
            and d[k-1]>3*level and d[k]>4*level and d[after]>.42*level
            and v[after]>.50*np.median(track) and motion_ratios.get(after,0.)>.5):
            kept=dict(position=after, raw=ratios[after], across_luma=float(d[after]/level),
                      across_motion=float(v[after]/np.median(track)))
            ratios[after]=round(kept['across_luma'],4)
    data=dict(fps=fps,sha256=sig(path),frames=len(d),peak_change=k,preserved_after_cut=kept,
              low_change=[i for i,r in ratios.items() if r<.24],
              slow_tracked=[i for i,r in motion_ratios.items() if r<.20],
              near_stop_count=sum(r<.20 for r in motion_ratios.values()),
              tracked_samples=len(motion_ratios),motion_ratios=motion_ratios,
              ratios=ratios,px_per_frame=movement)
    return data, np.stack(thumbs)


def run(path):
    t0=time.monotonic()
    rec,thumb=inspect(path,25)
    dips=rec['low_change']
    assert len(dips)==10 and dips==[dips[0]+25*i for i in range(10)],dips
    phase=dips[0]
    assert 3<=phase<=21
    close=[i for i in dips if abs(rec['peak_change']-i)<=2]
    edges=path.with_suffix('.edges.json')
    adjacent={}
    # Protect the incoming frame and the last outgoing one at every cut.
    # The second frame of an unambiguous new shot can be tested solely
    # against the succeeding shot, without normalising by the cut itself.
    if close:
        k=rec['peak_change']
        assert close==[k+1] and edges.exists()
        cut=json.loads(edges.read_text('utf8'))['transition']
        assert cut.get('index')==k and cut['jump']>.88 and not cut['unresolved'] and not cut['overlap']
        assert 10<k<len(thumb)-12
        luma=np.abs(np.diff(thumb[k:k+8].astype('f'),axis=0))
        speed=rec['px_per_frame'][k+1:k+8]
        assert all(x is not None and x>0 for x in speed)
        support=float(luma[1:].mean(axis=0).mean())
        baseline=float(np.median(speed[1:]))
        assert support>1. and baseline>1.
        delta=float(luma[0].mean())
        assert delta/support<.21 and speed[0]/baseline<.20 and speed[0]<.42
        assert rec['ratios'][k+1]<.17 and k+1 in rec['slow_tracked']
        adjacent=dict(cut=k,unchanged_first_frame=k,omitted=k+1,post_delta=delta/support,post_motion=speed[0]/baseline)
    if edges.exists():
        edit=json.loads(edges.read_text('utf8'))['transition']
        marks=edit.get('overlap') or [edit.get('index')]
        assert all(min(abs(k-i) for i in dips if i not in close)>2 for k in marks if k is not None)
    # A near-static close-up can have a slightly larger brightness ratio
    # owing to grain. Require additional optical flow evidence in that case.
    assert all(rec['ratios'][i] < .18 or (
        rec['ratios'][i] < .22 and rec['motion_ratios'].get(i, 1.) < .20
        and rec['px_per_frame'][i] < .15) for i in dips)
    assert len(set(dips).intersection(rec['slow_tracked']))>=6
    ref=[i for i in range(250) if i not in dips]
    dest=path.with_name(path.stem+'-24fps.mp4')
    partial=dest.with_suffix('.writing.mp4')
    assert not dest.exists() and not partial.exists() and not dest.with_suffix('.json').exists()
    start=time.monotonic()
    sp.run(['ffmpeg','-nostdin','-v','error','-n','-i',str(path),'-an',
            '-vf',f"select='not(eq(mod(n,25),{phase}))',settb=expr=1/24,setpts=N",
            '-fps_mode','cfr','-r','24','-c:v','libx264','-crf','10',
            '-threads','5','-preset','fast','-pix_fmt','yuv420p','-colorspace','bt709',
            '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(partial)],check=True)
    encode=time.monotonic()-start
    new, out=inspect(partial,24)
    error=abs(thumb[ref].astype('i2')-out).mean(axis=(1,2))
    assert max(error)<1. and new['peak_change']==ref.index(rec['peak_change'])
    assert not new['low_change'] and new['near_stop_count']<rec['near_stop_count']
    data=dict(source=path.name,method='24fps-drop-verified-holds-only',input=rec,output=new,
              omitted=dips,post_cut_check=adjacent,max_thumbnail_error=round(float(max(error)),4),
              encode_seconds=round(encode,2),audit_and_encode_seconds=round(time.monotonic()-t0,2))
    with dest.with_suffix('.json').open('x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)
    partial.replace(dest)
    print(dest.name,'held motion',rec['near_stop_count'],new['near_stop_count'],
          'peak change',rec['peak_change'],new['peak_change'],'max delta',data['max_thumbnail_error'],
          'encode',data['encode_seconds'],'total',data['audit_and_encode_seconds'])


if __name__=='__main__':
    for name in sys.argv[1:]:
        run(Path(name))
