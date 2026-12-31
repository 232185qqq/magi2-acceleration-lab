"""V29. Resolve fine-scale decoder disagreement *before* motion filtering.

Wan and Turbo decode the exact same latent. Keep Wan for structure and
colour. The two decoders have very different residuals on a flat patch but
agree at real high-contrast edges. Use that observation only below a pixel
and on low-energy colour components. Do not exchange spatial coordinates.
"""
import hashlib
import json
import subprocess as sp
import sys
import time
from pathlib import Path

from qfinish import W,H,Picture,main,parse,g,box,clip,cv,np,small
from qplanes import build,split


def local_agreement(a,b,level):
    power = box(a*a+b*b,5)
    mismatch = box((a-b)**2,5)
    return clip((mismatch-.013)/(power+level)), power


def limit(x,cap):
    return x/np.sqrt(1.+np.square(x/cap))


def prior(a,b):
    # Optical flow and structural decisions continue to use the Wan image.
    y = a.y
    sa,sb = g(y,.87),g(b.y,.87)
    da,db = y-sa,b.y-sb
    confidence,energy = local_agreement(da,db,.23)
    matched = np.exp(-box(np.square(sa-sb),5)/25.)
    k = matched*clip((confidence+.035)*1.47)
    # A short line or spot is allowed to survive even when just one decoder
    # carries it. Smoothly revert to Wan around such disagreements.
    weight = .42*g(k/(1.+np.square(energy/16.)),.9)
    fine = limit(weight*(db-da),1.16)
    ca,cb = a.uv,b.uv
    ac,bc = g(ca,1.18),g(cb,1.18)
    u,v = ca-ac,cb-bc
    diff = box(np.square(ac-bc).sum(-1),3)
    support = small(matched)*np.exp(-diff/10.)
    support *= np.exp(-box(np.square(u-v).sum(-1),3)/10.)
    chroma = limit(.42*support[...,None]*(v-u),.88)
    return Picture(y+fine,ca+chroma,a.thumb)


def dual(p,target,strength,clarity,start,end,*,builder=build,method='coherent-pair-v29'):
    assert p.name.endswith('-wan.mp4') and not target.exists()
    begin = time.monotonic()
    base = p.name[:-len('-wan.mp4')]
    timing = p.with_name(base+'.json')
    source = p.with_name(base+'-turbo.mp4')
    assert not source.is_symlink() and not timing.is_symlink()
    h = json.loads(timing.read_text('utf8'))
    cost = h['turbo_seconds']
    assert h['wan'] and 0 < cost < 200 and h['fps']==25 and h['frames']==250
    a,b = split(p)
    spec = json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=width,height,r_frame_rate,pix_fmt,nb_frames,color_space',
        '-of','json',str(source)]))['streams'][0]
    assert [spec[k] for k in ('width','height','r_frame_rate','pix_fmt','nb_frames','color_space')]==[
        1280,720,'25/1','yuv420p','250','bt709']
    second = sp.Popen(['ffmpeg','-nostdin','-loglevel','error','-threads','2',
        '-ss',str(start/25),'-i',str(source),'-frames:v',str(end-start),'-an',
        '-f','rawvideo','-pix_fmt','yuv420p','-'],stdout=sp.PIPE)
    errors = []
    size = W*H*3//2
    def prepare(frame):
        block = second.stdout.read(size)
        assert len(block)==size
        aux = parse(block)
        error = float(cv.absdiff(frame.thumb,aux.thumb).mean())
        # Check alignment frame by frame, especially the hard cut. A
        # mismatched secondary frame must never be fused into the picture.
        if error>4.0:
            raise ValueError(f'parallel decode mismatch, luma MAE {error:.2f}')
        errors.append(error)
        return prior(frame,aux)
    try:
        main(p,target,strength,clarity,start,end,cleaner=builder(a,b),method=method,
             five=True,crf=5,indexed=True,independent_at=b,prepare=prepare)
        assert len(errors)==end-start and second.stdout.read(1)==b''
    finally:
        second.stdout.close()
        rc = second.wait()
    assert rc==0
    stamp = target.with_suffix('.pass.json')
    report = json.loads(stamp.read_text('utf8'))
    elapsed = round(time.monotonic()-begin,3)
    report.update(seconds=round(elapsed+cost,3),post_seconds=elapsed,
                  auxiliary_seconds=cost,auxiliary=hashlib.sha256(source.read_bytes()).hexdigest(),
                  max_difference=round(max(errors),4),samples=len(errors))
    tmp = stamp.with_suffix('.writing')
    tmp.write_text(json.dumps(report,indent=2),'utf8')
    tmp.replace(stamp)
    print(target.name,'post',elapsed,'incl. second decode',report['seconds'],
          'max luma difference',report['max_difference'])


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]))
