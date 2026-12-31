"""R07 wide-shot experiment. Restore highlight range and suppress unstable detail.

Use a fixed shot-level curve. Motion-aligned neighbours vote only on high
frequencies, never on the visible position of the subject. The second shot is
stream-copied and checked frame by frame. Input: silent 720p25 BT.709 Wan MP4.
"""
import argparse
import json
from pathlib import Path
import subprocess as sp
import tempfile
import time

import cv2 as cv
import numpy as np

W, H = 1280, 720
N = W*H
X, Y = np.meshgrid(np.arange(W, dtype='f'), np.arange(H, dtype='f'))
BLUR = lambda a,s: cv.GaussianBlur(a, (0,0), s)
# Measured on the first 75 R07 frames. The native reference supplies only
# distribution targets, never pixels or motion.
KNOTS = [16,30,59,71,90,116,145,177,199,231,235]
LOOK = [18,37,64,75,91,113.5,139.8,167.5,188,222,234]
LUT = np.interp(np.arange(256), KNOTS, LOOK).astype('f')


def gate(diff, tolerance):
    return np.maximum(0., 1.-(diff/tolerance)**2)**2


def frame(buf):
    raw = np.frombuffer(buf, np.uint8)
    y = raw[:N].reshape(H,W).astype('f')
    guide = cv.resize(y, (W//2,H//2), interpolation=cv.INTER_AREA).astype('uint8')
    uv = raw[N:].reshape(2,H//2,W//2).astype('f') - 128.
    return y, guide, y-BLUR(y,1.16), uv


def filter_wide(prev, cur, nex, dis, tone, strength):
    y, g, band, uv = cur
    weights = np.zeros_like(y)
    residual = np.zeros_like(y)
    for other in (prev,nex):
        if other is None:
            continue
        a,b,hp,_ = other
        flow = cv.resize(dis.calc(g,b,None), (W,H))*2.
        px,py = X + flow[:,:,0], Y + flow[:,:,1]
        aligned = cv.remap(a,px,py,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101)
        delta = cv.remap(hp,px,py,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT_101) - band
        valid = (px>1)&(py>1)&(px<W-2)&(py<H-2)
        err = cv.blur(cv.absdiff(aligned,y),(5,5))
        # High contrast edges and untracked butterfly motion cannot vote.
        weight = gate(err,12.) * gate(delta,9.) * valid
        weights += weight
        residual += weight*delta
    changes = residual/(1.5+weights)
    correction = np.clip(strength*changes,-2.6,2.6)
    # Compress the broad brightness range without crushing detail in stonework.
    base = BLUR(y,2.1)
    idx = np.clip(base,0,254).astype('uint8')
    curve = LUT[idx]+(base-idx)*(LUT[idx+1]-LUT[idx])
    out = y + tone*(curve-base) + correction
    out = np.clip(out,16,235)
    # Neutralise cyan cast in shadows. Keep the vivid blue of the wings.
    u,v = uv
    sat = np.sqrt(u*u+v*v)
    keep = np.clip((sat-26.)/26.,0.,1.)
    balance = tone*(1.-.9*keep)
    fixed = []
    for channel, gain, bias in ((u,.81,-2.25),(v,.735,2.45)):
        c = channel+balance*((gain-1)*channel+bias)
        c -= .22*strength*np.clip(c-BLUR(c,.85),-2.,2.)
        fixed.append(np.clip(c+128.,16,240))
    return b''.join(np.rint(x).astype(np.uint8).tobytes() for x in (out,*fixed))


def hashes(path):
    data = sp.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:v:0',
                            '-f','framemd5','-'],text=True)
    return [s.split(',')[-1].strip() for s in data.splitlines() if not s.startswith('#')]


def render(src,dst,tone,strength):
    start = time.monotonic()
    if src.resolve()==dst.resolve() or dst.exists():
        raise ValueError('Choose an unused output path')
    probe=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(src)]))
    video=probe['streams'][0]
    if (len(probe['streams'])!=1 or video['codec_name']!='h264' or video['width']!=W
            or video['height']!=H or video['r_frame_rate']!='25/1' or video['nb_frames']!='250'
            or video['color_space']!='bt709' or video['pix_fmt']!='yuv420p'):
        raise ValueError('Expected a 10 s R07 Wan export')
    cv.setNumThreads(4)
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    dst.parent.mkdir(exist_ok=True,parents=True)
    ff=['ffmpeg','-nostdin','-v','error','-xerror']
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        tmp=Path(tmp)
        def run(args):
            sp.run(ff+args,cwd=tmp,check=True)
        src=src.resolve()
        run(['-ss','5','-i',str(src),'-map','0:v','-c','copy','portrait.mp4'])
        with sp.Popen(ff+['-i',str(src),'-frames:v','125','-pix_fmt','yuv420p','-f','rawvideo','-'],
                      stdout=sp.PIPE) as reader, sp.Popen(ff+[
            '-f','rawvideo','-pix_fmt','yuv420p','-video_size','1280x720','-r','25','-i','-',
            '-an','-c:v','libx264','-preset','fast','-crf','13','-pix_fmt','yuv420p',
            '-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
            '-video_track_timescale',str(int(video['time_base'].split('/')[1])),
            'wide.mp4'],cwd=tmp,stdin=sp.PIPE) as writer:
            def read():
                buf = reader.stdout.read(N*3//2)
                if len(buf) != N*3//2:
                    raise EOFError('Missing frame')
                return frame(buf)
            prev,cur = None,read()
            for i in range(125):
                nex = read() if i<124 else None
                writer.stdin.write(filter_wide(prev,cur,nex,dis,tone,strength))
                prev,cur=cur,nex
            writer.stdin.close()
            if reader.wait() or writer.wait():
                raise RuntimeError('FFmpeg failed')
        (tmp/'list.txt').write_text('file wide.mp4\nfile portrait.mp4\n',encoding='ascii')
        run(['-f','concat','-i','list.txt','-c','copy','-movflags','+faststart','joined.mp4'])
        a,b=hashes(src),hashes(tmp/'joined.mp4')
        if len(a)!=250 or len(b)!=250 or a[125:]!=b[125:]:
            raise RuntimeError('Cut/keyframe mismatch or altered portrait. Output rejected.')
        (tmp/'joined.mp4').rename(dst)
    print(dst.name, '125 portrait frames verified, seconds',round(time.monotonic()-start,2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--tone',type=float,default=.88)
    parser.add_argument('--strength',type=float,default=.84)
    args=parser.parse_args()
    if not 0<=args.tone<=1 or not 0<=args.strength<=1.5:
        parser.error('tone 0..1, strength 0..1.5')
    render(args.input,args.output,args.tone,args.strength)
