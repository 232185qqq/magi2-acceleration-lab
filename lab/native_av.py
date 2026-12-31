"""Decode a completed MAGI-2 joint run and attach its own stereo waveform.

Start after the inference process has released the GPU. No model download
unless --prepare is requested. Never mix output from two runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time
import numpy as np

RATE = 44100
EAR = '0362dc7e96566869747dbe079b0a6d71c090b0a3a5d5077779e7be17c096d9d5'
STATS = '5a8b278f115f7dc8e4ef2a3a6b3e49037e380383d6c8f2d9e715eaa44098ff2d'
STATS_URL = ('https://huggingface.co/sand-ai/MAGI-2/resolve/'
             'b2622a9d6c127c66ca73d28a73fdd7050f9e171c/audio_latent_stats.safetensors')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def weights(root, prepare=False):
    ear = root / 'ear_vae'
    stats = root / 'base/audio_latent_stats.safetensors'
    if prepare and not stats.exists():
        import requests
        r = requests.get(STATS_URL, timeout=(15, 60))
        r.raise_for_status()
        if len(r.content) != 672 or hashlib.sha256(r.content).hexdigest() != STATS:
            raise ValueError('Unexpected latent statistics')
        stats.parent.mkdir(parents=True, exist_ok=True)
        with stats.open('xb') as f:
            f.write(r.content)
    if sha(stats) != STATS or sha(ear / 'pretrained_weight/ear_vae_44k.pyt') != EAR:
        raise ValueError('EAR or audio statistics hash mismatch')
    return ear


def decode(root, folder=None):
    import torch
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import Magi2EarLoader
    from safetensors.torch import load_file
    model = Magi2EarLoader.load_vae(weights(root)).eval().requires_grad_(False)
    if model.sample_rate != RATE:
        raise ValueError('Unexpected output rate')
    frames=250
    if folder is None:
        z = torch.zeros((431, 64))
    else:
        h = json.loads((folder / 'timing.json').read_text())
        audio = folder / 'last-audio.safetensors'
        frames=h.get('frames')
        if (frames not in (188,250) or h.get('fps') != 25 or len(h['rows']) != 8
                or 'real_elapsed' not in h or h['joint_state']['audio'] != sha(audio)
                or h['joint_state']['video'] != sha(folder / 'final.safetensors')
                or not h['wan'] or h['wan_bytes'] != (folder / 'wan.mp4').stat().st_size
                or ('wan_sha256' in h and h['wan_sha256'] != sha(folder / 'wan.mp4'))):
            raise ValueError('Incomplete run or mismatched source files')
        z = load_file(str(audio), device='cpu')['audio']
    length=328 if frames==188 else 431
    if z.shape != (length, 64) or not torch.isfinite(z).all():
        raise ValueError('Expected finite matching audio latents')
    with torch.inference_mode():
        wave = model.float().cuda().decode(z.cuda()).float().cpu().numpy()
    if wave.shape != (2, length*1024) or not np.isfinite(wave).all():
        raise ValueError('Invalid waveform')
    return wave[:, :frames*RATE//25].T.copy()


def streams(p):
    return json.loads(sp.check_output(['ffprobe','-v','error','-show_streams',
                                       '-of','json',str(p)]))['streams']


def mux(folder, samples):
    src = folder / 'wan.mp4'
    out = folder / 'wan-av.mp4'
    wav = folder / 'native.wav'
    if any(f.exists() for f in (out,wav,folder/'audio.json')):
        raise FileExistsError('Existing audio output')
    frames=len(samples)*25//RATE
    if frames not in (188,250) or samples.shape != (frames*RATE//25, 2) or not np.isfinite(samples).all():
        raise ValueError('Expected 7.52 or 10 seconds of stereo audio')
    original = streams(src)
    if len(original) != 1 or original[0]['codec_type'] != 'video' or (
        int(original[0]['nb_frames']),original[0]['avg_frame_rate']) != (frames,'25/1'):
        raise ValueError('Expected a matching silent source at 25 fps')
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-6:
        raise ValueError('Silent waveform')
    gain = min(1., 0.98/peak)
    with tempfile.TemporaryDirectory(dir=folder) as d:
        a, v = Path(d)/'native.wav', Path(d)/'mux.mp4'
        ff=['ffmpeg','-nostdin','-v','error','-xerror']
        sp.run(ff+['-f','f32le','-ar',str(RATE),'-ac','2','-i','pipe:0',
                   '-c:a','pcm_f32le',str(a)],input=samples.astype('<f4').tobytes(),check=True)
        sp.run(ff+['-i',str(src),'-i',str(a),'-map','0:v:0','-map','1:a:0',
                   '-c:v','copy','-c:a','aac','-b:a','192k','-af',f'volume={gain:.9f}',
                   '-movflags','+faststart',str(v)],check=True)
        video, sound = streams(v)
        if (video['codec_type']!='video' or sound['codec_name']!='aac' or sound['channels']!=2
                or int(sound['sample_rate'])!=RATE or int(video['nb_frames'])!=frames
                or any(abs(float(i['duration'])-frames/25)>.04 or abs(float(i['start_time']))>.04
                       for i in (sound,video))):
            raise ValueError('Stream validation failed')
        def vhash(p):
            return sp.check_output(ff+['-i',str(p),'-map','0:v:0','-c:v','copy','-f','hash','-'])
        if vhash(src)!=vhash(v):
            raise ValueError('Video payload changed')
        y=np.frombuffer(sp.check_output(ff+['-i',str(v),'-map','0:a:0','-f','f32le','-']),dtype='<f4')
        rms=float(np.sqrt(np.mean(y.astype(float)**2)))
        if not np.isfinite(rms) or rms<1e-6:
            raise ValueError('Invalid or silent AAC stream')
        a.replace(wav)
        v.replace(out)
    return dict(gain=gain,sample_rate=RATE,channels=2,peak=peak,aac_rms=rms,
                sha256=sha(out),wav_sha256=sha(wav),video_unchanged=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=Path('model'))
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--probe',action='store_true')
    group.add_argument('--run',type=Path)
    args=p.parse_args()
    t=time.monotonic()
    if args.prepare:
        weights(args.model,True)
        print('EAR and stats verified')
    elif args.probe:
        x=decode(args.model)
        print('EAR synthetic shape test',x.shape,RATE,'Hz',round(time.monotonic()-t,2),'s')
    else:
        x=decode(args.model,args.run)
        decoded=time.monotonic()-t
        report=mux(args.run,x)
        report.update(load_verify_decode_s=decoded,total_s=time.monotonic()-t)
        (args.run/'audio.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report))
