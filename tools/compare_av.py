"""Compare two local finished A/V runs. Never upload media or print input text."""
import argparse
import hashlib
import json
import math
import re
import subprocess as sp
from fractions import Fraction
from pathlib import Path

CONDITIONS=('model','seed','frames','fps','grid','steps','schedule','timecodes',
            'scales','shift','refs','prompt_hash','input_refs','condition_hash',
            'attention_backend','guard_tol','guard_src','eligible_steps','bf16')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def decoded(p, kind):
    fmt={'video':['-map','0:v:0','-c:v','rawvideo','-pix_fmt','yuv420p'],
         'audio':['-map','0:a:0','-c:a','pcm_f32le']}[kind]
    return sp.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-threads','1',
                            '-i',str(p),*fmt,'-threads','1','-f','hash','-hash','sha256','-'],
                           text=True).strip()


def load(path):
    def read(name):
        return json.loads((path/name).read_text(encoding='utf8'))
    timing, audio, wall = read('timing.json'),read('audio.json'),read('av-wall.json')
    video=path/'wan-av.mp4'
    wav=path/'native.wav'
    if sha(video)!=audio['sha256'] or sha(wav)!=audio['wav_sha256']:
        raise ValueError('Local files differ from the export receipt')
    if (not timing['wan'] or len(timing['rows'])!=8 or timing['steps']!=8
            or timing.get('reused',0) or wall['seed']!=timing['seed']
            or not audio['video_unchanged'] or not 0<audio['aac_rms']<float('inf')):
        raise ValueError('Expected a complete eight-step run with audio')
    for key in ('video','audio'):
        if not re.fullmatch('[0-9a-f]{64}',timing['joint_state'][key]):
            raise ValueError('Missing latent digest')
    tracks=json.loads(sp.check_output(['ffprobe','-v','error','-count_frames',
            '-show_streams','-of','json',str(video)]))['streams']
    v,a=tracks
    frames=timing['frames']
    duration=frames/timing['fps']
    if ((v['codec_type'],v['width'],v['height'],int(v['nb_read_frames']))!=('video',1280,720,frames)
            or frames not in (188,250) or timing['fps']!=25 or Fraction(v['avg_frame_rate'])!=25
            or a['codec_type']!='audio' or int(a['sample_rate'])!=44100 or a['channels']!=2
            or any(abs(float(t['duration'])-duration)>.04 or abs(float(t['start_time']))>.04 for t in tracks)):
        raise ValueError('Unexpected format, frame count, duration or A/V offset')
    sample=sum(r['seconds'] for r in timing['rows'])
    wait=sum(r['wait'] for r in timing['rows'])
    total=wall['full_wall_s']
    if not (math.isfinite(total) and 0<=wait<=sample<=total and sample>0):
        raise ValueError('Inconsistent timing')
    return timing, dict(sampling_s=round(sample,3), loader_wait_s=round(wait,3),
                        wall_s=round(total,3),minutes_per_video_second=round(total/(duration*60),3),
                        paired=timing.get('paired_io',False),cache_mib=timing['bank']['chunk_MiB']), (
                        decoded(video,'video'),decoded(video,'audio'),decoded(wav,'audio'))


def compare(a,b):
    ta,sa,ha=load(a)
    tb,sb,hb=load(b)
    different=[key for key in CONDITIONS if key not in ta or key not in tb or ta[key]!=tb[key]]
    if different:
        raise ValueError('Unmatched conditions: '+', '.join(different))
    equal={k:x==y for k,x,y in zip(('frames','aac','waveform'),ha,hb,strict=True)}
    equal['latents']=ta['joint_state']==tb['joint_state']
    report=dict(baseline=sa,candidate=sb,identical=equal)
    if all(equal.values()):
        report.update(sampling_speedup=round(sa['sampling_s']/sb['sampling_s'],4),
                      total_speedup=round(sa['wall_s']/sb['wall_s'],4),
                      target_met=sb['wall_s']<=60*tb['frames']/tb['fps'])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    args=parser.parse_args()
    if args.baseline.samefile(args.candidate):
        parser.error('Supply two different run folders')
    report=compare(args.baseline,args.candidate)
    print(json.dumps(report,indent=2))
    if not all(report['identical'].values()):
        raise SystemExit(2)
