"""Two image references, 7.52 or 10 seconds at 720p25. Plan-only by default.

Launch from lab/. The child process releases its video model before EAR
decoding, so a WAV or mux failure does not require repeating generation.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import uuid
import replay


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompt', type=Path)
    p.add_argument('character', type=Path)
    p.add_argument('scene', type=Path)
    p.add_argument('--seed', type=int)
    p.add_argument('--frames', type=int, choices=(188,250), default=250)
    p.add_argument('--cache-mib',type=int,choices=[128,256,384,512,640,768],default=128)
    p.add_argument('--elastic-cache',action='store_true',
                   help='Grow by appending verified segments. Requires --hybrid.')
    p.add_argument('--attention-mode',choices=['standard','write','ahead','both'],
                   default='standard',help='Optional dense attention plumbing, no sparsity')
    p.add_argument('--minutes',type=int,default=120)
    p.add_argument('--hybrid', action='store_true')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--direct-layout', action='store_true', help='Skip intermediate expert placement')
    p.add_argument('--child',help=argparse.SUPPRESS)
    p.add_argument('--paired-io', action='store_true', help='Pair streamed experts in hybrid V3 mode')
    args=p.parse_args()
    if args.paired_io and not (args.direct_layout and args.hybrid):
        p.error('--paired-io requires --direct-layout and --hybrid')
    if args.elastic_cache and not args.hybrid:
        p.error('--elastic-cache requires --hybrid')
    if args.cache_mib>512 and not args.elastic_cache:
        p.error('Above 512 MiB requires --elastic-cache')
    seed=args.seed if args.seed is not None else 1+secrets.randbelow(2**31-2)
    if not 0<seed<2147483647 or not 1<=args.minutes<1440:
        p.error('Invalid seed or time budget')
    if not args.prompt.read_text(encoding='utf-8').strip():
        p.error('Empty prompt')
    refs=[args.character,args.scene]
    for path in refs:
        with path.open('rb') as f:
            if f.read(8)!=b'\x89PNG\r\n\x1a\n':
                p.error('Use a PNG reference image')
    template=next(r for r in replay.read(replay.ROOT/'experiments/runs.json') if r['label']=='q07-low8')
    job=dict(template['parameters'],seed=seed,label='q-av8')
    job['cache_mib']=args.cache_mib
    job['elastic_cache']=args.elastic_cache
    job['attention_mode']=args.attention_mode
    job['output_frames']=args.frames
    if (job['steps'],job['version'],job['strength'])!=(8,3,.65):
        raise ValueError('Unexpected base configuration')
    if not args.execute:
        print(json.dumps(dict(seed=seed,steps=8,version=3,strength=.65,frames=args.frames,
            fps=25,refs=2,attention_mode=args.attention_mode,cache_mib=args.cache_mib,elastic_cache=args.elastic_cache,audio='EAR 44.1 kHz stereo',output='wan-av.mp4',direct_layout=args.direct_layout,paired_io=args.paired_io,mode='plan')))
        return
    if not __debug__ or not Path('MAGI-2-INT4.json').is_file():
        raise RuntimeError('Run in lab/ with assertions enabled')
    os.umask(0o077)
    if args.child:
        if args.seed is None:
            raise ValueError('Need parent seed')
        run=uuid.UUID(hex=args.child)
        if (Path('single_v2')/run.hex).exists():
            raise FileExistsError('Existing job')
        replay.plan=lambda case:(5,args.prompt,refs,[job])
        replay.uuid4=lambda: run
        sys.argv=['replay.py','q07-low8','--execute','--minutes',str(args.minutes)]
        if args.hybrid:
            sys.argv.append('--hybrid')
        # CUDA events on the current stream measure the full attention call
        # (including the precision guard). Do not synchronize inside the model.
        if args.direct_layout:
            sys.argv.append('--direct-layout')
        if args.paired_io:
            sys.argv.append('--paired-io')
        import torch
        import qmix_attn
        calls=[]
        original=qmix_attn.attn

        def timed(*inputs,**kw):
            start=torch.cuda.Event(enable_timing=True)
            stop=torch.cuda.Event(enable_timing=True)
            start.record()
            result=original(*inputs,**kw)
            stop.record()
            calls.append((start,stop))
            return result

        qmix_attn.attn=timed
        try:
            replay.main()
        finally:
            qmix_attn.attn=original
            if calls:
                torch.cuda.synchronize()
                times=[round(a.elapsed_time(b),4) for a,b in calls]
                dst=Path('single_v2')/run.hex/job['label']
                if dst.is_dir():
                    (dst/'attention.json').write_text(json.dumps(dict(
                        calls_ms=times, seconds=sum(times)/1000,
                        per_step_s=[sum(times[i:i+40])/1000 for i in range(0,len(times),40)]
                    ),indent=2))
        return
    from native_av import weights
    weights(Path('model'))
    run=uuid.uuid4().hex
    folder=Path('single_v2')/run/job['label']
    start=time.monotonic()
    print('Output',folder,'seed',seed,flush=True)
    cmd=[sys.executable,'-Bu',__file__,str(args.prompt),str(args.character),str(args.scene),
         '--execute','--seed',str(seed),'--minutes',str(args.minutes),'--child',run]
    if args.hybrid:
        cmd.append('--hybrid')
    if args.direct_layout:
        cmd.append('--direct-layout')
    if args.paired_io:
        cmd.append('--paired-io')
    if args.elastic_cache:
        cmd.append('--elastic-cache')
    cmd.extend(['--cache-mib',str(args.cache_mib),'--frames',str(args.frames)])
    cmd.extend(['--attention-mode',args.attention_mode])
    env=os.environ.copy()
    if args.attention_mode in ('ahead','both'):
        # Never mutate the launching shell or toggle an environment flag from a worker.
        env['CUDNN_FRONTEND_ENABLE_FROST_ENGINES']='1'
    subprocess.run(cmd,check=True,env=env)
    video=time.monotonic()-start
    subprocess.run([sys.executable,'-Bu','native_av.py','--run',str(folder)],check=True)
    total=time.monotonic()-start
    receipt=dict(seed=seed,video_process_s=video,audio_process_s=total-video,
                 full_wall_s=total,minutes_per_output_second=total*25/(60*args.frames))
    (folder/'av-wall.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(receipt)


if __name__=='__main__':
    main()
