"""Offline sampling cost and verified cache-use report. No media is loaded.

Accept a local run directory containing timing.json. Optional attention.json
and av-wall.json provide distinct, non-additive timing and end-to-end scope.
"""
import argparse
import json
import math
from pathlib import Path


def seconds(value):
    if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
        raise ValueError('invalid duration')
    return value


def cache_use(step, records):
    # The first two slots do local reads. For the next eight slots timing
    # distinguishes attempted reads, successful reuse and full-local recovery.
    if len(records)!=10:
        return dict(step=step, verified_mib=None, full_512=False, full_768=False)
    verified=[]
    for record in records[2:]:
        n=record.get('cache_MiB',0)
        if type(n)!=int or not 0<=n<=768:
            raise ValueError('invalid cache extent')
        trusted=(record.get('online') and record.get('hash_ok') is True
                 and not record.get('recovered'))
        verified.append(n if trusted else 0)
    return dict(step=step, verified_mib=sum(verified), per_layer_mib=verified,
                full_512=min(verified)>=512, full_768=min(verified)>=768)


def summarize(data, attn=None, wall=None):
    frames,fps,steps=data['frames'],data['fps'],data['steps']
    if frames not in (188,250) or fps!=25 or steps!=8:
        raise ValueError('Expected a 25 fps eight-step run, 188 or 250 frames')
    rows=data['rows']
    if len(rows)>steps:
        raise ValueError('invalid step count')
    duration=frames/fps
    goal=duration*60
    costs=[seconds(r['seconds']) for r in rows]
    waits=[seconds(r['wait']) for r in rows]
    if any(y>x for x,y in zip(costs,waits)):
        raise ValueError('wait is longer than the step')
    observations=[cache_use(i,r.get('hybrid',[])) for i,r in enumerate(rows,1)]
    total=sum(costs)
    blocked=sum(waits)
    bank=data.get('bank',{})
    info=dict(steps_completed=len(costs),complete=len(costs)==steps,output_s=duration,
              target_s=round(goal,3),sampling_s=round(total,3),observed_wait_s=round(blocked,3),
              sample_minus_observed_wait_s=round(total-blocked,3),
              target_exceeded_by_sampling=total>goal,
              requested_mib=bank.get('requested_MiB'),bank_mib=bank.get('chunk_MiB'),
              cache_history=bank.get('history',[]),
              verified_cache_mib=[o['verified_mib'] for o in observations],
              full_512_steps=[o['step'] for o in observations if o['full_512']],
              full_768_steps=[o['step'] for o in observations if o['full_768']])
    if len(rows)==steps:
        info['sampling_minutes_per_output_s']=round(total/goal,4)
        info['sample_only_target_avg_step_s']=round(goal/steps,3)
        if attn:
            calls=attn['calls_ms']
            if len(calls)!=40*steps or abs(sum(map(seconds,calls))/1000-seconds(attn['seconds']))>.01:
                raise ValueError('incomplete or inconsistent attention events')
            info['attention_cuda_s']=round(attn['seconds'],3)
            info['attention_note']='Overlaps other measurements. Do not add to step wall time.'
        if wall:
            elapsed=seconds(wall['full_wall_s'])
            if elapsed<total or wall['seed']!=data['seed']:
                raise ValueError('wall time does not match sampler')
            rest=elapsed-total
            info.update(wall_s=round(elapsed,3),minutes_per_output_s=round(elapsed/goal,4),
                        outside_sampling_s=round(rest,3),target_met=elapsed<=goal,
                        target_step_s_if_other_costs_fixed=round((goal-rest)/steps,3) if goal>rest else None)
    return info


def from_dir(d):
    def read(name):
        return json.loads((d/name).read_text('utf-8-sig'))
    return summarize(read('timing.json'),
                     read('attention.json') if (d/'attention.json').is_file() else None,
                     read('av-wall.json') if (d/'av-wall.json').is_file() else None)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    print(json.dumps(from_dir(parser.parse_args().run),indent=2))
