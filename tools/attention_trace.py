"""Read completed A/V timing receipts offline. No prompts, IDs or media in the report."""
import argparse
import json
import math
import statistics
from pathlib import Path


def profile(folder):
    def read(name):
        return json.loads((folder/name).read_text(encoding='utf8'))
    events=read('attention.json')
    t=read('timing.json')
    wall=read('av-wall.json')
    times=events['calls_ms']
    if (t['steps']!=8 or len(t['rows'])!=8 or len(times)!=320 or len(t['mix_stats'])!=8
        or t['fps']!=25 or t['frames'] not in (188,250) or t['seed']!=wall['seed']):
        raise ValueError('Need matching eight-step MAGI-2 receipts')
    if (not all(math.isfinite(v) and v>=0 for v in times)
            or abs(sum(times)*.001-events['seconds'])>.01):
        raise ValueError('Incomplete attention telemetry')
    sampling=sum(row['seconds'] for row in t['rows'])
    attn=sum(times)/1000
    elapsed=wall['full_wall_s']
    target=t['frames']/t['fps']*60
    if not 0<attn<=sampling<=elapsed or not math.isfinite(elapsed):
        raise ValueError('Invalid timing scopes')
    detail=[]
    for i in range(8):
        group=times[i*40:(i+1)*40]
        guard=t['mix_stats'][i]
        if guard['accepted']+guard['bf16']!=40:
            raise ValueError('Missing precision decisions')
        detail.append(dict(step=i+1,step_s=round(t['rows'][i]['seconds'],3),
            attention_s=round(sum(group)*.001,3),
            median_call_ms=round(statistics.median(group),2),
            slowest_layer_zero_based=group.index(max(group)),slowest_ms=round(max(group),2),
            fp8=guard['accepted'],bf16=guard['bf16'],probe_ms=round(guard['probe_ms'],2)))
    # Same step, comparable steady calls. Exclude boundary layers and rejected trials.
    def excess(step,layer,indices):
        first=times[40*step+layer]
        typical=statistics.median(times[40*step+i] for i in indices)
        return round(max(0,first-typical)*.001,3)
    hints={}
    if t['mix_stats'][0]['accepted']==0:
        hints['first_bf16_excess_s']=excess(0,0,range(1,40))
    mix=t['mix_stats'][1]
    if ((t.get('eligible_steps') or [None])[0]==1 and mix['accepted']>18
        and 2 not in mix['rejected'] and not mix.get('fallback')):
        hints['first_fp8_excess_s']=excess(1,2,[i for i in range(3,38) if i not in mix['rejected']])
    return dict(mode=t.get('attention_mode','standard'),frames=t['frames'],
        wall_s=round(elapsed,3),sampling_s=round(sampling,3),attention_s=round(attn,3),
        share_pct=round(100*attn/sampling,2),safety_probes_s=round(sum(r['probe_ms'] for r in t['mix_stats'])/1000,3),
        outlier_estimates=hints,plan=t.get('attention_build',{}),
        target_s=round(target,2),sample_s_without_attention_if_other_costs_fixed=round(sampling-attn,3),
        wall_s_at_double_attention_speed_if_other_costs_fixed=round(elapsed-attn/2,3),
        time_budget_met=elapsed<=target,steps=detail,
        note='Events can include launch stalls and overlap I/O. Excess times are not measured compilation or verified savings.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    print(json.dumps(profile(parser.parse_args().folder),indent=2))
