"""No-device checks for trace arithmetic, incomplete runs and absent probes."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from attention_trace import profile


def test():
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        def save(name,data):
            (path/name).write_text(json.dumps(data),encoding='utf8')
        calls=[1000.]*320
        calls[0]=5000.
        calls[42]=9000.
        steps=[dict(accepted=0,bf16=40,probe_ms=0.,rejected=[]) for _ in range(8)]
        steps[1].update(accepted=35,bf16=5,probe_ms=450.)
        h=dict(steps=8,rows=[dict(seconds=60.)]*8,mix_stats=steps,
               frames=188,fps=25,seed=7,eligible_steps=[1,2,3])
        save('attention.json',dict(calls_ms=calls,seconds=332.))
        save('timing.json',h)
        save('av-wall.json',dict(full_wall_s=600.,seed=7))
        s=profile(path)
        assert s['outlier_estimates']==dict(first_bf16_excess_s=4.,first_fp8_excess_s=8.)
        assert s['attention_s']==332. and s['sampling_s']==480.
        assert s['time_budget_met'] is False and s['safety_probes_s']==.45
        assert s['sample_s_without_attention_if_other_costs_fixed']==148.
        assert s['wall_s_at_double_attention_speed_if_other_costs_fixed']==434.
        steps[1]['rejected']=[2]
        save('timing.json',h)
        assert 'first_fp8_excess_s' not in profile(path)['outlier_estimates']
        for c in (calls[:-1],calls+[1],[float('nan')]+calls[1:],[0]*320):
            save('attention.json',dict(calls_ms=c,seconds=332.))
            try:profile(path)
            except ValueError:pass
            else:raise AssertionError('bad events accepted')
    print('Attention trace: full run, spikes, fallback, timing mismatch and incomplete data checks OK')


if __name__=='__main__':
    test()
