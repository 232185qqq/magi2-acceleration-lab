"""CPU-only regression cases for partial telemetry, cache hits and time scope."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from sampling_report import cache_use, summarize

def slots(n):
    return [{},{}]+[dict(cache_MiB=n,online=True,hash_ok=True,recovered=False) for _ in range(8)]

assert cache_use(1,[])['verified_mib'] is None
assert not cache_use(1,slots(0))['full_512']
assert cache_use(2,slots(128))['verified_mib']==1024
assert cache_use(3,slots(512))['full_512']
assert cache_use(4,slots(768))['full_768']
slots_bad=slots(512)
slots_bad[8]['recovered']=True
slots_bad[3]['hash_ok']=False
assert cache_use(5,slots_bad)['verified_mib']==3072
assert not cache_use(5,slots_bad)['full_512']
h=dict(frames=188,fps=25,steps=8,seed=5,bank=dict(requested_MiB=512,chunk_MiB=512),
       rows=[dict(seconds=150,wait=25,hybrid=slots(n)) for n in [0,128,128,512]])
s=summarize(h)
assert s['verified_cache_mib']==[0,1024,1024,4096] and s['full_512_steps']==[4]
assert 'target_met' not in s and s['target_exceeded_by_sampling']
h['rows']*=2
s=summarize(h,dict(calls_ms=[1000.]*320,seconds=320),dict(seed=5,full_wall_s=2000.))
assert not s['target_met'] and s['target_step_s_if_other_costs_fixed'] is None
assert s['sampling_s']==1200 and s['sample_minus_observed_wait_s']==1000
assert s['target_s']==451.2 and s['outside_sampling_s']==800
for bad in [dict(seed=6,full_wall_s=2000),dict(seed=5,full_wall_s=999)]:
    try:
        summarize(h,wall=bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Bad receipt accepted')
print('Sampling report: incomplete and recovered reads, per-layer hits and budget arithmetic OK')
