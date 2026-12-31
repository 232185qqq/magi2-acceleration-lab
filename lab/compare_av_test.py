"""No cloud or GPU. Regression tests for the same-content comparison gate."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import compare_av as q

base={k:k for k in q.CONDITIONS}
base.update(frames=188,fps=25,joint_state={'audio':'a','video':'b'})
def result(media=('v','a','w'),**updates):
    return (dict(base,**updates),dict(wall_s=450.,sampling_s=320.),media)
def check(case):
    with patch.object(q,'load',side_effect=[result(),case]):
        return q.compare('original','paired')
assert check(result())['target_met']
for key in q.CONDITIONS:
    try:
        check(result(**{key:'mismatch'}))
    except ValueError:pass
    else:raise AssertionError(key)
for item in [result(('changed','a','w')),result(('v','changed','w')),
             result(('v','a','changed')),result(joint_state={'audio':'a','video':'different'})]:
    r=check(item)
    assert not all(r['identical'].values()) and 'total_speedup' not in r
print('Matched conditions, video and audio drift, and latent mismatch checks OK')
