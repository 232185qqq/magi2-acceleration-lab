"""V41 trial. Same conditions as R07 low8, tapered DMD2 and a protected finish.

This is an experimental sampling schedule. It does not apply qclear.py.
Run from lab/ with an already prepared local model, as for replay.py.
"""
import replay


def trial(base):
    if base != 'q07-low8':
        raise ValueError('Expected q07-low8')
    profile, prompt, refs, jobs = original_plan(base)
    assert len(jobs) == 1 and jobs[0]['version'] == 3
    cfg = dict(jobs[0], label='q10-clear8',
               scales=[.65, .65, .65, .65, .65, .52, .32, .12],
               mix_steps=[1,2,3,4,5], threshold=.075)
    return profile, prompt, refs, [cfg]


original_plan = replay.plan
if __name__ == '__main__':
    replay.plan = trial
    replay.main()
