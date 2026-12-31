from qsplit_guard import record,resume
from types import SimpleNamespace
import copy

def fixture():
    rows=[]
    for step in range(1,7):
        n=0 if step==1 else 35
        rows.append(dict(step=step,accepted=n,bf16=40-n,checked=n+(step==2),rejected=[16] if step==2 else []))
    source=dict(model=3,eligible_steps=[1,2,3,4,5,6],mix_stats=rows,
                guard_src='abc',guard_tol=.075,attention_backend='mixfp8',
                checkpoint=dict(inputs='ab',evaluations=6))
    record(source,6)
    source['mix_stats'].append(dict(step=7,accepted=36,bf16=4,checked=36,rejected=[]))
    state=SimpleNamespace(i=0,j=-1,blocked=set(),rows=[])
    target=dict(model=3,eligible_steps=[1,2,3,4,5],mix_stats=state.rows,
                guard_src='abc',guard_tol=.075,attention_backend='mixfp8',prefix_digest='ab')
    return state,target,source

if __name__=='__main__':
    state,h,old=fixture()
    resume(state,h,old,6)
    assert state.j==5 and state.i==40 and state.blocked=={16} and len(state.rows)==6
    assert old['mix_stats'][:6]==state.rows
    for test in range(8):
        state,h,old=fixture()
        if test==0:h['guard_tol']=.08
        if test==1:h['eligible_steps']=[1,2,4,5]
        if test==2:h['eligible_steps']=[1,2,3,4,5,6]
        if test==3:h['guard_src']='x'
        if test==4:old['mix_stats'][0]['accepted']=1
        if test==5:old['checkpoint']['evaluations']=4
        if test==6:h['prefix_digest']='different'
        if test==7:old['mix_stats'][5]['fallback']='test'
        try:resume(state,h,old,6)
        except AssertionError:continue
        raise AssertionError(test)
    print('verified precision resume and 8 mismatch refusals')
