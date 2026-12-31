"""Check that a shared sample really is common to both attention schedules."""
import hashlib
import json

def signature(h,n):
    meta=dict(n=n,guard=h['guard_src'],tol=h['guard_tol'],prefix=h['checkpoint']['inputs'],
              active=[k for k in h['eligible_steps'] if k<n],probe=h['mix_stats'][:n])
    return hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()

def record(h,n):
    assert len(h['mix_stats'])==n and h['checkpoint']['evaluations']==n
    h['checkpoint']['precision']=signature(h,n)

def resume(state,h,old,n):
    assert state.j==-1 and state.i==0 and not state.rows and not state.blocked
    assert n==old['checkpoint']['evaluations'] and old['attention_backend']==h['attention_backend']=='mixfp8'
    assert old['guard_src']==h['guard_src'] and old['guard_tol']==h['guard_tol']
    assert signature(old,n)==old['checkpoint']['precision']
    active=lambda x:[k for k in x['eligible_steps'] if k<n]
    assert active(old)==active(h) and h['prefix_digest']==old['checkpoint']['inputs']
    assert old['model']==h['model']==3
    assert max(h['eligible_steps'])<n
    assert h['mix_stats'] is state.rows
    before=old['mix_stats'][:n]
    assert len(before)==n
    for i,r in enumerate(before):
        assert r['step']==i+1 and not r.get('fallback')
        assert r['accepted']+r['bf16']==40 and r['checked']>=r['accepted']
        state.blocked.update(r['rejected'])
    state.j=n-1
    state.i=40
    state.rows.extend(before)
    h['prior_precision']=old['checkpoint']['precision']
