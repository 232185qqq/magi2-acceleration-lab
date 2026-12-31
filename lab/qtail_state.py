"""Cache one shared Euler evaluation, not a still image or endpoint constraint.
The state before the step and the output velocity are stored together, allowing
time points AFTER that evaluation to change. Only exactly matching prefixes load.
"""
import hashlib, json, re
from pathlib import Path
from safetensors.torch import load_file,save_file
import torch

def clock_digest(h,n):
    assert 1<=n<h['steps']
    fields=('seed','account','model','bf16','grid','condition_hash','prompt_hash','input_refs','attention_backend','fps')
    d={k:h[k] for k in fields}
    for k in ('schedule','timecodes','scales'):
        assert len(h[k])>=n
        d[k]=h[k][:n]
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()

def sig(p):
    with p.open('rb',buffering=0) as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def snapshot(c,out,folder,h,n):
    assert not folder.is_symlink()
    p=folder/'common.safetensors'
    assert not p.exists()
    body={'video':c.video, 'audio':c.audio,
          'dv':out[:c.v,:48].T.reshape_as(c.video),
          'da':out[c.pos:c.pos+c.al]}
    payload={k:x.detach().cpu().contiguous() for k,x in body.items()}
    fp=clock_digest(h,n)
    tmp=p.with_suffix('.writing')
    save_file(payload,str(tmp),metadata={'inputs':fp,'n':str(n)})
    tmp.replace(p)
    h['checkpoint']=dict(evaluations=n,inputs=fp,file=sig(p))
def load(c,folder,h,parent):
    assert re.fullmatch(r'q[0-9a-z-]{2,34}',parent)
    assert parent!=folder.name
    src=folder.parent/parent
    state=src/'common.safetensors'
    assert state.is_file() and not state.is_symlink() and not src.is_symlink()
    src_h=json.loads((src/'timing.json').read_text())
    meta=src_h['checkpoint']
    n=meta['evaluations']
    assert n<len(src_h['rows']) and n<h['steps'] and not src_h.get('stopped_after_two')
    assert 2<=n<=8
    assert clock_digest(src_h,n)==meta['inputs']==clock_digest(h,n)
    assert sig(state)==meta['file']
    cache=load_file(str(state),device='cpu')
    assert set(cache)=={'video','audio','dv','da'}
    assert c.video.shape==cache['video'].shape==cache['dv'].shape
    assert c.audio.shape==cache['audio'].shape==cache['da'].shape
    for k,x in cache.items():
        assert x.dtype in (torch.float32,torch.bfloat16,torch.float16) and torch.isfinite(x).all()
    sch=c.sch
    def to(k):return cache[k].to(c.video.device)
    c.video,c.audio=sch.step(n-1,to('video'),to('audio'),to('dv'),to('da'),
        dt_v=(sch.video[n-1]-sch.video[n]).to(c.video.device),
        dt_a=(sch.audio[n-1]-sch.audio[n]).to(c.video.device))
    h['rows']=src_h['rows'][:n]
    h.update(parent=parent,reused=n,inherited_seconds=sum(x['seconds'] for x in h['rows']),prefix_digest=meta['inputs'])
    h['passed2']=True
    return n
def schedule(c,indices,shift,steps,dim,embed):
    if not indices:return
    assert indices[0]==0 and indices[-1]==16 and len(indices)==steps+1
    assert all(b-a>=.125 for a,b in zip(indices,indices[1:]))
    values=(16.-torch.tensor(indices,dtype=torch.float32))/16.
    def shifted(f):
        return f*values/(1+(f-1)*values)
    c.sch.video=shifted(shift)
    c.sch.audio=shifted(3.)
    t=torch.stack([c.sch.video[:-1],c.sch.audio[:-1],torch.zeros(steps)],1).to(c.video.device)
    c.features=embed(dim,t*1000)
def align(engine,n):
    # The prefetch uses two buffers and a fixed even number of streamed blocks.
    if n:
        assert len(engine.ids)%2==0 and set(engine.pending)=={(0,0),(0,1)}
        engine.pending={(n,k):f for (_,k),f in engine.pending.items()}
