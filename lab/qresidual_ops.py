"""Extra decode only. Never call this path during ongoing inference."""
from qphase_ops import *
from qphase_ops import perform as original


def perform(w,data):
    if data.get('op')!='predict' or data.get('confirm')!='qresidual':
        return original(w,data)
    import json,hashlib,time,re,shutil
    from qtail_state import sig,clock_digest
    from qresidual import correct
    from quality720 import full_decode,clean
    from safetensors.torch import load_file
    import torch
    start=time.monotonic()
    assert w.A==5 and time.time()+170<data['deadline']<=(time.time()+86400)
    assert re.fullmatch('[0-9a-f]{32}',data['id'])
    assert re.fullmatch('q[0-9a-z-]{2,34}',data['label'])
    d=w.R/data['id']/data['label']
    assert d.is_dir() and not d.is_symlink() and not d.parent.is_symlink()
    assert shutil.disk_usage(d).free>3*2**30 and w.avail()>8
    src=d/'timing.json'
    ckpt=d/'common.safetensors'
    last=d/'final.safetensors'
    film=d/'wan.mp4'
    new=d/'residual.mp4'
    note=d/'residual.json'
    for p in (src,ckpt,last,film):
        assert p.is_file() and not p.is_symlink()
    for p in (new,new.with_suffix('.tmp.mp4'),note):
        assert not p.exists() and not p.is_symlink()
    log=json.loads(src.read_text())
    assert sig(src)==data['receipt'] and sig(film)==data['source_sha']
    assert log['wan'] and log['steps']==len(log['rows'])==8 and log['account']==5
    assert log['refs']==2 and not log['reused'] and log['grid']==[63,45,80]
    assert log['model'] in (3,4) and log['fps']==25 and log['frames']==250
    assert log['seed']==data['seed'] and log['condition_hash']==data['condition']
    marker=log['checkpoint']
    assert marker['evaluations']==7 and marker['file']==sig(ckpt)
    assert marker['inputs']==clock_digest(log,7)
    assert len(log['schedule'])==9 and abs(log['schedule'][6]-.7)<1e-5
    assert abs(log['schedule'][7]-.5)<1e-5 and log['schedule'][8]==0.
    begin,end=data['transition']
    assert 60<begin<=end<205 and end-begin<=15
    with torch.no_grad():
        raw=load_file(str(last),device='cpu')['video']
        pack=load_file(str(ckpt),device='cpu')
        assert tuple(raw.shape)==(48,63,45,80) and raw.shape==pack['video'].shape==pack['dv'].shape
        x0=pack['video'].float()-pack['dv'].float()*log['schedule'][6]
        del pack
        assert .01<float((raw-x0).square().mean().sqrt())<.38
        altered,stats=correct(raw.float().numpy(),x0.numpy(),(begin+3)//4,(end+3)//4)
        assert stats['peak']>0 and stats['coverage']>.01
        del raw,x0
        clean()
        prep=time.monotonic()-start
        try:
            movie=torch.from_numpy(altered).to(w.device)
            size=full_decode(w,movie,new)
            del movie
        finally:
            clean()
        elapsed=time.monotonic()-start
    info=dict(**stats,source=data['source_sha'],parent=data['label'],receipt=data['receipt'],
              checkpoint=marker['file'],last=sig(last),output=sig(new),seconds=elapsed,
              correction_seconds=prep,decode_seconds=elapsed-prep,frames=250,bytes=size,
              old_decoder=log.get('wan_seconds',0.),transition=[begin,end])
    assert sig(ckpt)==marker['file'] and sig(src)==data['receipt'] and sig(film)==data['source_sha']
    w.atomic(note,info)
    return dict(parent=data['label'],seconds=elapsed,median=stats['median'],peak=stats['peak'])
