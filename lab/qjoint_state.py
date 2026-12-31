"""One optional low-noise correction of this generation's own joint latents.

Keep the ordinary 8-step render intact. No visual input from a second clip,
no start- or end-frame constraints. The additional noise is fixed only within
each random pair, and independent of the initial noise.
"""
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file,save_file


def checksum(p):
    assert p.is_file() and not p.is_symlink()
    with p.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()


def record(folder,h,audio):
    """Run once, immediately after the normal final.safetensors has been saved."""
    v=folder/'final.safetensors'
    f=folder/'last-audio.safetensors'
    tmp=f.with_suffix('.writing')
    assert not (f.exists() or tmp.exists() or folder.is_symlink())
    assert audio.ndim==2 and audio.shape[-1]==64 and torch.isfinite(audio).all()
    assert len(h['rows'])==h['steps']==8 and h['account']==5
    save_file({'audio':audio.detach().contiguous().cpu()},str(tmp))
    tmp.replace(f)
    h['joint_state']={'video':checksum(v),'audio':checksum(f)}


def perturb(x,t,seed):
    assert x.dtype==torch.float32 and torch.isfinite(x).all()
    assert 0.<t<=.32
    rng=torch.Generator(device='cpu').manual_seed(seed)
    noise=torch.randn(x.shape,generator=rng,device='cpu',dtype=torch.float32).to(x.device)
    # Rectified flow uses a straight interpolation, not a variance-preserving
    # square-root noise schedule. Use the audio and visual clocks separately.
    return torch.lerp(x,noise,t)


def prepare(c,folder,h,data):
    parent=data['parent']
    assert data['refine_kind']=='joint-low-v1' and not data.get('save_at')
    assert re.fullmatch('q[0-9a-z-]{2,34}',parent) and parent!=folder.name
    prior=folder.parent/parent
    assert prior.exists() and not prior.is_symlink()
    t=prior/'timing.json'
    assert t.is_file() and not t.is_symlink()
    orig=json.loads(t.read_text())
    assert (orig['account'],orig['steps'],orig['refs'])==(5,8,2)
    assert orig['wan'] and len(orig['rows'])==8 and orig.get('passed2')
    assert orig['reused']==0 and h['steps']==9 and h['scales'][-1]==0.
    for k in ('seed','account','bf16','model','prompt_hash','input_refs','condition_hash',
              'fps','frames','grid','shift','refs'):
        assert orig[k]==h[k],k
    assert orig['scales']==h['scales'][:8]
    for k in ('schedule','timecodes'):
        assert all(abs(v-u)<1e-6 for v,u in zip(orig[k][:8],h[k][:8]))
        assert len(h[k])==10 and len(orig[k])==9 and h[k][-1]==orig[k][-1]==0.
    v,a=prior/'final.safetensors',prior/'last-audio.safetensors'
    assert orig['joint_state']=={'video':checksum(v),'audio':checksum(a)}
    def get(p,k,shape):
        pack=load_file(str(p),device='cpu')
        assert set(pack)=={k} and pack[k].shape==shape
        return pack[k].to(dtype=torch.float32,device=c.video.device).contiguous()
    pic=get(v,'video',c.video.shape)
    sound=get(a,'audio',c.audio.shape)
    sv,sa=map(float,(h['schedule'][8],h['timecodes'][8]))
    assert .12<=sv<.32 and .04<=sa<.17
    seed=1+int(data['refine_seed'])%2147483600
    assert seed!=h['seed'] and seed+1!=h['seed']
    c.video=perturb(pic,sv,seed)
    c.audio=perturb(sound,sa,seed+1)
    h['rows']=list(orig['rows'])
    h.update(parent=parent,reused=8,passed2=True,
             inherited_seconds=sum(row['seconds'] for row in h['rows']),
             inherited_peak=orig['peak_GiB'],prefix_digest=checksum(t))
    h['joint_pass']={'source':parent,'source_schedule':orig['schedule'],
                     'source_audio_schedule':orig['timecodes'],'source_state':orig['joint_state'],
                     'prefix_attention':orig['attention_backend'],'seed_video':seed,
                     'seed_audio':seed+1,'sigma_video':sv,'sigma_audio':sa,
                     'last_step_lora':False,'method':data['refine_kind']}
    return pic


def bound(video,base,stats,limit=.115):
    """Limit RMS change independently in each latent time plane."""
    assert video.ndim==4 and video.shape==base.shape and torch.isfinite(video).all()
    rms=lambda x:x.square().mean((0,2,3),keepdim=True).clamp_min(1e-12).sqrt()
    residual=video.float()-base
    scale=rms(base).clamp_min(.12)
    ratio=rms(residual)/scale
    gain=(limit/ratio).clamp(max=1.)
    update=residual*gain
    peak=float((rms(update)/scale).amax().item())
    assert peak<=limit+1e-4
    stats.update(peak_input=float(ratio.amax().item()),peak_output=peak,limit=limit,
                 min_gain=float(gain.amin().item()),n_limited=int((gain<.9999).sum().item()))
    return base+update
