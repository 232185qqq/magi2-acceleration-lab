"""Optional local microbenchmark of conversions only. No attention matmul or video."""
import argparse
import json
import statistics
import time
import torch
from qmix_attn import output
from qfrost import Plan
from dense_staging import pack_into,write_mixed,write_gate


def measure(base,trial,check,device,rounds):
    def sync():
        if device.type=='cuda':
            torch.cuda.synchronize(device)
    elapsed=[[],[]]
    refs=base()
    actual=trial()
    sync()
    check(refs,actual)
    del refs,actual
    for i in range(rounds):
        for k in ((i%2),1-(i%2)):
            sync()
            start=time.perf_counter()
            value=(base,trial)[k]()
            sync()
            elapsed[k].append(1000*(time.perf_counter()-start))
            del value
    a,b=map(statistics.median,elapsed)
    return dict(standard_ms=round(a,3),candidate_ms=round(b,3),ratio=round(a/b,3),same_bytes=True)


def same(a,b):
    if isinstance(a,tuple):
        for x,y in zip(a,b,strict=True):
            same(x,y)
        return
    if a.shape!=b.shape or a.dtype!=b.dtype or a.stride()!=b.stride() or not torch.equal(
           a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)):
        raise RuntimeError('Changed tensor bytes or layout')


def bench(device,rows,rounds):
    if device.type=='cuda' and torch.cuda.mem_get_info(device)[0] < (20<<30):
        raise RuntimeError('Use only an isolated idle GPU with at least 20 GiB free')
    torch.set_num_threads(2)
    with torch.inference_mode():
        rng=torch.Generator(device=device).manual_seed(719)
        def rnd(shape,dtype):
            return torch.randn(*shape,dtype=dtype,device=device,generator=rng)
        full=rnd((1,rows+1,64,128),torch.bfloat16)
        x=full[:,:rows].transpose(1,2)
        lse=rnd((1,64,rows),torch.float32)
        sink=torch.linspace(-10,12,64,device=device)
        gate=(lse-sink.view(1,-1,1)).sigmoid()
        def dense():
            z=torch.empty_like(full)
            for i in range(0,rows,4096):
                part=x[:,:,i:i+4096].float()*gate[:,:,i:i+4096,None]
                z[:,i:i+part.size(2)].copy_(part.transpose(1,2))
            z[:,rows:].zero_()
            return z
        result=dict(device=str(device),torch=str(torch.__version__),tokens=rows,rounds=rounds,
                    includes_attention_matmul=False,attention_heads=64,head_size=128)
        for name,base,other in [
             ('bf16_write',dense,lambda:write_gate(full,x,gate,rows)),
             ('mixed_write',lambda:output(full,x,lse,sink,rows),lambda:write_mixed(full,x,lse,sink,rows)),
             ('query_pack',lambda:Plan.pack(x),lambda:pack_into(x))]:
            result[name]=measure(base,other,same,device,rounds)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokens',type=int,default=4097)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    opts=p.parse_args()
    if not 1<=opts.tokens<=(16384 if opts.device=='cpu' else 240000) or not 3<=opts.rounds<=32:
        p.error('Invalid size or run count')
    print(json.dumps(bench(torch.device(opts.device),opts.tokens,opts.rounds),indent=2))
