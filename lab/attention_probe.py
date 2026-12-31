"""Optional microbenchmark on synthetic 720p-like sequences. No model or media.

Run on an idle supported GPU, in isolation. This is a kernel experiment,
not an assertion about generated images, speech quality or end-to-end time.
"""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

def protected_range(n, video_tokens):
    if not (0 < video_tokens < n and n >= 16384):
        raise ValueError("Invalid joint sequence")
    first_video = 64 * ((n - video_tokens + 1 + 63) // 64)
    if first_video + 256 >= n:
        raise ValueError("Insufficient video tokens")
    return first_video

def run():
    import torch
    import comfy_kitchen as ck
    import cudnn
    from qfrost import Plan
    from qmix_attn import output
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens',type=int,choices=[177753,235825],default=177753)
    parser.add_argument('--report',type=Path,required=True)
    args = parser.parse_args()
    assert not args.report.exists()
    torch.set_grad_enabled(False)
    torch.manual_seed(1978)
    torch.set_num_threads(2)
    if torch.cuda.mem_get_info()[0] < 24*(1<<30):
        raise RuntimeError('Use an idle device with 24 GiB free or more')
    n=args.tokens
    video_tokens={177753:172800,235825:226800}[n]
    device='cuda'
    prefix=protected_range(n,video_tokens)
    # Our runtime stores video first and then reference, audio and text rows.
    # Put every non-video row before the key regrouping boundary.
    order=torch.cat((torch.arange(video_tokens,n,device=device),torch.arange(video_tokens,device=device)))
    mask=[0,prefix//64]
    # Artificially correlated K/V rows exercise spatial locality. Synthetic
    # errors should not be interpreted as an accuracy proxy for live layers.
    def tokens(heads):
        src=torch.randn(1,(n+7)//8,heads,128,dtype=torch.bfloat16,device=device)
        x=src.repeat_interleave(8,dim=1)[:,:n].contiguous()
        x.add_(torch.randn_like(x),alpha=0.12)
        return x
    full=tokens(64)
    q,k,v=full.transpose(1,2),tokens(8).transpose(1,2),tokens(8).transpose(1,2)
    sink=torch.linspace(-1,1,64,device=device)
    idx=torch.linspace(0,n-1,192,device=device,dtype=torch.long)
    def timed(f):
        y=f()
        torch.cuda.synchronize()
        del y
        timings=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            st=time.monotonic()
            y=f()
            torch.cuda.synchronize()
            timings.append(round(time.monotonic()-st,5))
            if i<2:del y
        part=y.index_select(1,idx).float()
        finite=torch.isfinite(part).all().item()
        if not finite:raise ValueError('Non-finite sample')
        return part,dict(seconds=timings,median=statistics.median(timings),
                          peak_gib=round(torch.cuda.max_memory_allocated()/2**30,3))
    def exact():
        y,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention.default(q,k,v,None,True,0.,False)
        if lse.ndim==4 and lse.size(-1)==1:
            lse=lse.squeeze(-1)
        return output(full,y,lse[:,:,:n],sink,n)
    book={'tokens':n,'video':video_tokens,'prefix':prefix,'device':torch.cuda.get_device_name(),
          'synthetic':True,'torch':str(torch.__version__)}
    def report(name,data,part):
        data['sample_error']=round(float((part-ref).norm()/ref.norm()),6)
        book[name]=data
        args.report.write_text(json.dumps(book,indent=2),encoding='utf8')
        print(name,data,flush=True)
    ref,base=timed(exact)
    report('dense_bf16',base,ref)
    handle=cudnn.create_handle()
    try:
        fp=Plan(q,k,v,True,handle)
        def fp8():
            y,lse=fp(q,k,v)
            return output(full,y,lse,sink,n)
        sample,b=timed(fp8)
        report('dense_fp8',b,sample)
        del fp
    finally:
        cudnn.destroy_handle(handle)
    # An extra zero row models an approximate unit sink only in this probe.
    # GQA expansion is restricted to one KV head at a time.
    def sparse(keep):
        result=torch.empty_like(full)
        def arrange(t):
            x=t.transpose(1,2).index_select(1,order)
            return torch.nn.functional.pad(x,(0,0,0,0,1,0)).contiguous()
        for h in range(8):
            keys=k[:,h:h+1].expand(-1,8,-1,-1)
            values=v[:,h:h+1].expand(-1,8,-1,-1)
            qry=q[:,h*8:(h+1)*8]
            y=ck.sol_attn(arrange(qry),arrange(keys),arrange(values),topk_ratio=keep,
                          sink_blocks=mask,sink_q=mask,key_order_from=prefix)
            result[:,:,h*8:(h+1)*8].index_copy_(1,order,y[:,1:])
            del y
        return result
    for keep in (.4,.3):
        y,stats=timed(lambda:sparse(keep))
        report(f'spark_{int(keep*100)}',stats,y)

if __name__=='__main__':
    os.environ['CUDNN_FRONTEND_ENABLE_FROST_ENGINES']='1'
    run()
