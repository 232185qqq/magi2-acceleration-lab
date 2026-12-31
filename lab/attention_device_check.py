"""Standalone synthetic validation for a dedicated idle SM120 card. Plan only by default."""
import argparse
import json
import os
from pathlib import Path
import time


def run(n):
    import torch
    import cudnn
    from qfrost import Plan
    from qmix_attn import packed, output
    from dense_staging import Ahead, tensor_key, check_device, pack_into, write_mixed, write_gate
    if (torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,0)
            or torch.cuda.mem_get_info()[0]<93*(1<<30)):
        raise RuntimeError('A dedicated empty 96 GB SM120 GPU is required')
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    info=check_device()
    info.update(tokens=n,synthetic=True,plan={},full_output_check=False)
    rng=torch.Generator(device='cuda').manual_seed(83722)
    def bf16(heads):
        return torch.randn(1,n+7,heads,128,dtype=torch.bfloat16,device='cuda',generator=rng)
    full=bf16(64)
    q=full[:,:n].transpose(1,2)
    k,v=bf16(16)[:,:n].transpose(1,2).chunk(2,dim=1)
    sink=torch.linspace(-10,10,64,device='cuda')
    def equal(left,right):
        if left.shape!=right.shape or left.dtype!=right.dtype or not torch.equal(
                left.view(torch.uint8),right.view(torch.uint8)):
            raise RuntimeError('GPU byte comparison failed')
    def baseline():
        y,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention.default(q,k,v,None,True,0.,False)
        return y,lse.reshape(1,64,-1)[:,:,:n]
    # The foreground initializes its own handle before the background starts.
    y,lse=baseline()
    pending=Ahead(info['plan'])
    first=second=None
    try:
        pending.start((q,k,v))
        gate=torch.sigmoid(lse.float()-sink.float().reshape(1,64,1))
        ref=torch.zeros_like(full)
        for i in range(0,n,4096):
            block=y[:,:,i:i+4096].float()*gate[:,:,i:i+4096,None]
            ref[:,i:i+block.size(2)].copy_(block.transpose(1,2))
        equal(ref,write_gate(full,y,gate,n))
        del ref,gate,y,lse,block
        packed_qkv=tuple(packed(x) for x in (q,k,v))
        adopted=pending.take(tensor_key(packed_qkv))
        if not adopted:
            raise RuntimeError('Plan did not match or compile')
        fast,first=adopted
        fast.pack=pack_into
        second=cudnn.create_handle()
        original=Plan(*packed_qkv,True,second)
        for x in packed_qkv:
            aa,sa=Plan.pack(x)
            bb,sb=pack_into(x)
            equal(aa,bb)
            equal(sa,sb)
            del aa,bb,sa,sb
        slow_calls=[]
        fast_calls=[]
        for rep in range(4):
            records={}
            for trial in ((False,True) if rep%2==0 else (True,False)):
                torch.cuda.synchronize()
                t0=time.monotonic()
                y,lse=(fast if trial else original)(*packed_qkv)
                z=(write_mixed if trial else output)(full,y,lse,sink,n)
                torch.cuda.synchronize()
                if rep:
                    (fast_calls if trial else slow_calls).append(round(time.monotonic()-t0,6))
                records[trial]=(y,lse,z)
            for x1,x2 in zip(records[False],records[True],strict=True):
                equal(x1,x2)
            del records,x1,x2,y,lse,z
        info.update(full_output_check=True,standard_s=slow_calls,trial_s=fast_calls)
        return info
    finally:
        pending.close()
        if first is not None:
            cudnn.destroy_handle(first)
        if second is not None:
            cudnn.destroy_handle(second)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens',type=int,choices=[8193,177753,181961,181967,235825],default=8193)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--execute',action='store_true')
    opt=parser.parse_args()
    if not opt.execute:
        print('Plan only. No device calls. Tokens:', opt.tokens)
        return
    if not __debug__ or opt.report is None or opt.report.exists():
        parser.error('Use assertions and provide a new report path')
    os.environ['CUDNN_FRONTEND_ENABLE_FROST_ENGINES']='1'
    stats=run(opt.tokens)
    with opt.report.open('x',encoding='utf8') as f:
        json.dump(stats,f,indent=2)
    print(json.dumps(stats))


if __name__=='__main__':
    main()
