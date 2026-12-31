"""Torch CPU bit checks. No CUDA, downloads, model weights, or user data."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch
from qfrost import Plan
from qmix_attn import output, packed
from dense_staging import packed_spec, pack_into, write_gate, write_mixed

def bits(left,right):
    assert left.shape==right.shape and left.dtype==right.dtype
    assert left.stride()==right.stride(), (left.stride(),right.stride())
    if not torch.equal(left.contiguous().view(torch.uint8),right.contiguous().view(torch.uint8)):
        raise AssertionError('Mismatched tensor bytes')


def test():
    torch.set_num_threads(2)
    torch.manual_seed(8391)
    assert not torch.cuda.is_initialized()
    elements=0
    with torch.inference_mode():
        for n,h in [(17,8),(4095,8),(4096,8),(4097,8),(8193,8),(131,64),(4097,64)]:
            full=torch.randn(1,n+7,h,128,dtype=torch.bfloat16)
            src=full[:,:n].transpose(1,2)
            y=packed(src)
            spec=packed_spec(src)
            assert tuple(y.stride())==spec.stride()
            lse=torch.randn(1,h,n+5,dtype=torch.float32)[:,:,:n]
            sink=torch.linspace(-92,92,h)
            gate=torch.sigmoid(lse-sink.reshape(1,-1,1))
            before=output(full,y,lse,sink,n)
            bits(write_mixed(full,y,lse,sink,n),before)
            dense=torch.zeros_like(full)
            for i in range(0,n,4096):
                z=y[:,:,i:i+4096].float()*gate[:,:,i:i+4096,None]
                dense[:,i:i+z.shape[2]].copy_(z.transpose(1,2))
            bits(write_gate(full,y,gate,n),dense)
            # A fused QKV projection can leave gaps between consecutive rows.
            if h==8:
                gap=torch.randn(1,n,2*h,128,dtype=torch.bfloat16)[:,:,h:].transpose(1,2)
                materialized=packed(gap)
                assert packed_spec(gap).stride()==materialized.stride()
                bits(output(full,materialized,lse,sink,n),
                     write_mixed(full,materialized,lse,sink,n))
            for x in (y,torch.zeros_like(y)):
                old,scale=Plan.pack(x)
                new,s=pack_into(x)
                bits(old,new)
                bits(scale,s)
                elements+=x.numel()
        all_bits=torch.arange(-32768,32768,dtype=torch.int32).short().view(torch.bfloat16)
        finite=all_bits[torch.isfinite(all_bits)]
        for bound in (1e-12,0.01,0.5,1,8,2048,1e12,float('inf')):
            x=finite[finite.abs()<=bound].view(1,1,-1,1)
            old,scale=Plan.pack(x)
            new,s=pack_into(x)
            bits(old,new)
            bits(scale,s)
            elements+=x.numel()
    assert not torch.cuda.is_initialized()
    print('CPU same bytes: 7 lengths/head configurations, gaps, padding and %d FP8 values including %d finite BF16 encodings'%(elements,finite.numel()))
if __name__=='__main__':test()
