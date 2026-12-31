"""Dense BF16 SDPA backend test. Do not change the attention formula or weights."""
import torch,json
from pathlib import Path
from quality720 import nightflash
calls=0
disabled=None
first_shape=None
def ready():
    global calls,disabled,first_shape
    calls=0
    disabled=None
    first_shape=None
    tab=json.loads(Path('single_v2/qattn_full_results.json').read_text())
    row=tab[-1]
    assert row.get('valid') and row['qn']>230000 and row['kn']==row['qn']
    assert row['speedup']>=1.03 and row['rel']<.006 and row['lse_max']<.0005
    return row
def attn(self,q,k,v,valid,sink,**kw):
    global calls,disabled,first_shape
    if disabled:return nightflash.attn(self,q,k,v,valid,sink,**kw)
    assert kw.get('kv_cache') is None and q.is_cuda and q.dtype==torch.bfloat16
    assert 0<valid<=q.shape[1] and self.dim==q.size(-1)
    Q,K,V=[x[:,:valid].transpose(1,2) for x in (q,k,v)]
    if first_shape is None:first_shape=[list(Q.shape),list(K.shape),list(Q.stride())]
    try:
        out,lse,*_=torch.ops.aten._scaled_dot_product_cudnn_attention.default(Q,K,V,None,True,0.,False)
    except RuntimeError as e:
        if calls or not any(word in str(e).lower() for word in ('support','graph','stride','no execution','no engine')):raise
        disabled=str(e)[:160]
        return nightflash.attn(self,q,k,v,valid,sink,**kw)
    if lse.ndim==4 and lse.shape[-1]==1:lse=lse.squeeze(-1)
    assert lse.ndim==3 and lse.shape[:2]==Q.shape[:2] and lse.shape[2]>=valid
    calls+=1
    gate=(lse[:,:,:valid].float()-sink.float().reshape(1,-1,1)).sigmoid()
    writer=kw.get('_dense_writer')
    if writer is not None:
        return writer(q,out,gate,valid)
    z=torch.empty(q.shape,dtype=q.dtype,device=q.device)
    for i in range(0,valid,4096):
        block=out[:,:,i:i+4096].float()*gate[:,:,i:i+4096,None]
        z[:,i:i+block.size(2)].copy_(block.transpose(1,2))
        del block
    if q.shape[1]>valid:z[:,valid:].zero_()
    return z
