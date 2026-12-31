"""Smoke test on synthetic tensors in an idle GPU. No model or remote services."""
import json
import math
import os
from pathlib import Path
import torch
from qmix_attn import Guard, output, packed

torch.set_num_threads(2)
torch.manual_seed(8965)
torch.set_grad_enabled(False)
assert torch.cuda.get_device_capability() == (12, 0)
assert torch.cuda.mem_get_info()[0] > 5*1024**3
n = 8193
source = [torch.randn((1,n+7,h,128),device='cuda',dtype=torch.bfloat16) for h in (64,8,8)]
q,k,v = [x[:,:n].transpose(1,2) for x in source]
fused = torch.cat((k, v), dim=1)
# Force interleaving with a real head gap in the token stride.
fused = fused.transpose(1,2).contiguous().transpose(1,2)
k,v = fused.chunk(2,dim=1)
assert v.stride(2)==2048 and packed(v).stride(2)==1024
assert torch.equal(k,packed(k)) and torch.equal(v,packed(v))
sink = torch.linspace(-9,7,64,device='cuda')+math.log(n)
old = os.environ.get('CUDNN_FRONTEND_ENABLE_FROST_ENGINES')
gp = Guard([1,2], .085)
report = {'accepted':0, 'fallback':0, 'strided_kv': True}
try:
    gp.begin(0)
    assert not any([gp.select() for _ in range(40)])
    gp.begin(1)
    assert not gp.select() and not gp.select()
    Y, L, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention.default(q,packed(k),packed(v),None,True,0.,False)
    ref = output(source[0], Y, L.reshape(1,64,-1)[:,:,:n], sink, n)
    for i in range(3):
        assert gp.select()
        if i == 1:
            gp.tol = 1e-6
        else:
            gp.tol = .085
        y = gp.run(q,k,v,sink,source[0],n)
        if i == 1:
            assert y is None and 3 in gp.blocked
            report['fallback'] += 1
        else:
            assert y is not None and y.shape == source[0].shape and y.dtype == torch.bfloat16
            assert y.is_contiguous() and not y[:,n:].count_nonzero()
            diff = (y.float()-ref.float()).norm()/ref.float().norm()
            assert float(diff)<.085
            report['accepted'] += 1
            report['relative'] = round(float(diff),6)
    for _ in range(35):
        gp.select()
    gp.begin(2)
    assert [gp.select() for _ in range(4)] == [False,False,True,False]
    assert old == os.environ.get('CUDNN_FRONTEND_ENABLE_FROST_ENGINES')
    report['stats'] = gp.rows[1]
finally:
    gp.close()
report['pass'] = True
print(json.dumps(report))
p = Path('single_v2/qmix_smoke_v2.json')
if not p.exists():
    with p.open('x') as f:
        json.dump(report,f)
