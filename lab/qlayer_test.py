from qlayer_scales import group,plan

a={'steps':8,'version':3,'scales':[.65]*8,'ffn_scales':[.4]*8,'save_at':0}
assert plan(a)==([.65]*8,[.4]*8)
names=['attention.linear_proj','attention.linear_qkv','mlp.shared_gate_up_proj','mlp.shared_down_proj']
checks=[group(f'block.layers.{i}.{name}') for i in range(2,38) for name in names]
assert checks==[0,0,1,1]*36
for opt in (dict(steps=7),dict(save_at=5),dict(parent='test'),dict(version=4),dict(scales=[.5]),
            dict(ffn_scales=[.05]*8),dict(ffn_scales=[float('nan')]*8)):
    try:
        plan(dict(a,**opt))
    except ValueError:
        continue
    raise AssertionError(opt)
for name in ['block.layers.38.attention.linear_qkv','block.layers.2.mlp.shared_gate','foo']:
    try:
        group(name)
    except ValueError:
        continue
    raise AssertionError(name)
print('72 attention + 72 shared projections verified. 10 invalid inputs rejected.')
