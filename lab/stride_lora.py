"""Fit time-specific low-rank corrections for two Euler steps merged into one.
No DMD2 weights used. Target: integrated teacher velocity minus first velocity.
Averaging the four hidden streams constrains the input basis. The fitted update
is an exact linear delta on post_adapter.final_linear_video, rank at most 16.
"""
import torch
from safetensors.torch import save_file,load_file
from pathlib import Path
PAIRS=(4,7,10,13)
def prefix(j):return f'step{j:02d}.post_adapter.final_linear_video'
def estimate(p,z):
 a,beta=p
 return (z.float()@a.T)@beta.T
def fit(z,y,reg=.045,r=16):
 # Ridge regression in feature space, reduced rank in output space.
 z=z.float();y=y.float()
 xx=z.T@z
 normal=xx.diagonal().mean()
 xx.diagonal().add_(reg*normal+1e-5)
 factor=torch.linalg.cholesky(xx)
 delta=torch.cholesky_solve(z.T@y,factor)
 pred=z@delta
 ev=torch.linalg.eigh((pred.T@pred).double())[1][:,-r:].float().contiguous()
 a=(delta@ev).T.contiguous()
 return a,ev
def loss(delta,y):
 return float((delta.float()-y.float()).square().mean().sqrt())
def learn(zs,ys,j,where):
 x=torch.cat(zs[:2])
 y=torch.cat(ys[:2])
 assert x.shape[0]==y.shape[0] and y.shape[1]==48
 # Internal validation: a fixed temporal stripe per training scene.
 ids=torch.arange(len(x),device=x.device)%len(zs[0])
 hold=((ids//1296)%4==1)
 temp=fit(x[~hold],y[~hold])
 d=estimate(temp,x[hold])
 scale=((d*y[hold]).sum()/d.square().sum().clamp_min(1e-12)).clamp(0,1)
 a,b=fit(x,y)
 b=(b*scale).contiguous()
 target=ys[2];guess=estimate((a,b),zs[2])
 before=loss(torch.zeros_like(target),target)
 after=loss(guess,target)
 p=prefix(j)
 # Expand input so the artifact uses the actual [48,24576] projection.
 large=a.repeat(1,4).mul_(.25).contiguous()
 assert torch.isfinite(large).all() and torch.isfinite(b).all()
 tensors={p+'.lora_A':large.cpu(),p+'.lora_B':b.cpu()}
 save_file(tensors,where/f'part{j}.safetensors')
 return dict(step=j,rank=a.shape[0],fit_rows=len(x),validation_rows=len(target),scale=float(scale),naive_rmse=before,lora_rmse=after,relative=after/max(before,1e-10))
def build(folder):
 state={}
 for j in PAIRS:state.update(load_file(folder/f'part{j}.safetensors'))
 save_file(state,folder/'MAGI2-16to12-R16-v1.safetensors',metadata=dict(method='paired Euler velocity distillation',base='RadixArk MAGI-2 INT4 V1',steps='16',merged_start_steps='4,7,10,13',domain='video',rank='16',alpha='16',requires='time gated sampler'))
def apply(weights,j,z):
 p=prefix(j)
 a=weights[p+'.lora_A'].view(16,4,6144).sum(dim=1)
 return estimate((a,weights[p+'.lora_B']),z)

