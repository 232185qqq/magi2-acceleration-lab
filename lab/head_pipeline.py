"""Two CUDA slots plus two host staging slots for the existing GPTQ W4A16 experts."""
import torch,time,statistics,json,sys
from pathlib import Path
from torch import nn
from safetensors import safe_open
from sglang.kernels.ops.diffusion.quantization.magi2_gptq import Magi2GptqExperts
def packed(path,i):
 with safe_open(path,framework='pt',device='cpu') as f:
  return tuple(f.get_tensor(f'block.layers.{i}.mlp.moe_mlp.experts.'+k) for k in ('w13_q','w13_s','w13_z','w2_q','w2_s','w2_z'))
class HeadPipeline(nn.Module):
 def __init__(self,data):
  super().__init__()
  self.src=data
  self.cpu=[tuple(torch.empty_like(t[:1],pin_memory=True) for t in data) for _ in range(2)]
  self.gpu=[tuple(torch.empty_like(t[:1],device='cuda') for t in data) for _ in range(2)]
  self.copy=torch.cuda.Stream()
  self.copy.wait_stream(torch.cuda.current_stream())
  self.sent=[torch.cuda.Event() for _ in range(2)]
  self.used=[torch.cuda.Event() for _ in range(2)]
  self.next_index=0
 def load(self,j):
  k=j%2
  self.sent[k].synchronize()
  for src,x in zip(self.src,self.cpu[k]): x.copy_(src[j:j+1])
  with torch.cuda.stream(self.copy):
   self.copy.wait_event(self.used[k])
   for x,y in zip(self.cpu[k],self.gpu[k]): y.copy_(x,non_blocking=True)
   self.sent[k].record(self.copy)
 def forward(self,head,device):
  assert head==self.next_index
  if head==0:self.load(0)
  k=head%2
  stream=torch.cuda.current_stream()
  stream.wait_event(self.sent[k])
  out=Magi2GptqExperts(self.gpu[k])(0,device)
  self.used[k].record(stream)
  if head<15:self.load(head+1)
  self.next_index=(head+1)%16
  return out
def bench(a):
 i={4:11,5:29}[a]
 path=Path(f'model/base/experts-{i:02d}.safetensors')
 assert torch.cuda.mem_get_info()[0]>12*2**30
 torch.cuda.set_per_process_memory_fraction(.12)
 torch.set_num_threads(6)
 data=tuple(t.clone() for t in packed(path,i))
 base=Magi2GptqExperts(data)
 fast=HeadPipeline(data)
 gpu=torch.device('cuda')
 with torch.no_grad():
  for j in range(16):
   ref=base(j,gpu);got=fast(j,gpu)
   assert all(torch.equal(x,y) for x,y in zip(ref,got)),j
   del ref,got
  print('all 16 heads exact')
  for threads in (4,8):
   torch.set_num_threads(threads)
   times=[[],[]]
   for turn in range(5):
    for k in ([0,1] if turn%2==0 else [1,0]):
     op=(base,fast)[k]
     torch.cuda.synchronize()
     st=time.monotonic()
     for j in range(16):op(j,gpu)
     torch.cuda.synchronize()
     times[k].append(round(time.monotonic()-st,5))
   print(json.dumps(dict(layer=i,threads=threads,baseline=times[0],pipelined=times[1],ratio=statistics.median(times[0])/statistics.median(times[1]))))
 print('DONE')
if __name__=='__main__':bench(int(sys.argv[1]))
