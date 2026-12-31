"""Bounded expert streaming for the existing MAGI-2 INT4 V1 worker.
The loader presents 16 contiguous head slices in the same order as HeadPipeline.load.
Keep the original files and resident dictionaries untouched outside each call.
"""
from pathlib import Path
import torch,os,json,time,hashlib,contextlib,concurrent.futures as cf
from head_pipeline import packed
import ops_v2
from speed_v2 import swap
KEYS=('w13_q','w13_s','w13_z','w2_q','w2_s','w2_z')
G=2**30
def readinto(fd,off,v):
 while v:
  k=os.preadv(fd,[v],off)
  if k<=0:raise EOFError("short read")
  off+=k;v=v[k:]
def table(p,i):
 with p.open('rb') as f:
  raw=f.read(8)
  h=int.from_bytes(raw,'little')
  assert 0<h<1048576
  data=f.read(h)
  header=json.loads(data)
  return raw+data,[header[f'block.layers.{i}.mlp.moe_mlp.experts.'+k] for k in KEYS]
def byteview(t):
 assert t.device.type=='cpu' and t.is_contiguous()
 return memoryview(t.view(torch.uint8).numpy()).cast('B')
def bounds(p,i,buf,head=None):
 hdr,info=table(p,i)
 parts=[]
 for t,meta in zip(buf,info,strict=True):
  lo,hi=meta['data_offsets']
  view=byteview(t)
  shape=meta['shape']
  assert shape[0]==16 and meta['dtype']==('U8' if t.dtype==torch.uint8 else 'BF16')
  if head is None:
   assert list(t.shape)==shape and hi-lo==len(view)
  else:
   assert 0<=head<16 and list(t.shape)==[1]+shape[1:] and hi-lo==16*len(view)
   lo+=len(view)*head
  parts.append((lo+len(hdr),view))
 return hdr,sorted(parts,key=lambda a:a[0])
def disk_read(p,parts,pool):
 with p.open('rb',buffering=0) as f:
  fd=f.fileno();jobs=[];size=64<<20
  for lo,v in parts:
   for j in range(0,len(v),size):
    jobs.append(pool.submit(readinto,fd,lo+j,v[j:j+size]))
  cf.wait(jobs)
  for task in jobs:task.result()
  for lo,v in parts:os.posix_fadvise(fd,lo,len(v),os.POSIX_FADV_DONTNEED)
def load_layer(p,i,buf,pool):
 start=time.monotonic()
 _,parts=bounds(p,i,buf)
 disk_read(p,parts,pool)
 return time.monotonic()-start
def counter():
 return int(next(s.split()[1] for s in Path('/proc/self/io').read_text().splitlines() if s.startswith('read_bytes:')))
class Slice:
 def __init__(self,owner,i,k):
  self.o,self.i,self.k=owner,i,k
 def __getitem__(self,sl):
  j=sl.start
  assert isinstance(sl,slice) and sl.stop==j+1 and 0<=j<16
  return self.o.acquire(self.i,j,self.k)
class Ring:
 def __init__(self,w,slots=3):
  self.w=w
  assert 2<=slots<=4
  self.slots=slots
  self.buf=[]
  self.pool=cf.ThreadPoolExecutor(4)
  self.reader=cf.ThreadPoolExecutor(1)
  self.extra=[]
  self.log=[]
  self.active=False
 def prepare(self,gpu=5):
  w=self.w
  if len(w.gpu)!=gpu:swap(w,gpu)
  assert w.avail()>17.15 and len(w.stream)>2
  # Keep two additional layers warm, use only three heads of staging instead of sixteen.
  for _ in range(2):
   i=w.stream[-1];p=w.paths[i]
   t=tuple(torch.empty_like(x) for x in packed(p,i))
   sec=load_layer(p,i,t,self.pool)
   self.extra.append(i);w.sources[i]=t;w.stream.pop()
   w.report('ring cache',i,round(sec,3),w.avail())
  if w.avail()<4.4:self.slots=2
  if w.avail()<3.0+self.slots*.411:raise MemoryError('ring reserve')
  i=w.stream[0]
  self.buf=[tuple(torch.empty_like(x[:1]) for x in packed(w.paths[i],i)) for k in range(self.slots)]
  w.state.update(gpu=w.gpu,ram=sorted(w.sources),stream=w.stream)
  w.report('ring ready',len(w.gpu),len(w.sources),w.stream)
 def fill(self,i,j,b):
  p=self.w.paths[i]
  t=time.monotonic()
  _,views=bounds(p,i,b,j)
  disk_read(p,views,self.pool)
  self.read[i]+=time.monotonic()-t
 def start(self,k):
  if self.queue:
   i,j=self.queue.pop(0)
   self.jobs[i,j]=k,self.reader.submit(self.fill,i,j,self.buf[k])
 def acquire(self,i,j,k):
  if k==0:
   # The previous host head has been copied synchronously into a separate pinned slot.
   if self.current is not None:self.start(self.current[0])
   slot,future=self.jobs.pop((i,j))
   t=time.monotonic();future.result()
   self.wait[i]+=time.monotonic()-t
   self.current=(slot,i,j)
  assert self.current[1:]==(i,j)
  return self.buf[self.current[0]][k]
 @contextlib.contextmanager
 def stage(self,indices):
  w=self.w
  assert not self.active and w.pipe.src is None and all(i not in w.sources for i in indices)
  assert w.avail()>2.5 and not (w.R/'pause').exists()
  self.active=True
  self.read=dict.fromkeys(indices,0.);self.wait=self.read.copy()
  self.jobs={};self.current=None
  self.queue=[(i,j) for i in indices for j in range(16)]
  try:
   for i in indices:w.sources[i]=tuple(Slice(self,i,k) for k in range(6))
   for k in range(self.slots):self.start(k)
   yield
   assert not self.jobs and not self.queue
  finally:
   for i in indices:w.sources.pop(i,None)
   w.pipe.src=None
   for slot,job in self.jobs.values():job.cancel()
   cf.wait([job for slot,job in self.jobs.values()])
   self.active=False
 def forward(self,j,inputs):
  w=self.w
  start=time.monotonic();size=counter()
  with self.stage(w.stream),ops_v2.context(j):
   out=w.m(**inputs)
  torch.cuda.synchronize()
  self.log.append(dict(step=j+1,gpu=len(w.gpu),host=len(w.sources),reads=self.read,wait=self.wait,available=w.avail(),
   physical_GiB=(counter()-size)/G,seconds=time.monotonic()-start))
  return out
 def close(self):
  w=self.w
  self.reader.shutdown(wait=True);self.pool.shutdown(wait=True)
  self.buf.clear()
  for i in self.extra:
   w.sources.pop(i,None)
   if i not in w.stream:w.stream.append(i)
  w.stream.sort();self.extra.clear()
  w.state.update(gpu=w.gpu,ram=sorted(w.sources),stream=w.stream)

