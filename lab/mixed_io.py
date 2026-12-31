"""Optional split-source expert reader. Off by default. Public immutable checkpoint only.
Always verify full-file SHA-256 against the pinned index. Never persist signed URLs.
"""
import hashlib,json,os,time,requests,concurrent.futures as cf
from pathlib import Path
from ring_io import bounds,disk_read
REV='f40a2bb8c427bf91c435bab9a0bdda5f8ce08f21'
def source(i):
 meta=json.loads(Path('MAGI-2-INT4.json').read_text())
 assert meta['sha']==REV and 2<=i<38
 name=f'v1/MAGI-2-int4/base/experts-{i:02d}.safetensors'
 item=next(v for v in meta['siblings'] if v['rfilename']==name)
 return 'https://huggingface.co/RadixArk/MAGI-2-INT4/resolve/'+REV+'/'+name,item['size'],item['lfs']['sha256']
def checksum(hdr,parts):
 h=hashlib.sha256(hdr)
 cur=len(hdr)
 for start,v in parts:
  assert cur==start
  h.update(v)
  cur+=len(v)
 return h.hexdigest()
def load(p,i,buf,pool,online=False,verified=None):
 start=time.monotonic()
 url,n,sha=source(i)
 hdr,parts=bounds(p,i,buf)
 assert p.stat().st_size==n and parts[-1][0]+len(parts[-1][1])==n
 stats=dict(online=online,recovered=False,download=0)
 def grab(region):
  lo,view=region
  end=lo+len(view)-1
  try:
   with requests.get(url,headers={'Range':f'bytes={lo}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(6,10)) as resp:
    if resp.status_code!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{end}/{n}':return False
    while view:
     count=resp.raw.readinto(view[:1<<20])
     if not count:return False
     view=view[count:]
     if time.monotonic()-start>50:return False
    return True
  except Exception:return False
 if online:
  # Read 4.5 GiB from the two packed expert tensors using 9 disjoint ranges.
  lo,v=max(parts,key=lambda item:len(item[1]))
  span=512<<20
  assert len(v)==4<<30
  chunks=[(lo+k*span,v[k*span:(k+1)*span]) for k in range(8)]
  lo2,v2=next((o,y) for o,y in parts if len(y)==2<<30)
  chunks.append((lo2,v2[:span]))
  rest=[(off,view) for off,view in parts if off not in (lo,lo2)]+[(lo2+span,v2[span:])]
  with cf.ThreadPoolExecutor(9) as net:
   jobs=[net.submit(grab,x) for x in chunks]
   disk_read(p,rest,pool)
   stats['disk_s']=time.monotonic()-start
   failed=[x for x,j in zip(chunks,jobs) if not j.result()]
   stats['download']=(len(chunks)-len(failed))*span
   if failed:
    stats['recovered']=True
    disk_read(p,failed,pool)
 else:disk_read(p,parts,pool)
 stats['read_s']=time.monotonic()-start
 def pieces():
  def sha256(v):return hashlib.sha256(v).digest()
  with cf.ThreadPoolExecutor(10) as pool2:
   views=[v[j:j+(128<<20)] for o,v in parts for j in range(0,len(v),128<<20)]
   return (sha256(hdr),*pool2.map(sha256,views))
 if verified is not None and i in verified:
  ok=pieces()==verified[i]
 elif verified is not None:
  with cf.ThreadPoolExecutor(1) as executor:
   future=executor.submit(pieces)
   ok=checksum(hdr,parts)==sha
   if ok:verified[i]=future.result()
 else:ok=checksum(hdr,parts)==sha
 if not ok:
  if not online:raise IOError('local layer content mismatch')
  stats['recovered']=True
  disk_read(p,parts,pool)
  if checksum(hdr,parts)!=sha:raise IOError('wrong expert digest')
 stats.update(total_s=time.monotonic()-start,hash_ok=True)
 return stats

from io_original import Lake
from ring_io import counter
import torch
class Mixed(Lake):
 def __init__(self,w):
  super().__init__(w)
  self.verified={}
  self.selected=set()
  self.stats=[]
  self.online=True
 def prepare(self,gpu):
  assert gpu==len(self.w.gpu)==5
  w=self.w
  if w.avail()<17.1:raise MemoryError("preparation reserve")
  i=w.stream[-1]
  x=self.alloc(i)
  s=super().read(i,x)
  w.sources[i]=x;w.stream.remove(i);self.cached=i
  self.buf=tuple(torch.empty_like(t) for t in x)
  self.selected=set(w.stream[1:])
  w.report('mixed ready',len(w.gpu),len(w.sources),w.stream,sorted(self.selected))
 def read(self,i,buf):
  if not self.online or i not in self.selected:return super().read(i,buf)
  row=load(self.w.paths[i],i,buf,self.pool,online=True,verified=self.verified)
  self.stats.append(row)
  if row['recovered'] or row['total_s']>24:self.online=False
  return row['total_s']
 def forward(self,j,inputs):
  self.stats=[]
  prev=counter()
  y=super().forward(j,inputs)
  self.log[-1].update(physical_GiB=(counter()-prev)/2**30,net_GiB=sum(x['download'] for x in self.stats)/2**30,
    hybrid=self.stats)
  return y

