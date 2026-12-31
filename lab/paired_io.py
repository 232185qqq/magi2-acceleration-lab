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
def load(p,i,buf,pool,online=False):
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
  # Take 3 GiB from the largest qweight using 8 nonoverlapping ranges.
  lo,v=max(parts,key=lambda item:len(item[1]))
  span=384<<20
  assert len(v)==4<<30
  chunks=[(lo+k*span,v[k*span:(k+1)*span]) for k in range(8)]
  rest=[(off,view) for off,view in parts if off!=lo]+[(lo+8*span,v[8*span:])]
  with cf.ThreadPoolExecutor(8) as net:
   jobs=[net.submit(grab,x) for x in chunks]
   disk_read(p,rest,pool)
   stats['disk_s']=time.monotonic()-start
   failed=[x for x,j in zip(chunks,jobs) if not j.result()]
   stats['download']=(8-len(failed))*span
   if failed:
    stats['recovered']=True
    disk_read(p,failed,pool)
 else:disk_read(p,parts,pool)
 stats['read_s']=time.monotonic()-start
 if checksum(hdr,parts)!=sha:
  if not online:raise IOError('local layer content mismatch')
  stats['recovered']=True
  disk_read(p,parts,pool)
  if checksum(hdr,parts)!=sha:raise IOError('wrong expert digest')
 stats.update(total_s=time.monotonic()-start,hash_ok=True)
 return stats

