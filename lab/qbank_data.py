"""I/O helpers for two rolling slots sharing the original nine readers."""
import concurrent.futures as cf
import hashlib
import time


def split(parts, cached, chunk=512<<20):
    # No new remote ranges. Retain only slices which would have required disk.
    large = [it for it in parts if len(it[1])==8*chunk]
    middle = [it for it in parts if len(it[1])==4*chunk]
    assert len(large)==len(middle)==1 and 0<=cached<=chunk*3//2
    x,X=large[0]
    y,Y=middle[0]
    net=[(x+j*chunk,X[j*chunk:j*chunk+chunk]) for j in range(8)]
    net.append((y,Y[:chunk]))
    device=Y[chunk:chunk+cached]
    disk=[p for p in parts if p[0] not in (x,y)]
    disk.append((y+chunk+cached,Y[chunk+cached:]))
    assert len({off for off,_ in parts})==len(parts)
    assert sum(len(v) for _,v in parts)==len(device)+sum(len(v) for _,v in net+disk)
    return net,disk,device


def fetch(url,n,region):
    import requests
    start=time.monotonic()
    off,view=region
    end=off+len(view)-1
    try:
        with requests.get(url,headers={'Range':f'bytes={off}-{end}',
                         'Accept-Encoding':'identity'},stream=True,timeout=(6,10)) as resp:
            if resp.status_code!=206 or resp.headers.get('Content-Range')!=f'bytes {off}-{end}/{n}':
                return False
            while view:
                got=resp.raw.readinto(view[:1<<20])
                if not got or time.monotonic()-start>50:
                    return False
                view=view[got:]
        return True
    except Exception:
        return False


def signature(executor,hdr,parts,unit=128<<20):
    chunks=(v[j:j+unit] for _,v in parts for j in range(0,len(v),unit))
    def digest(buf):
        return hashlib.sha256(buf).digest()
    return digest(hdr),*executor.map(digest,chunks)


def transfer(netpool,net,read,grab):
    # When the local read fails, wait for writers to leave the CPU buffer
    # before propagating the exception to the worker.
    jobs=[]
    try:
        for it in net:
            jobs.append(netpool.submit(grab,it))
        read()
    finally:
        cf.wait(jobs)
    return [it for it,j in zip(net,jobs,strict=True) if not j.result()]
