"""V2 rolling loader. Explicit small read-only CUDA cache; no change to inference.

There are still two existing, single-owner CPU workspaces and the same global
limits for HTTP and local storage. A slow network slice of an earlier block
no longer prevents local reads on the next slot from starting. Cache contents
are copied back to the CPU slot and checked before every execution.
"""
import time
import threading
import concurrent.futures as cf
import torch
from qwide_io import Wide
from qread_limit import ReadBudget
from mixed_io import source, checksum
from ring_io import bounds, disk_read
from qbank_data import fetch, split, transfer, signature


class Bank(Wide):
    def __init__(self,w,steps):
        super().__init__(w,steps)
        self.io=cf.ThreadPoolExecutor(2)
        self.net=cf.ThreadPoolExecutor(9)
        self.check=cf.ThreadPoolExecutor(10)
        self.first=cf.ThreadPoolExecutor(1)
        self.stop_net=threading.Event()
        if not self.online:
            self.stop_net.set()
        self.budget=ReadBudget()
        self.bank=None
        self.saved=set()
        self.retained={}
        self.stream=None
        self.lock=threading.Lock()
        self.slab=0
        self.closed=False
        self.elastic=False
        self.extension=None
        self.growth_check={}

    def prepare(self,gpu):
        assert self.w.A==5 and gpu==3 and self.extra_local==0
        # Release unused host allocator arenas left by the preceding FP32
        # decoder, without altering the safety reserve or evicting live tensors.
        if self.w.avail()<17.9:
            import ctypes, gc
            gc.collect()
            trim=getattr(ctypes.CDLL(None),'malloc_trim',None)
            if trim is not None:
                trim.argtypes=(ctypes.c_size_t,)
                trim.restype=ctypes.c_int
                trim(0)
            self.w.report('bank available GiB',self.w.avail())
        self.budget.pooled=self.elastic and self.online
        super().prepare(gpu)
        total=torch.cuda.get_device_properties(0).total_memory/2**30
        from cache_budget import slab_mib
        free=torch.cuda.mem_get_info()[0]/2**30
        peak=torch.cuda.max_memory_allocated()/2**30
        requested=getattr(self,'requested_slab',128)
        if requested>512 and not self.elastic:
            raise ValueError('Larger banks require opt-in elastic cache')
        tokens=getattr(self,'valid_tokens',0)
        mb=slab_mib(tokens,total,free,peak,min(requested,512))
        choices=(mb,) if mb else ()
        if self.elastic:
            from elastic_cache import initial_sizes
            choices=initial_sizes(tokens,self.frame_count,total,free,
                torch.cuda.memory_reserved()/2**30,torch.cuda.max_memory_reserved()/2**30,
                peak,requested,pro6000='RTX PRO 6000 Blackwell Server Edition' in torch.cuda.get_device_name(0))
        for mb in (choices if self.online else ()):
            size=mb<<20
            assert len(self.ids)==10
            try:
                self.bank=torch.empty((8,size),dtype=torch.uint8,device='cuda')
                self.stream=torch.cuda.Stream()
                self.stream.wait_stream(torch.cuda.current_stream())
                self.slab=size
                break
            except torch.cuda.OutOfMemoryError:
                self.bank=None
                self.stream=None
                torch.cuda.empty_cache()
        self.w.report('bankMiB',self.slab>>20,'per streamed layer')

    def extend(self,current,requested,cuda,total,free):
        from elastic_cache import extension_sizes
        if self.extension is not None:
            return 'already_extended'
        args=[x/2**30 for x in (total,free,cuda.memory_reserved(),
              cuda.max_memory_reserved(),cuda.max_memory_allocated())]
        choices=extension_sizes(current,requested,*args)
        self.growth_check=dict(zip(('total','free','reserved','peak_reserved','peak_allocated'),
                                  (round(x,3) for x in args)))
        self.growth_check.update(unit='GiB',attempted_MiB=[])
        for size in choices:
            self.growth_check['attempted_MiB'].append(size)
            try:
                more=torch.empty((8,(size-current)<<20),dtype=torch.uint8,device='cuda')
            except cuda.OutOfMemoryError:
                continue
            # Only local reads may be outstanding here. Those cannot touch the cache.
            with self.lock:
                self.stream.wait_stream(cuda.current_stream())
                self.extension=more
                self.retained={i:self.slab for i in self.saved}
                self.slab=size<<20
            self.w.report('bankMiB',size,'from step 3, append checked suffix')
            return 'appended'
        return 'kept_after_allocation_failure' if choices else 'keep_reserve'

    def reconsider(self):
        """At the end of step two only local reads for step three may run."""
        from cache_budget import growth_mib
        current=self.slab>>20
        requested=getattr(self,'requested_slab',128)
        if (current==0 or current>=requested or self.closed or self.stop_net.is_set()
                or self.budget.disabled() or not self.saved):
            return 'unchanged'
        if set(self.pending)!={(2,0),(2,1)}:
            return 'prefetch_in_progress'
        cuda=torch.cuda
        free,total=cuda.mem_get_info()
        if getattr(self,'elastic',False):
            return self.extend(current,requested,cuda,total,free)
        size=growth_mib(current,requested,total/2**30,free/2**30,
                        cuda.memory_reserved()/2**30,cuda.max_memory_reserved()/2**30,
                        cuda.max_memory_allocated()/2**30)
        if size<=current:
            return 'keep_reserve'
        try:
            replacement=torch.empty((8,size<<20),dtype=torch.uint8,device='cuda')
        except cuda.OutOfMemoryError:
            return 'kept_after_allocation_failure'
        # The two pending reads are local-only. All users of the old bank
        # have returned and copy() synchronizes before returning. Preserve the
        # verified prefix but expose only its old length until the next hash.
        with self.lock:
            self.stream.wait_stream(cuda.current_stream())
            retained={i:self.slab for i in self.saved}
            with torch.cuda.stream(self.stream):
                for i in sorted(retained):
                    index=self.ids.index(i)-2
                    assert 0<=index<8
                    replacement[index,:self.slab].copy_(self.bank[index])
                self.stream.synchronize()
            self.bank=replacement
            self.retained=retained
            self.slab=size<<20
        self.w.report('bankMiB',size,'from step 3, retain verified prefix')
        return 'expanded'

    def schedule(self,j,k):
        if k>=len(self.ids):
            j,k=j+1,k-len(self.ids)
        if j>=self.steps:return
        assert (j,k) not in self.pending and len(self.ids)==10
        slot=self.slots[k%2]
        i=self.ids[k]
        if k<2:
            # Early contiguous disk reads already fit in the resident prefix.
            self.pending[j,k]=self.w.pool.submit(self.readslot,i,slot,True)
        else:
            self.pending[j,k]=self.io.submit(self.move,i,slot,k-2)

    def copy(self,index,view,fill,start=0):
        with self.lock,torch.cuda.stream(self.stream):
            src=torch.frombuffer(view,dtype=torch.uint8)
            from elastic_cache import spans
            chunks=[self.bank] if self.extension is None else [self.bank,self.extension]
            for part,pos,off,n in spans([p.shape[1] for p in chunks],len(view),start):
                dst=chunks[part][index,pos:pos+n]
                cpu=src[off:off+n]
                assert dst.shape==cpu.shape
                if fill:
                    dst.copy_(cpu,non_blocking=True)
                else:
                    cpu.copy_(dst,non_blocking=True)
            self.stream.synchronize()

    def move(self,i,slot,index):
        if self.stop_net.is_set() or self.budget.disabled():
            return self.readslot(i,slot,True)
        start=time.monotonic()
        path=self.w.paths[i]
        hdr,parts=bounds(path,i,slot)
        url,n,sha=source(i)
        assert path.stat().st_size==n and parts[-1][0]+len(parts[-1][1])==n
        hit=i in self.saved
        used=self.retained.get(i,self.slab) if hit else 0
        assert 0<=used<=self.slab
        net,local,cache=split(parts,used)
        s=dict(online=True,recovered=False,cache_MiB=len(cache)>>20)
        def disk():
            disk_read(path,local,self.pool)
            s['local_done_s']=time.monotonic()-start
        def cached():
            self.copy(index,cache,False)
            s['cache_done_s']=time.monotonic()-start
        def read():
            if hit and getattr(self,'elastic',False):
                from elastic_cache import overlap_copy
                overlap_copy(self.check,cached,disk)
            else:
                if hit:cached()
                disk()
            s['disk_s']=time.monotonic()-start
        ended=[]
        def remote(it):
            ok=self.budget.read(url,n,it,i)
            ended.append(time.monotonic()-start)
            return ok
        missed=transfer(self.net,net,read,remote)
        s['net_done_s']=max(ended,default=0.)
        s['local_scheduled_bytes']=sum(len(view) for _,view in local)
        s['download']=sum(len(v) for _,v in net)-sum(len(v) for _,v in missed)
        if missed:
            # Missing ranges are filled locally exactly once. Only timeouts
            # or truncated reads allow later layers to return to hybrid mode.
            s['miss_count']=len(missed)
            s['recovered']=True
            disk_read(path,missed,self.pool)
        s['read_s']=time.monotonic()-start
        if i in self.verified:
            ok=signature(self.check,hdr,parts)==self.verified[i]
        else:
            # Commit a block to the cache only after validation of its
            # complete byte sequence against the original pinned revision.
            full=self.first.submit(checksum,hdr,parts)
            sig=signature(self.check,hdr,parts)
            ok=full.result()==sha
            if ok:
                self.verified[i]=sig
        if not ok:
            self.stop_net.set()
            s['recovered']=True
            disk_read(path,parts,self.pool)
            if checksum(hdr,parts)!=sha:
                raise IOError('model file integrity error')
        elif self.slab and used<self.slab:
            mem=split(parts,self.slab)[2]
            if used and getattr(self,'elastic',False):
                self.copy(index,mem,True,start=used)
            else:
                self.copy(index,mem,True)
            self.saved.add(i)
            self.retained.pop(i,None)
        s.update(total_s=time.monotonic()-start,hash_ok=True)
        return s

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            super().close()
        finally:
            for pool in (self.io,self.net,self.first,self.check):
                pool.shutdown(wait=True,cancel_futures=True)
            self.budget.close()
            self.bank=None
            self.extension=None
            self.stream=None
