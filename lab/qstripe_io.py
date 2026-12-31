"""Prefetch 11 packed blocks in the existing two RAM slots, including block 22.

When a step has an odd number of reads, the first read of the following
step must use the opposite slot. Never repurpose an in-flight CPU buffer,
including when the initial two requests belong to a resumed trajectory.
"""
from qguard_io import Bank
from nightio import Double


class Stripe(Bank):
    def prepare(self,gpu):
        w=self.w
        assert w.A==5 and gpu==2 and not self.extra_local
        assert w.gpu==[20,21] and w.host==[25,27,30,32,35]
        assert w.stream==[22,23,24,26,28,29,31,33,34,36,37]
        assert set(w.sources)==set(range(2,20))|set(w.host)
        assert (set(w.gpu)|set(w.host)|set(w.stream))==set(w.disk)
        assert w.pipe.src is None and self.slab==0 and self.bank is None
        self.history=[]
        self.origin=0
        Double.prepare(self,gpu)
        w.report('ordered eleven',self.ids,w.avail())

    def align(self,n):
        assert 0<=n<self.steps and not self.origin
        assert set(self.pending)=={(0,0),(0,1)}
        if n:
            self.pending={(n,k):v for (_,k),v in self.pending.items()}
            # Double.forward indexes slots by absolute step. The first two
            # requests are already bound to the physical slots for step 0.
            # Swap only our references for an odd prefix; keep futures intact.
            if n%2:
                self.slots.reverse()
        self.origin=n

    def schedule(self,j,k):
        count=len(self.ids)
        assert count==11
        if k>=count:
            j,k=j+1,k-count
        if j>=self.steps:
            return
        assert self.origin<=j and 0<=k<count and (j,k) not in self.pending
        ordinal=j*count+k
        for step,column in self.pending:
            assert (step*count+column)%2!=ordinal%2
        slot=self.slots[ordinal%2]
        i=self.ids[k]
        if k<2:
            self.pending[j,k]=self.w.pool.submit(self.readslot,i,slot,True)
        else:
            self.pending[j,k]=self.io.submit(self.move,i,slot,k-2)
