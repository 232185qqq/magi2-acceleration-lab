"""Retain the verified overlapping reader but skip the optional GPU slab."""
from qguard_io import Bank
from qwide_io import Wide


class Lean(Bank):
    def prepare(self,gpu):
        assert self.w.A==5 and gpu==3 and self.extra_local==0
        if self.w.avail()<17.9:
            import ctypes,gc
            gc.collect()
            trim=getattr(ctypes.CDLL(None),'malloc_trim',None)
            if trim is not None:
                trim.argtypes=(ctypes.c_size_t,)
                trim.restype=ctypes.c_int
                trim(0)
        Wide.prepare(self,gpu)
        assert self.slab==0 and self.bank is None and not self.saved
        self.w.report('renew verified reader',len(self.ids),'layers, no additional slab')
