"""8-step generation retaining both channels, or one bounded native pass."""
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qjoint':
        assert w.A==5
        if data.get('refine_kind')=='joint-low-v1':
            import qcoat
            return qcoat.run(w,data)
        import qjoint
        return qjoint.run(w,data)
    return base_perform(w,data)
