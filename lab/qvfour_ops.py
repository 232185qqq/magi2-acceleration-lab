"""DMD2 V4 on the same dense BF16 attention as the reference V3 trial."""
from qphase_ops import *
from qphase_ops import perform as base_perform

def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qvfour':
        import qvfour
        return qvfour.run(w,data)
    return base_perform(w,data)
