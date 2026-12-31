"""Fork of the guarded mixed-precision schedule, with verified common prefix."""
from qphase_ops import *
from qphase_ops import perform as base_perform

def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qsplit':
        import qsplit
        return qsplit.run(w,data)
    return base_perform(w,data)
