"""Extend the normal worker only for explicitly tagged, single-GPU test runs."""
from qphase_ops import *
from qphase_ops import perform as base_perform


def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qflow':
        import qflow_run
        return qflow_run.run(w,data)
    return base_perform(w,data)
