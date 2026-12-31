"""Use the same worker with an alternative verified memory transfer path."""
from qphase_ops import *
from qphase_ops import perform as base_perform

def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qbank':
        if data.get('attention_backend')=='mixfp8':
            import qbank_mix
            return qbank_mix.run(w,data)
        assert data['attention_backend']=='cudnn'
        import qbank_phase
        return qbank_phase.run(w,data)
    return base_perform(w,data)
