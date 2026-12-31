"""Choose an existing sampler, with the same protected range reader."""
from qphase_ops import *
from qphase_ops import perform as base_perform

def perform(w,data):
    if data.get('op')=='predict' and data.get('confirm')=='qguard':
        assert w.A==5
        if data['attention_backend']=='mixfp8':
            assert data['version']==3 and data['steps']==8
            import qguard_fast
            return qguard_fast.run(w,data)
        assert data['attention_backend']=='cudnn' and data['steps']==8
        if data['version']==4:
            import qguard_four
            return qguard_four.run(w,data)
        assert data['version']==3
        import qguard_base
        return qguard_base.run(w,data)
    return base_perform(w,data)
