"""Account 5, version 4 LoRA with BF16 attention and the shared read cache."""
from qphase_ops import *
from qphase_ops import perform as base_perform

def perform(w, data):
    if data.get('op') == 'predict' and data.get('confirm') == 'qvbank':
        assert w.A == 5 and data['version'] == 4
        assert data['attention_backend'] == 'cudnn'
        import qvbank
        return qvbank.run(w, data)
    return base_perform(w, data)
