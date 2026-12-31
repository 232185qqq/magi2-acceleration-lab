"""Per-family scale for a single verified V3 adapter. Pure functions only."""
import math
import re


def plan(data):
    if data['version']!=3 or data['steps']!=8 or data.get('parent') or data.get('save_at'):
        raise ValueError('require fresh V3 eight step trajectory')
    att=list(data['scales'])
    ffn=list(data['ffn_scales'])
    if min(len(att),len(ffn))!=8 or max(len(att),len(ffn))!=8:
        raise ValueError('weight count')
    for value in att+ffn:
        if type(value) not in (float,int) or not math.isfinite(value) or not 0.<=value<=1.:
            raise ValueError('unsafe strength')
    if max(abs(x-y) for x,y in zip(att,ffn))>.40:
        raise ValueError('too far from control')
    return att,ffn


def group(key):
    match=re.fullmatch(r'block\.layers\.(\d+)\.(attention\.linear_(?:proj|qkv)|mlp\.shared_(?:gate_up|down)_proj)',key)
    if not match or not 2<=int(match.group(1))<=37:
        raise ValueError('unexpected LoRA projection')
    return int(match.group(2).startswith('mlp.'))
