"""Offline replay of the two-slot hybrid loader, with no GPU or model downloads.

Read service times are held fixed by slot and step. Uniform compute within
each step is a simplifying assumption. This cannot predict CUDA performance.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lab'))
from startup_layout import initial


def trace(data):
    rows = []
    _, _, baseline = initial(range(20, 38), True)
    if data.get("stream") != baseline or data.get("steps") != 8:
        raise ValueError("Expected a baseline V3 eight-step run with 10 streamed layers")
    for r in data['rows']:
        waits, work = float(r['wait']), float(r['seconds'])
        times = [float(t['total_s']) for t in r['hybrid']]
        if len(times) != 10 or not all(math.isfinite(t) and t >= 0 for t in [*times, waits, work]) or waits > work:
            raise ValueError("Invalid or missing loader timings")
        if not all(t.get('online') and not t.get('recovered') for t in r['hybrid'][2:]):
            raise ValueError("Cannot model local fallback with hybrid timing")
        rows.append((work - waits, waits, times))
    if not 1 <= len(rows) <= 8:
        raise ValueError("No usable timings")
    return rows


def replay(rows, indices, *, scale=1.0):
    if len(indices) != 10 or sorted(set(indices)) != list(indices):
        raise ValueError("Expected ten ordered streamed blocks")
    # Two local reads on a single worker, later slots in independent workers.
    # The last two hooks in step j submit local slots for j+1.
    local_tail = rows[0][2][0] + rows[0][2][1]
    ready = [rows[0][2][0], local_tail]
    now = 0.0
    delays = []
    for j, (compute, _, reads) in enumerate(rows):
        layer_s = compute * scale / 40
        blocked = 0.0
        pos = 0
        for k, layer in enumerate(indices):
            bank = k % 2
            now += (layer - pos) * layer_s
            wait = max(0.0, ready[bank] - now)
            blocked += wait
            now += wait + layer_s
            pos = layer + 1
            if k + 2 < len(indices):
                ready[bank] = now + reads[k + 2]
            elif j + 1 < len(rows):
                local_tail = max(local_tail, now) + rows[j + 1][2][bank]
                ready[bank] = local_tail
        now += (40 - pos) * layer_s
        delays.append(blocked)
    return delays


def summary(data):
    rows = trace(data)
    observed = sum(w for _,w,_ in rows)
    total = sum(c+w for c,w,_ in rows)
    before, after = [initial(range(20,38), True, paired=p)[2] for p in (False,True)]
    def case(scale):
        old = sum(replay(rows, before, scale=scale))
        new = sum(replay(rows, after, scale=scale))
        return dict(baseline_wait_s=round(old,2),paired_wait_s=round(new,2),
                    modeled_difference_s=round(old-new,2))
    return dict(steps=len(rows),measured_sampling_s=round(total,2),measured_wait_s=round(observed,2),
                replay=case(1),sensitivity_compute_minus_10pct=case(.9),
                sensitivity_compute_plus_10pct=case(1.1),
                warning="Offline trace estimate only. Actual overlap, per-layer cost and contention can change.")


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('timing',type=Path)
    print(json.dumps(summary(json.loads(parser.parse_args().timing.read_text(encoding='utf-8-sig'))),indent=2))
