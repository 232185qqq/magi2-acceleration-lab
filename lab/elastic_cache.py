"""CPU bookkeeping for lossless cache growth. No model or CUDA imports."""
from math import isfinite


def extension_sizes(current, requested, total, free, reserved, peak_reserved, peak_allocated):
    """Return supported next capacities, largest first. Inputs in GiB, result in MiB.

    Keep at least seven GiB free even at the prior high-water mark. Both
    current and peak use external consumption from this instant. Never shrink a
    live bank. The original bank stays in place if every additional slab fails.
    """
    choices=(128,256,384,512,640,768)
    if current not in choices or requested not in choices or requested<=current:
        return ()
    if not all(isfinite(x) and x>=0 for x in
               (total,free,reserved,peak_reserved,peak_allocated)):
        return ()
    if not (0 < free <= total and current/128 <= reserved <= peak_reserved <= total
            and current/128 <= peak_allocated <= peak_reserved):
        return ()
    external=max(0.,total-free-reserved)
    available=min(free,total-peak_reserved-external)
    return tuple(size for size in reversed(choices)
                 if current<size<=requested and available >= 7.125+(size-current)/128)


def spans(capacities, length, start=0):
    """Map a contiguous verified range onto one or two disjoint allocations."""
    if not (0 <= start <= length <= sum(capacities)) or any(n<=0 for n in capacities):
        raise ValueError("Invalid cache extent")
    offset=0
    for i,n in enumerate(capacities):
        left=max(start,offset)
        right=min(offset+n,length)
        if left<right:
            yield i, left-offset, left, right-left
        offset+=n


def overlap_copy(executor, copy, read):
    """A failed local read must not leave a writer touching the next slot."""
    future=executor.submit(copy)
    try:
        read()
    finally:
        future.result()


def initial_sizes(tokens, frames, total, free, reserved, peak_reserved, peak_allocated,
                  requested, *, pro6000):
    """Starting sizes for the optional elastic path. No change to production defaults.

    Measured 188-frame runs fit near 81 GiB allocated with a 1 GiB bank.
    Allow a conservative 83.5 GiB working set before the bank on that shape.
    Reject any inconsistent counter snapshot and retain the long-run floor
    for uncalibrated shapes. Initial bank size never exceeds 4 GiB.
    """
    if requested not in (128,256,384,512,640,768):
        raise ValueError('invalid cache cap')
    vals=(total, free, reserved, peak_reserved, peak_allocated)
    if any(not isfinite(v) or v<0 for v in vals):
        return ()
    if not (0 < free <= total and reserved <= peak_reserved <= total and peak_allocated<=peak_reserved):
        return ()
    calibrated=(pro6000 and frames==188 and 172800<tokens<=182000 and total>=95.5)
    # Leave the production admission rule intact for larger inputs and other GPUs.
    if not calibrated:
        from cache_budget import slab_mib
        limit=slab_mib(tokens,total,free,peak_allocated,min(requested,512))
    else:
        external=max(0.,total-free-reserved)
        headroom=min(free,total-external-max(83.5,peak_reserved))
        limit=max((x for x in (128,256,384,512)
                   if x<=requested and headroom>=7.125+x/128),default=0)
    return tuple(x for x in (512,384,256,128) if x<=limit)
