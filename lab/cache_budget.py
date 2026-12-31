"""Select a bounded, verified rolling cache for the V3 path."""
def slab_mib(valid_tokens, total_gib, free_gib, peak_gib, requested):
    if min(total_gib, free_gib, peak_gib) < 0 or free_gib > total_gib:
        raise ValueError('invalid memory counters')
    if requested not in (128, 256, 384, 512):
        raise ValueError('unsupported cache size')
    # The default path retains the original limits. Only explicitly enabled,
    # shorter sequences get the lower, conservative working-set estimate.
    short = requested > 128 and 0 < valid_tokens <= 180000
    baseline = max(83.0 if short else 88.5, peak_gib)
    for size in (512,384,256,128):
        if size <= requested and total_gib - baseline >= 5.1 + size/128 and free_gib > 7 + size/128:
            return size
    return 0


def growth_mib(current, requested, total, free, reserved, peak_reserved, peak_allocated):
    """Size after one full-precision and one mixed step. All counters in GiB.

    A replacement needs its entire size free before the old bank is released.
    Treat other clients' current usage as unavailable at peak as well.
    """
    from math import isfinite
    choices = (128, 256, 384, 512)
    if current not in choices or requested not in choices or requested <= current:
        return current
    vals = total, free, reserved, peak_reserved, peak_allocated
    if any(not isfinite(v) or v < 0 for v in vals):
        return current
    if not (reserved <= peak_reserved <= total and peak_allocated <= peak_reserved
            and free <= total and reserved >= current/128):
        return current
    external = max(0., total - free - reserved)
    headroom = total - external - peak_reserved
    for size in reversed(choices):
        if current < size <= requested and free > 7 + size/128 and headroom >= 6.1 + (size-current)/128:
            return size
    return current
