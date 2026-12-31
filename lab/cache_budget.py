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
