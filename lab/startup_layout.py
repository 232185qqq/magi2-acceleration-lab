"""Expert placement shared by cold startup and the streaming sampler."""

# Slots alternate. Each slot serves its next layer four blocks later.
PAIRED_GPU = (22, 26, 34)
PAIRED_STREAM = (20, 21, 24, 25, 28, 29, 32, 33, 36, 37)


def layout(disk, gpu, normal=False, *, paired=False):
    all_disk=sorted(disk)
    assert len(set(all_disk))==len(all_disk)==18
    if paired:
        if normal or all_disk != list(range(20, 38)) or tuple(gpu) != PAIRED_GPU:
            raise ValueError("Paired prefetch requires its exact direct placement")
        host = sorted(set(all_disk) - set(gpu) - set(PAIRED_STREAM))
        return host, list(PAIRED_STREAM)
    assert sorted(gpu)==all_disk[:3]
    tail=all_disk[3:]
    assert tail==list(range(tail[0],tail[0]+15))
    blocks=([5,6,7,8,9] if normal else [2,4,7,9,12])
    host=[tail[i] for i in blocks]
    stream=[i for i in tail if i not in host]
    if not normal:
        assert all(y-x>=3 for x,y in zip(stream,stream[2:]))
    return host,stream


def initial(disk, direct=False, *, paired=False):
    disk = list(disk)
    if len(disk) != 18 or disk != list(range(disk[0], disk[0]+18)):
        raise ValueError("Expected 18 contiguous disk experts")
    if paired and not direct:
        raise ValueError("Paired prefetch requires direct startup")
    if not direct:
        return disk[:8], disk[8:13], disk[13:]
    if disk[0] != 20:
        raise ValueError("Direct placement requires the accelerated profile")
    gpu = list(PAIRED_GPU) if paired else disk[:3]
    host, stream = layout(disk, gpu, paired=paired)
    return gpu, host, stream


def checked_host(path, index, views, *, allocate, reader, pool):
    """Fill each host tensor directly from the original local file."""
    target = tuple(allocate(t) for t in views)
    result = reader(path, index, target, pool, online=False, verified=None)
    if not result['hash_ok'] or result['download']:
        raise IOError("Expected verified local data")
    return target
