"""Expert placement shared by cold startup and the streaming sampler."""

def layout(disk, gpu, normal=False):
    all_disk=sorted(disk)
    assert len(set(all_disk))==len(all_disk)==18
    assert sorted(gpu)==all_disk[:3]
    tail=all_disk[3:]
    assert tail==list(range(tail[0],tail[0]+15))
    blocks=([5,6,7,8,9] if normal else [2,4,7,9,12])
    host=[tail[i] for i in blocks]
    stream=[i for i in tail if i not in host]
    if not normal:
        assert all(y-x>=3 for x,y in zip(stream,stream[2:]))
    return host,stream


def initial(disk, direct=False):
    disk = list(disk)
    if len(disk) != 18 or disk != list(range(disk[0], disk[0]+18)):
        raise ValueError("Expected 18 contiguous disk experts")
    if not direct:
        return disk[:8], disk[8:13], disk[13:]
    if disk[0] != 20:
        raise ValueError("Direct placement requires the accelerated profile")
    gpu = disk[:3]
    host, stream = layout(disk, gpu)
    return gpu, host, stream


def checked_host(path, index, views, *, allocate, reader, pool):
    """Fill each host tensor directly from the original local file."""
    target = tuple(allocate(t) for t in views)
    result = reader(path, index, target, pool, online=False, verified=None)
    if not result['hash_ok'] or result['download']:
        raise IOError("Expected verified local data")
    return target
