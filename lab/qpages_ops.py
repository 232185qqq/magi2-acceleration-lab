"""Bound the private host cache without changing a single byte of model data.

Only the four smaller scale/offset arrays can use existing file-backed storage.
The packed 4-bit matrices stay resident. All substitutions are checked byte
for byte before a source pointer is changed. The inference reader, number of
slots, and low memory guards remain unchanged.
"""
import gc
import time
from qphase_ops import *
from qphase_ops import perform as base_perform


def use_pages(w, i):
    from head_pipeline import packed
    assert w.A == 5 and w.pipe.src is None and w.avail() > 15
    assert len(w.sources) == 23 and i in w.host and i not in w.stream
    path = w.paths[i]
    assert path == w.P / ('experts-%02d.safetensors' % i)
    assert path.is_file() and not path.is_symlink()
    meta = path.stat()
    ref = packed(path, i)
    previous = w.sources[i]
    assert len(previous) == len(ref) == 6
    keep = list(previous)
    size = 0
    for j in (1, 2, 4, 5):
        a, b = previous[j], ref[j]
        assert a.device.type == b.device.type == 'cpu'
        assert a.shape == b.shape and a.dtype == b.dtype
        assert a.is_contiguous() and b.is_contiguous()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        keep[j] = b
        size += b.nbytes
    now = path.stat()
    assert (meta.st_ino, meta.st_size, meta.st_mtime_ns) == (now.st_ino, now.st_size, now.st_mtime_ns)
    assert 64 << 20 <= size <= 1024 << 20
    assert w.sources[i] is previous and w.pipe.src is None
    w.sources[i] = tuple(keep)
    return size


def ensure_pages(w):
    records = getattr(w, 'qscale_pages', {})
    start = time.monotonic()
    before = w.avail()
    for i in (25, 35, 30):
        if w.avail() >= 17.46:
            break
        if i in records:
            assert id(w.sources[i]) == records[i][0]
            continue
        size = use_pages(w, i)
        records[i] = (id(w.sources[i]), size)
        w.qscale_pages = records
        gc.collect()
        time.sleep(.4)
        w.report('verified mapped scales', i, size >> 20, w.avail())
    w.report('verified reader GiB', before, w.avail(), 'sec', round(time.monotonic()-start, 3))
    assert w.avail() > 17.1


def perform(w, data):
    if data.get('op') == 'predict' and data.get('confirm') == 'qpages':
        assert w.A == 5 and data['version'] in (3, 4)
        assert not (w.R / 'pause').exists() and time.time() < data['deadline'] <= (time.time()+86400)
        ensure_pages(w)
        if data['version'] == 3:
            import qrenew
            return qrenew.run(w, dict(data, confirm='qrenew'))
        import qfourmix
        return qfourmix.run(w, dict(data, confirm='qfourmix'))
    return base_perform(w, data)
