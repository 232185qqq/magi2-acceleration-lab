"""Offline byte-for-byte verification with reduced-size test ranges."""
from cache_budget import slab_mib
from qbank_data import split

assert slab_mib(177753, 95.59,40,80.4,512) == 512
assert slab_mib(235825,95.59,40,80.4,512) == 128
assert slab_mib(177753,95.59,40,87.1,512) == 384
assert slab_mib(177753,95.59,40,91,512) == 0
assert slab_mib(177753,95.59,9,76,512) == 128
assert slab_mib(177753,95.59,8,76,512) == 0
assert slab_mib(177753,95.59,30,76,128) == 128
for unit in [16,64,256]:
    raw=memoryview(bytes((x*17)%251 for x in range(12*unit+3)))
    parts=[(0,raw[:8*unit]),(8*unit,raw[8*unit:12*unit]),(12*unit,raw[12*unit:])]
    for k in (0,1,2,3,4):
        n=k*unit//4
        net, disk, cache = split(parts,n,unit)
        assert len(net)==9 and len(cache)==n
        rebuilt=bytearray(len(raw))
        filled=bytearray(len(raw))
        for offset,view in net+disk+[(9*unit,cache)]:
            assert not any(filled[offset:offset+len(view)])
            rebuilt[offset:offset+len(view)]=view
            filled[offset:offset+len(view)]=bytes([1])*len(view)
        assert all(filled) and bytes(rebuilt)==raw
print('Cache budget and data coverage OK, 0/128/256/384/512 MiB layouts')
