"""CPU-only equivalence tests for startup and its error paths."""
from startup_layout import initial, layout, checked_host

disk = list(range(20, 38))
gpu, host, stream = initial(disk)
assert gpu == list(range(20,28)) and host == list(range(28,33))
assert stream == list(range(33,38))
final_host, final_stream = layout(disk,gpu[:3])
early = initial(disk,True)
assert early == (gpu[:3], final_host, final_stream)
assert final_host == [25,27,30,32,35]
assert sorted(sum(early,[])) == disk
assert len(gpu+host)+len(set(final_host)-set(host))==16
assert len(early[0]+early[1])==8
for bad in [list(range(2,20)), [], disk[:-1], disk[::-1], [20]*18]:
    try:
        initial(bad,True)
    except ValueError:
        pass
    else:
        raise AssertionError('Bad layout accepted')

for ok, net in [(True,0),(False,0),(True,1024)]:
    def reader(path, index, buf, pool, *, online, verified):
        assert path=='mock' and index==25 and not online and verified is None
        for j,t in enumerate(buf):
            t[0]=j+1
        return {'hash_ok':ok,'download':net}
    try:
        result=checked_host('mock',25,[1]*6,allocate=bytearray,reader=reader,pool=None)
    except IOError:
        assert not ok or net
    else:
        assert ok and not net and [p[0] for p in result]==[1,2,3,4,5,6]
print('Direct layout matches 3 GPU / 5 host / 10 streamed experts. Local verification and default path checked.')
