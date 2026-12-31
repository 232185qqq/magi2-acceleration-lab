"""Exercise first-step allocation and safe fallbacks with simulated driver counters."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch
from qguard_test import stub


def exercise():
    gib=1<<30
    log=[]
    def alloc(shape, **kwargs):
        log.append(shape[1]>>20)
        if shape[1] > maximum[0]<<20:
            raise MemoryError()
        return shape
    class Base:
        def prepare(self,gpu):
            assert gpu==3
    maximum=[512]
    cuda=NS(get_device_properties=lambda _:NS(total_memory=int(95.59*gib)),
            mem_get_info=lambda:(35*gib,int(95.59*gib)),
            get_device_name=lambda _:'NVIDIA RTX PRO 6000 Blackwell Server Edition',
            memory_reserved=lambda:60*gib,max_memory_reserved=lambda:61*gib,
            max_memory_allocated=lambda:59*gib,OutOfMemoryError=MemoryError,
            Stream=lambda:NS(wait_stream=lambda s:None),current_stream=lambda:None,
            empty_cache=lambda:None)
    mocks={'qwide_io':stub('qwide_io',Wide=Base),
           'ring_io':stub('ring_io',disk_read=None,bounds=None),
           'mixed_io':stub('mixed_io',source=None,checksum=None),
           'torch':stub('torch',cuda=cuda,uint8=object(),empty=alloc)}
    with patch.dict(sys.modules,mocks):
        from qguard_io import Bank
    def start(limit,elastic=True,online=True,frames=188,cap=512):
        log.clear()
        maximum[0]=limit
        b=object.__new__(Bank)
        b.w=NS(avail=lambda:24,A=5,report=lambda *args:None)
        b.ids=tuple(range(10))
        b.extra_local=0
        b.requested_slab=cap
        b.frame_count=frames
        b.elastic=elastic
        b.valid_tokens=181967
        b.online=online
        b.budget=NS()
        b.slab=0
        b.prepare(3)
        return b.slab>>20,list(log)
    assert start(512,False)==(128,[128])
    assert start(512)==(512,[512])
    assert start(512,cap=768)==(512,[512])
    assert start(256)==(256,[512,384,256])
    assert start(0)==(0,[512,384,256,128])
    assert start(512,online=False)==(0,[])
    assert start(512,frames=250)==(128,[128])
    root=Path(__file__).resolve().parents[1]
    args=[sys.executable,'-B',str(root/'lab/new_scene.py'),str(root/'prompts/R07.txt'),
          str(root/'references/court/elf.png'),str(root/'references/court/arcade.png')]
    for extra,valid in [(['--elastic-cache'],False),(['--hybrid','--cache-mib','768'],False),
                        (['--hybrid','--cache-mib','768','--elastic-cache'],True)]:
        r=subprocess.run(args+extra,capture_output=True)
        assert (r.returncode==0)==valid
    print('Initial capacity: production unchanged, optional short profile, OOM ladder, CLI guards OK')

if __name__=='__main__':
    exercise()
