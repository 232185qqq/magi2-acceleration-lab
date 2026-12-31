"""V26. Resolve fine moving contours only in the wide shot.

Use the same raw decode throughout. Do not allow a temporal reference to
cross a split or to pull details from a partly blended frame. Give the
first clean frame after the detected split its own encoding reference.
"""
import hashlib
import json
from qreveal import lift
from qstrand import hold
from qfinish import Path,sys,main
from qplate import correct


def split(source):
    record=json.loads(source.with_suffix('.edges.json').read_text('utf8'))
    assert record['sha']==hashlib.sha256(source.read_bytes()).hexdigest()
    edit=record['transition']
    assert not edit.get('unresolved')
    k=edit['index']
    mixed=edit.get('overlap') or []
    start=min([k]+mixed)
    after=max([k]+[t+1 for t in mixed])
    assert 60<start<=after<205 and (after-start)<=15
    return start,after


def build(start,after):
    def connected(j):
        return j<start or j>after
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        if not connected(index): back=None
        if not connected(index+1): forward=None
        if not connected(index-1): link_l=None
        if not connected(index+2): link_r=None
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            weight=min(1.,max(0.,(start-1-index)/4.))
            if weight:
                proposal=lift(cur,left,right,back,forward,y,guide,guard,linear,stable,skin)
                y=y+weight*(proposal-y)
            return y,uv
        return correct(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,polish=finish)
    return render


if __name__=='__main__':
    p=Path(sys.argv[1])
    a,b=split(p)
    main(p,Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=build(a,b),method='two-shot-contours-v26',
         five=True,crf=5,indexed=True,independent_at=b)
