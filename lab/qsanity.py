"""Local checks of the five-frame filter using a synthetic signal and true cuts."""
import numpy as np
import cv2 as cv
from qfinish import Picture,small,pair,parse
from qstack import stack
from qfacet import restore
cv.setNumThreads(2)
H,W=720,1280
yy,xx=np.mgrid[:H,:W].astype('f')
uv=np.full((360,640,2),128.,'f')
def make(y):
    return Picture(y.copy(),uv.copy(),small(y).astype(np.uint8))
def zero():
    return np.zeros((360,640,2),'f')
def render(a,b,c,d,e):
    k=(zero(),zero())
    r=stack(c,b,d,k,k,1.06,1.11,a,e,k,k)
    return parse(r[0])
scene=make(np.full((H,W),115.,'f'))
nextshot=make(np.full((H,W),185.,'f'))
assert pair(scene,nextshot) is None
k=(zero(),zero())
assert stack(scene,scene,nextshot,k,None,1.06,1.11,scene,nextshot,k,k)[0]==restore(scene,scene,nextshot,k,None,1.06,1.11)[0]
assert stack(nextshot,scene,nextshot,None,k,1.06,1.11,scene,nextshot,k,k)[0]==restore(nextshot,scene,nextshot,None,k,1.06,1.11)[0]
fixed=render(*[scene]*5)
assert np.array_equal(fixed.y,scene.y) and np.array_equal(fixed.uv,uv)
gradient=[make(np.full((H,W),n,'f')) for n in range(113,118)]
assert np.array_equal(render(*gradient).y,scene.y)
pattern=np.cos(xx*.21)*np.cos(yy*.17)
frames=[make(np.rint(115.+pattern*n)) for n in [-3,0,3,0,-3]]
before=np.std(frames[2].y)
result=render(*frames)
after=np.std(result.y)
assert after<.88*before
assert len(result.y)==720 and np.isfinite(result.y).all()
print('constant, exposure ramp, hard cuts and 4-frame signal pass',float(before),float(after))
