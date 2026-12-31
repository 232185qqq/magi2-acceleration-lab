"""Synthetic limits for the V40 high-frequency filter; no GPU or source clip."""
import cv2 as cv
import numpy as np
from qclear import W, H, N, LUT, frame, filter_wide
cv.setNumThreads(2)
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
assert np.all(np.diff(LUT)>=0)

def make(y):
    raw=np.concatenate((y.ravel(),np.full(N//2,128,'uint8')))
    return frame(raw.tobytes())

def filtered(left,center,right,strength):
    out=filter_wide(left,center,right,dis,0.,strength)
    assert len(out)==N*3//2
    return np.frombuffer(out,'uint8')[:N].reshape(H,W).astype('f')

rng=np.random.default_rng(14)
a=make(np.clip(rng.normal(110,2,(H,W)),16,235).astype('uint8'))
b=make(np.clip(rng.normal(110,2,(H,W)),16,235).astype('uint8'))
c=make(np.clip(rng.normal(110,2,(H,W)),16,235).astype('uint8'))
assert np.array_equal(filtered(a,b,c,0.),b[0])
assert np.array_equal(filtered(None,b,None,1.15),b[0])
new=filtered(a,b,c,1.15)
assert new.std()<b[0].std() and np.max(np.abs(new-b[0]))<=3
dark=make(np.full((H,W),20,'uint8'))
assert np.array_equal(filtered(dark,b,dark,1.15),b[0])
print('V40 verified monotonic curve, identity, limits, attenuation and cut guard')
