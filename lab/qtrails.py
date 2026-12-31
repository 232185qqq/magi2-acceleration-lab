"""Compare contour thickness on identical moving edges in processed decodes.

Choose edges on the unprocessed clip only. Estimate motion across the line
normal; tangential motion is not expected to blur a straight edge. Keep the
same positions, normals and endpoints to measure every variant of that clip.
"""
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

cv.setNumThreads(2)


def points(a, b):
    low = cv.GaussianBlur(a, (0, 0), .78)
    x = cv.Sobel(low, -1, 1, 0, scale=.125)
    y = cv.Sobel(low, -1, 0, 1, scale=.125)
    length = cv.magnitude(x, y)
    p, q, r = [cv.blur(v, (7, 7)) for v in (x*x, y*y, x*y)]
    mask = (length > 7.) & (length < 56.) & (length == cv.dilate(length, None))
    mask &= cv.magnitude(p-q, 2.*r) > .83*(p+q)
    mask[:9] = mask[-9:] = mask[:, :9] = mask[:, -9:] = False
    iy, ix = np.nonzero(mask)
    if ix.size < 8:
        return None
    mag = length[iy, ix]
    ux, uy = x[iy, ix]/mag, y[iy, ix]/mag
    distance = np.arange(-6, 6.1, .20, dtype='f')[None, :]
    mx = ix.astype('f')[:, None]+ux[:, None]*distance
    my = iy.astype('f')[:, None]+uy[:, None]*distance
    raw = cv.remap(a, mx, my, cv.INTER_LINEAR)
    l = raw[:, :6].mean(1)
    h = raw[:, -6:].mean(1)
    span = h-l
    selected = (l > 10.) & (h < 245.) & (span > 35.)
    selected &= np.abs(np.diff(raw, axis=1)).sum(1) < 1.14*span
    if not selected.any():
        return None
    # Sparse trajectories with a forward/backward consistency filter.
    here = np.column_stack((ix[selected], iy[selected])).astype('f')
    opts = dict(winSize=(21, 21), maxLevel=3,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 18, .01))
    z, status, err = cv.calcOpticalFlowPyrLK(a.astype('uint8'), b, here, None, **opts)
    check, status2, _ = cv.calcOpticalFlowPyrLK(b, a.astype('uint8'), z, None, **opts)
    n = np.sum((z-here)*np.column_stack((ux[selected], uy[selected])), axis=1)
    passed = (np.linalg.norm(check-here, axis=1)<1.05) & (status[:, 0]>0)
    passed &= (status2[:, 0]>0) & (err[:, 0]<14.)
    ids = np.flatnonzero(selected)[passed]
    if len(ids) == 0:
        return None
    return mx[ids], my[ids], l[ids, None], span[ids, None], np.abs(n[passed])


def assess(ims, guides):
    mx, my, low, span, pace = guides
    tests = []
    for im in ims:
        pix = cv.remap(im.astype('f'), mx, my, cv.INTER_LINEAR)
        # A colour grade can change the local black and white levels. Measure
        # both at the same physical endpoints in each clip before comparing
        # the transition. The selection of edges still comes from raw only.
        a, b = pix[:, :6].mean(1, keepdims=True), pix[:, -6:].mean(1, keepdims=True)
        lines = (pix-a)/np.maximum(b-a, 1.)
        x = np.maximum.accumulate(np.clip(lines, 0, 1), axis=1)

        def cross(k):
            j = np.clip((x >= k).argmax(axis=1), 1, x.shape[1]-1)
            i = np.arange(len(x))
            u, v = x[i, j-1], x[i, j]
            loc = .20*(j-1+np.clip((k-u)/np.maximum(v-u, .0001), 0., 1.))
            return np.where(x[:, -1]<k, 12., loc)

        w = cross(.90)-cross(.10)
        halo = np.maximum(0., np.maximum(-lines.min(1), lines.max(1)-1.))
        tests.append(np.column_stack((w, halo, (b-a)[:,0]/span[:,0])))
    m = np.column_stack([pace]+tests)
    return m[(m[:, 1]>1.) & (m[:, 1]<8.)]


def measure(paths):
    assert len(paths) > 1 and paths[0].stem.endswith('-wan')
    cut = json.loads(paths[0].with_suffix('.edges.json').read_text())['transition'].get('index', 125)
    caps = [cv.VideoCapture(str(p)) for p in paths]
    selected = set(range(4, cut-9, 4)) | set(range(cut+11, 248, 4))
    blocks = {'wide': [], 'close': []}
    for n in range(250):
        for cap in caps:
            assert cap.grab()
        if n in selected:
            ims = [cv.cvtColor(c.retrieve()[1], cv.COLOR_BGR2GRAY) for c in caps]
        elif n-1 in selected:
            mesh = points(ims[0].astype('f'), cv.cvtColor(caps[0].retrieve()[1], cv.COLOR_BGR2GRAY))
            if mesh is not None:
                blocks['wide' if n<cut else 'close'].append(assess(ims, mesh))
    for cap in caps:
        cap.release()
    result = {'method':'paired-normalized-v2','sources': [p.name for p in paths], 'cut': cut, 'groups': {}}
    for section, blocks_of_edges in blocks.items():
        if not blocks_of_edges:
            continue
        m = np.concatenate(blocks_of_edges)
        for kind, sel in [('still', m[:, 0]<1.), ('moving', m[:, 0]>3.5)]:
            if sel.sum() < 75:
                continue
            name = section+'-'+kind
            data = {'count': int(sel.sum())}
            for i, p in enumerate(paths):
                width, halo, contrast = m[sel, 1+3*i:4+3*i].T
                data[p.stem.split('-')[-1]] = {
                    'thickness': round(float(np.median(width)), 4),
                    'relative': round(float(np.median(width/m[sel, 1])), 4),
                    'contrast': round(float(np.median(contrast)), 4),
                    'weak_fraction': round(float(np.mean(contrast<.5)), 5),
                    'halo95': round(float(np.percentile(halo, 95)), 4)}
            result['groups'][name] = data
            print(name, data['count'], [(k,v['thickness'],v['halo95']) for k,v in data.items() if k!='count'])
    paths[-1].with_suffix('.trails.json').write_text(json.dumps(result, indent=1), encoding='utf-8')


if __name__ == '__main__':
    measure([Path(x) for x in sys.argv[1:]])
