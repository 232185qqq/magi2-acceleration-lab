"""V20. Stabilise small, flat colour fields with a luma-guided chroma estimate.

Y remains exactly the V19 estimate. The two opponent colour planes are
estimated at their actual sample density; no colour preset, relighting or
reference transfer. Exclude saturated details and narrow colour transitions.
"""
from qplate import Path, sys, cv, np, main, correct, g, box, small, clip


def guided(y, uv, n):
    mean = box(y,n)
    variance = np.maximum(box(y*y,n) - mean*mean, 0.)
    color = box(uv,n)
    covariance = box(y[...,None]*uv,n) - mean[...,None]*color
    slope = covariance/(variance[...,None]+13.6)
    level = color-mean[...,None]*slope
    estimate = box(slope,n)*y[...,None]+box(level,n)
    return estimate, variance


def polish(y, uv, guide, skin, soft, stable, guard, linear):
    luma = small(guide)
    local, fine_var = guided(luma,uv,7)
    broad, var = guided(luma,uv,13)
    quiet = small(g(.30+.70*soft,1.6))
    warm = small(g(skin,2.5))
    not_line = small(g(1.-.79*linear*stable*guard,1.34))
    high = uv-local
    medium = local-broad
    # Chroma edges need not be co-located with a large luma change.
    # Check an independent structural threshold in the colour domain.
    power = g(np.square(high).sum(-1),.83)
    broad_power = g(np.square(medium).sum(-1),1.54)
    surface = g(uv, .87)
    cx = cv.Sobel(surface,-1,1,0,scale=.125)
    cy = cv.Sobel(surface,-1,0,1,scale=.125)
    rim = cv.dilate((cx*cx+cy*cy).sum(-1),None)
    trust = quiet*not_line*(.58+.42*warm)/(1.+np.square(rim/5.8))
    a = trust/(1.+power/6.7)/(1.+fine_var/174.)
    b = trust/(1.+broad_power/3.8)/(1.+var/136.)
    correction = .67*a[...,None]*high + .43*b[...,None]*medium
    return y, uv-correction/np.sqrt(1.+np.square(correction/2.4))


def render(*args):
    return correct(*args,polish=polish)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='chroma-guided-v20',five=True)
