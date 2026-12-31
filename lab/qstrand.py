"""V23. Separate directional mid-frequency relief and unstructured patches.

Use the original unsharpened guide to locate thin structures with a consistent
normal across two scales. Never straighten moving lines, fill missing detail,
or transport an edge across a frame. Apply constant quantization at export.
"""
from qchroma import polish
from qplate import Path,sys,cv,np,main,correct,g,box,clip


def response(y):
    a = g(y,.72)
    b = g(a,1.12)
    x,y = cv.Sobel(a,-1,1,0,scale=.125),cv.Sobel(a,-1,0,1,scale=.125)
    u,v = cv.Sobel(b,-1,1,0,scale=.125),cv.Sobel(b,-1,0,1,scale=.125)
    ix, iy, ixy = box(x*x,5), box(y*y,5), box(x*y,5)
    strength = ix+iy
    aligned = cv.magnitude(ix-iy,2.*ixy)/(strength+.29)
    same = clip((box(x*u+y*v,5)-1.)/(strength+.75))
    return a,b,aligned,strength,same


def hold(y,uv,guide,skin,soft,stable,guard,linear):
    y,uv = polish(y,uv,guide,skin,soft,stable,guard,linear)
    a,b,aligned,strength,agree = response(guide)
    # High slope, small slope, islands and coherent strokes need distinct rules.
    # The residual is bounded by both local values, as well as a global cap.
    line = clip((aligned-.34)*1.85)*clip(agree*1.82)
    emphasis = (line*guard*(.28+.72*stable)/(1.+np.square(strength/86.)))
    stroke = a-b
    raw = g(emphasis,.93)*stroke*.61
    low,high = cv.erode(y,None),cv.dilate(y,None)
    room = np.where(raw>0., high-y,y-low)
    response_cap = np.minimum(1.75,.04+.44*room)
    inc = raw/np.sqrt(1.+np.square(raw/response_cap))
    # Locally flat region with ripple at two spatial scales. Respect line
    # support even in low-contrast strands and reflections.
    l = g(y,.86)
    m = g(l,2.44)
    patch = l-m
    detail = y-l
    local = box(patch*patch,7)
    plain = (1.-.86*aligned)*soft*(.57+.43*skin)*(1.-.83*guard)
    flat = g(plain/(1.+np.square(local/7.1)),1.03)
    dec = (.52*detail+.30*patch)*flat
    return np.clip(y+inc,low,high)-dec/np.sqrt(1.+np.square(dec/1.47)),uv


def render(*args):
    return correct(*args,polish=hold)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=render,method='line-and-surface-v23',five=True,steady_qp=10)
