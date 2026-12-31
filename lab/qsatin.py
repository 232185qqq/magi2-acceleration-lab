"""V35. Soft gradients and fine chroma correction with decoder agreement.

Resolve subpixel disagreement first. Use no local contrast enhancement in
diffuse areas. Never change angular geometry, frame rate, or shot timing.
"""
from qdual import dual,Path,sys,limit
from qlinen import build as restrained,cv,np,g,box,clip,mag,small,large


def build(first,last,*,edge=None,rest=None):
    base=restrained(first,last,planes=True)
    def render(*args,index):
        luma,c,bias=base(*args,index=index)
        # Only use the initial, unfiltered planes for luma detail. The
        # low-frequency estimate stays aligned with the present exposure.
        frame=args[0]
        y,uv=frame.y,frame.uv
        a=g(y,.85)
        band=a-g(a,2.2)
        high=y-a
        energy=box(band*band,7)
        strength=clip((5.7-mag(a))/4.5)/(1.+np.square(energy/9.))
        cb,cr=cv.split(uv)
        skin=large(g(clip((cr-128.)/9.)*clip((145.-cb)/18.),1.2))
        soft=g(strength*(.47+.53*skin),1.4)
        # Avoid counting a reduction already made by the temporal filter.
        want=soft*(.65*high+.31*band)
        existing=y-luma
        remaining=np.sign(want)*cv.max(np.abs(want)-existing*np.sign(want),0.)
        result=luma-limit(remaining,1.46)
        if edge is not None:
            result=edge(result,y,skin)
        risk=small(soft*skin)
        dc=c-g(c,1.26)
        colour=c-limit(.54*risk[...,None]*dc,1.32)
        if rest is not None and (index<first-2 or index>=last+2):
            result,colour=rest(result,colour,skin,*args)
        raw=b''.join(np.rint(np.clip(p,0.,255.)).astype('uint8').tobytes()
                     for p in (result,colour[:,:,0],colour[:,:,1]))
        return raw,float(abs(result-y).mean()),float(abs(colour-uv).mean()),bias
    return render


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=build,method='paired-gradients-v35')
