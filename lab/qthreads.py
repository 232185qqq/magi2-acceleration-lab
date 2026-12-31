"""V32. Keep only verifiable detail that has been attenuated by V31.

Changes are restricted to the close shot, never to an edit or a single
blink. The two aligned neighbours vote on sign, orientation and amplitude.
Only a bounded amount of the *current frame's* verified detail can return.
"""
from qdual import dual,Path,sys
from qporcelain import soft_light
from qplanes import build as wide
from qfibre import guides,subband
from qplate import correct
from qstrand import hold
from qfinish import cv,np,g,box,clip,large


def detail(cur,left,right,back,forward,y,stable,linear):
    if back is None or forward is None:
        return y
    a,_,al=guides(cur,left,back)
    b,_,ar=guides(cur,right,forward)
    f=subband(cur.y)
    u=subband(y)
    signal=(a+b)*.5
    ea,eb,ef=(box(t*t,5) for t in (a,b,f))
    corr=2.*box(a*b,5)/(ea+eb+.035)
    pair=2.*box(signal*f,5)/(box(signal*signal,5)+ef+.035)
    conf=clip((corr-.48)/.36)*clip((pair-.55)/.33)
    trust=large(np.sqrt(al*ar))*conf*(.55+.45*stable)
    # Do not restore sensor grain, smooth slopes or the rim of a strong
    # edge. A matched pore or a hair can survive at lower patch energies.
    area=clip((ef-.062)/.31)/(1.+np.square(ef/7.4))
    strength=g(area*trust*(.70+.30*linear),.69)
    sign=np.sign(f)
    common=np.minimum(np.abs(f),1.13*np.minimum(np.abs(a),np.abs(b)))
    common*=clip(a*b*5.)*clip(f*signal*5.)
    missing=np.maximum(0.,common-u*sign)
    inc=sign*np.minimum(missing,common)*strength
    return y+inc/np.sqrt(1.+np.square(inc/.78))


def build(start,after):
    base=wide(start,after)
    def render(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r,*,index):
        args=(cur,left,right,back,forward,strength,clarity,far_l,far_r,link_l,link_r)
        if index<after+2:
            return base(*args,index=index)
        def finish(y,uv,guide,skin,soft,stable,guard,linear):
            y,uv=hold(y,uv,guide,skin,soft,stable,guard,linear)
            want=soft_light(cur.y,y,skin,linear,stable,relief=1.,matte=.32)
            clean=y+min(1.,(index-after-1)/3.)*(want-y)
            return detail(cur,left,right,back,forward,clean,stable,linear),uv
        return correct(*args,polish=finish)
    return render


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=build,method='paired-texture-limit-v32')
