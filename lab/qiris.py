"""V36. Small edge correction for contours with a consistent local axis.

Magnitude, direction and shape all come from the central frame. The
unsharpened colour and wide diffuse areas of V35 remain untouched.
"""
from functools import partial
from qsatin import dual,Path,sys,build,cv,np,g,box,clip,mag
from qstrand import response


def edge(y,guide,skin):
    a,b,alignment,power,agreement=response(guide)
    grain=a-b
    contrast=box(grain*grain,5)
    support=clip((alignment-.26)/.47)*clip(agreement*1.60)
    trust=clip((contrast-.38)/2.7)*clip((power-2.1)/7.8)
    # Favour long strands and really small, thin details. Don't make the
    # smooth cheek or shadows look chiselled under hard point lighting.
    narrow=clip((contrast/(power+.01)-.018)/.052)
    mask=g((.46+.54*support)*trust*(.38+.62*narrow),.73)
    soft=(.67+.33*narrow)*(1.-.14*skin)
    boost=mask*soft*(.73*grain+.38*(guide-a))
    lo,hi=cv.erode(y,None),cv.dilate(y,None)
    room=np.where(boost<0.,y-lo,hi-y)
    cap=np.minimum(1.95,.45*room+.01)
    return y+boost/np.sqrt(1.+np.square(boost/cap))


if __name__=='__main__':
    dual(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),builder=partial(build,edge=edge),method='paired-fine-v36')
