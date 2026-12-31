"""V12. Continuous daylight tone curve for the V3 courtyard trial.

Apply only once, after the V11 detail pass, in the same YUV buffer. The
calibration is constant across shots. No other video, no subject masks.
"""
from qrelief import main,Path,sys,relief,cv,np,clip,small,large,g
from qveil import bands

def curve(delta):
    # Smooth lower and upper knees, preserving the centre of the range.
    sh=87.-delta
    hi=delta-183.
    return (1.14-.046*(delta-116.)+
            .051*(sh+np.sqrt(sh*sh+21.*21.))-
            .095*(hi+np.sqrt(hi*hi+21.*21.)))

def daylight(y,uv):
    base=small(y)
    point=curve(y)
    # On fine lines use the immediate surround to avoid reducing local
    # contrast. Bound the difference so hard silhouettes stay clean.
    surround=large(curve(g(base,1.70)))
    yc=y+point+.61*np.clip(surround-point,-1.55,1.55)
    u,v=cv.split(uv-128.)
    cool=clip((-v+1.8)/13.)*clip((u+8.)/14.)
    sat=.865-.099*cool+.028*clip(v/17.)
    wb=clip((base-21.)/42.)*clip((230.-base)/45.)
    uv=128.+cv.merge((sat*u-1.70*wb,sat*v+2.15*wb))
    return np.clip(yc,16.,235.),np.clip(uv,16.,240.)

def light(*args):
    return relief(*args,finish=bands,grade=daylight)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),
         int(sys.argv[5]),int(sys.argv[6]),cleaner=light,method='daylight-v12',five=True)
