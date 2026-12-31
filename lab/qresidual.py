"""Test a guarded last-step correction on a saved, finished 8-step sample.

Use an earlier prediction of the same clean state to identify the final
innovation. Suppress a portion of this innovation only in reliable areas.
Never alter a temporal boundary, the original sample, or its provenance.
Works a plane at a time in host memory, with no neural network in this file.
"""
import numpy as np


def energy(a):
    return np.mean(a*a,axis=0)


def taper(s,low,high):
    t=np.clip((s-low)/(high-low),0.,1.)
    return 1.-t*t*(3.-2.*t)


def correct(final,earlier,cut_first,cut_last,*,strength=.45,max_step=.024):
    assert final.shape==earlier.shape and final.ndim==4 and final.shape[0]==48
    assert final.dtype==earlier.dtype==np.float32
    assert 0.<strength<=.65 and .001<=max_step<=.035
    count=final.shape[1]
    assert 0<cut_first<=cut_last<count
    assert np.isfinite(final).all() and np.isfinite(earlier).all()
    result=final.copy()
    bounds=set(range(max(0,cut_first-2),min(count,cut_last+3)))
    bounds.update([0,count-1])
    changes=[]
    coverage=[]
    limited=0
    # Away from the edit, treat short-range time and four-connected space
    # separately. Distances are measured in the mean of two denoised outputs.
    for i in range(count):
        if i in bounds:
            continue
        centre=final[:,i]
        delta=centre-earlier[:,i]
        guide=centre-.5*delta
        spatial=np.zeros_like(delta)
        coherent=np.zeros_like(delta)
        support=np.zeros_like(delta[0])
        for axis in (1,2):
            for j in (-1,1):
                diff=np.roll(guide,j,axis)-guide
                w=taper(energy(diff),.23**2,.68**2)
                spatial+=w*(delta-np.roll(delta,j,axis))
                coherent-=w*diff
                support+=w
        div=np.maximum(support,1.)
        spatial/=div
        coherent/=div
        left=final[:,i-1]-earlier[:,i-1]
        right=final[:,i+1]-earlier[:,i+1]
        time_residual=delta-.5*(left+right)
        u=guide-(final[:,i-1]-.5*left)
        v=guide-(final[:,i+1]-.5*right)
        still=taper(np.maximum(energy(u),energy(v)),.21**2,.65**2)
        # A real edge or moving highlight appears in both state estimates.
        # Preserve the component of the correction parallel to this structure.
        def orthogonal(component,signal):
            projection=np.mean(component*signal,axis=0)/(energy(signal)+.0025)
            return component-signal*projection
        innovation=.58*orthogonal(time_residual,.5*(u+v))+.42*orthogonal(spatial,coherent)
        reliable=still*np.clip((support-1.)/2.3,0.,1.)
        # Avoid removing detail on cells where the two difference operators
        # disagree or the current innovation is intentionally large.
        agreement=np.mean(spatial*time_residual,axis=0)
        confidence=np.clip(2.*agreement/(energy(spatial)+energy(time_residual)+.002),0.,1.)
        magnitude=taper(energy(delta),.135**2,.25**2)
        amount=strength*reliable*confidence*magnitude
        move=innovation*amount
        move[:,0,:]=move[:,-1,:]=move[:,:,0]=move[:,:,-1]=0.
        # Saturate the correction per position and enforce a second cap
        # independently for every temporal plane, including dark regions.
        scale=np.maximum(energy(centre),.12**2)
        move/=np.sqrt(1.+energy(move)/(.045**2*scale))
        ratio=float(np.sqrt(np.mean(move*move)/max(float(np.mean(centre*centre)),.12**2)))
        if ratio>max_step:
            move*=max_step/ratio
            limited+=1
        result[:,i]=centre-move
        changes.append(float(np.sqrt(np.mean(move*move)/max(float(np.mean(centre*centre)),.12**2))))
        coverage.append(float(np.mean(amount>.02)))
    assert changes and max(changes)<=max_step+1e-6 and np.isfinite(result).all()
    assert all(np.array_equal(result[:,j],final[:,j]) for j in bounds)
    return result,dict(method='final-innovation-v1',strength=strength,limit=max_step,
                       protected=sorted(bounds),limited=limited,peak=max(changes),
                       median=float(np.median(changes)),coverage=float(np.mean(coverage)))
