"""A damped multistep experiment for rectified-flow video prediction.

The reference Euler update and all audio timesteps are left unchanged. Optional
video correction uses only the last two model predictions, no training examples,
external reference frames, CFG pass, or interpolation between output frames.
"""
import math


def weight(prev, now, nxt, gain):
    assert 0 <= nxt < now <= 1 and 0 <= gain <= .4
    if prev is None or prev >= 1. or nxt == 0. or not gain:
        return 0.
    assert now < prev
    def logsnr(s):
        return math.log1p(-s) - math.log(s)
    ratio = (logsnr(nxt)-logsnr(now)) / (logsnr(now)-logsnr(prev))
    return (1. - nxt / now) * min(.39, gain * ratio)


class Correction:
    def __init__(self, schedule, gain=.22, max_change=.025):
        self.times = tuple(float(t) for t in schedule)
        assert self.times[0] == 1 and self.times[-1] == 0
        assert all(t2<t1 for t1, t2 in zip(self.times,self.times[1:]))
        self.gain = float(gain)
        self.bound = float(max_change)
        assert 0. <= self.gain <= .40 and .001 <= self.bound <= .04
        self.previous = self.time = None
        self.rows = []

    def predict(self, video, velocity, j):
        assert video.shape == velocity.shape and len(video.shape)==4
        t, s = self.times[j:j+2]
        factor = weight(self.time, t, s, self.gain)
        # Treat the first prediction after an Euler checkpoint as fresh history.
        # The last step always projects directly to model output.
        if s == 0. or not self.gain:
            self.rows.append(dict(i=j, factor=0., relative_rms=0.))
            self.previous = None
            return None
        x0 = video - velocity * t
        correction = None
        row = dict(i=j, factor=factor, relative_rms=0.)
        if factor:
            diff = x0 - self.previous
            rms = lambda v:(v.square().mean(dim=(0,2,3),keepdim=True)+1.e-12).sqrt()
            target = rms(x0).clamp_min(.05)
            proposal = diff * factor
            # Bound the correction for each latent frame independently. Reject
            # overshoot at sharp scene boundaries and never mix temporal planes.
            attenuation = (target * self.bound / rms(proposal)).clamp_max(1.)
            correction = (proposal * attenuation).clamp(-.15,.15)
            peak = (rms(correction)/target).amax().item()
            assert math.isfinite(peak) and peak <= self.bound + 5.e-5
            row.update(relative_rms=peak, rms_change=rms(diff).mean().item(),
                       min_attenuation=attenuation.amin().item())
        self.rows.append(row)
        self.time = t
        self.previous = x0
        return correction

    def apply(self, advance, c, j, out):
        dv=out[:c.v,:48].T.reshape_as(c.video).float()
        delta=self.predict(c.video,dv,j)
        advance(c,j,out,j+1)
        if delta is not None:
            c.video = c.video + delta
            assert c.video.isfinite().all()
