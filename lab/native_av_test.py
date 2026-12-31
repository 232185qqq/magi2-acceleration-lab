"""Offline mux test: uses unpitched test noise, no model, account or GPU."""
import subprocess as sp
import tempfile
from pathlib import Path
import numpy as np
import native_av as av

for frames in (188,250):
    n=frames*44100//25
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        sp.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i',f'color=black:s=160x90:r=25:d={frames/25}',
                '-c:v','libx264','-pix_fmt','yuv420p',str(folder/'wan.mp4')],check=True)
        for bad in (np.zeros((n,2)),np.full((n,2),np.nan),np.ones((n,1))):
            try:av.mux(folder,bad)
            except ValueError:pass
            else:raise AssertionError('Bad audio accepted')
        rng=np.random.default_rng(52)
        x=rng.normal(0,0.025,(n,2)).astype('f')
        stats=av.mux(folder,x)
        assert stats['video_unchanged'] and stats['channels']==2
        try:av.mux(folder,x)
        except FileExistsError:pass
        else:raise AssertionError('Existing files would be overwritten')
        print(f'PASS AAC stereo 44100Hz, {frames} video frames identical, timing, silence, NaN, channels, overwrite')
