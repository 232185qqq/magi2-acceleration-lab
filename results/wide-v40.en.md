# V40 · Reducing shimmer in the opening shot

[Compare three views](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-wide-comparison.mp4) · [V40A](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-clear40.mp4) · [V40B](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-clear40b.mp4) · [Checksums](wide-v40.sha256) · [简体中文](wide-v40.md)

The three columns show native 16 steps, accelerated 8 steps at strength 0.65 and V40B applied to the middle clip. Watch the middle and right columns to isolate the effect of processing. The rows show the whole shot, distant architecture and water.

V40A added 14.67 seconds on a local machine. V40B added 16.58 seconds. Both include decoding, processing, encoding, joining and frame checks. With the original generation cost of 31m 24s, V40B takes about 31m 41s in total.

| Region | Native 16 | Accelerated 8 | V40A | V40B | V40B vs. accelerated |
|---|---:|---:|---:|---:|---:|
| Towers | 0.764 | 0.775 | 0.759 | 0.741 | −4.4% |
| Pillars | 1.546 | 1.595 | 1.525 | 1.498 | −6.1% |
| Water | 0.858 | 0.932 | 0.865 | 0.842 | −9.7% |
| Highlights | 1.064 | 1.070 | 1.017 | 0.992 | −7.3% |
| Face | 0.730 | 0.791 | 0.791 | 0.791 | 0% |

The metric is mean absolute frame-to-frame change in high-frequency detail after motion compensation. Real motion, contrast, compression and alignment errors affect it. A lower number alone cannot establish better image quality. Mean water detail fell from 1.454 to 1.352, compared with 1.283 in the native clip.

Only the first 125 frames are processed. V40 aligns neighboring frames and limits high-frequency corrections by local error. The tone curve uses distributions from the opening 75 frames to soften highlights and reduce cyan shadows. No native pixels are blended into the accelerated clip. Starting at the cut keyframe (zero-based frame 125), the remaining stream is copied. All 125 decoded close-up frames matched the original accelerated clip.

These parameters were calibrated for this shot. They cannot fix geometry or occlusions. V41 is a separate inference proposal with no finished clip in this release.

## Run locally

Use Python 3.11+, NumPy, OpenCV and FFmpeg with ffprobe and libx264. Start from the repository root, using an empty output directory. The input is from [v1.0.0](https://github.com/232185qqq/magi2-acceleration-lab/releases/tag/v1.0.0).

```bash
mkdir -p scratch
curl -fL https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-low8-wan.mp4 -o scratch/q07-low8-wan.mp4
python lab/qclear_test.py
python lab/qclear.py scratch/q07-low8-wan.mp4 scratch/q07-clear40.mp4
python lab/qclear.py scratch/q07-low8-wan.mp4 scratch/q07-clear40b.mp4 --tone 1 --strength 1.15
python tools/compare.py scratch/q07-low8-wan.mp4 scratch/q07-clear40.mp4 scratch/q07-clear40b.mp4
```

[Model license and attachment](../licenses/MAGI-LICENSE) · [Notice](../NOTICE) · Non-commercial research only.
