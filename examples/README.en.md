# Compare the original clips without running MAGI-2

[English film](https://232185qqq.github.io/magi2-acceleration-lab/) · [Chapter and panel index](../results/chapters.en.csv) · [简体中文](README.md)

The 59 chapters run for 9m 50s. Each 720p source occupies a panel on a 2560 × 1440 canvas. The first three chapters show full frames above tracked 2× crops. The final three preserve the 24 fps versions. Use the raw clips below for pixel measurements. The GIF and film have been scaled and re-encoded.

## Reproduce the measurements

From the repository root with Python 3.11+, FFmpeg, ffprobe and libx264. The eight files below belong to v1.0.0. The full movie is a separate download. Use an empty scratch directory.

```bash
python -m pip install numpy opencv-python-headless
python tools/check.py --cpu
mkdir scratch
url=https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0
for name in R07-native16-vs-v3-low8 q07-native16-wan q07-low8-wan q07-mix8-wan q07-wash9-wan q08-head9-wan q08-head9-turbo q08-head9-glint; do
  curl -fL "$url/$name.mp4" -o "scratch/$name.mp4" || exit 1
done
python tools/check.py --samples scratch
python tools/compare.py scratch/q07-*-wan.mp4
python lab/qedges.py scratch/q08-head9-wan.mp4
python lab/qglint.py scratch/q08-head9-wan.mp4 scratch/result.mp4 1.09 1.26 0 250
```

R07 measures the towers, pillars, water and highlights on frames 0–74, and the face and close-up on frames 155–234. Compare [the recorded data](../results/R07-regions.txt) against playback. Motion, occlusions, texture and compression can all change the residual.

R08 cuts at frame 123. Keep the Wan and Turbo files together with their original names. The recorded replay reproduced all 250 frames of the released Glint file byte for byte. Different encoder versions can change the checksum.

For a simpler first test, try [V40 on a single clip](../results/wide-v40.en.md).
