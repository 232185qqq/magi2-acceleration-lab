# 原片与复现

[English](README.en.md) · **简体中文**

[在线播放全版本对比](https://232185qqq.github.io/magi2-acceleration-lab/zh/) · [下载完整 MP4](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/MAGI-2-all-versions-1440p.mp4) · [章节表](../docs/chapters.json)

全片 9 分 50 秒，59 章，2560 × 1440，25 fps，源片为 720p。下载文件共 816,829,059 字节，SHA-256 为 `603cba83e72d9553eb4a03fe9493d258fb852e20b3939e39279b182e23f0d719`。以下校验和样片复现只需要另附的 8 条视频。

[直接看 R07 左右对照](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/R07-native16-vs-v3-low8.mp4) · [下载全部 8 个样片](https://github.com/232185qqq/magi2-acceleration-lab/releases/tag/v1.0.0) · [文件摘要](assets.json)

R07 有原生、两档加速、追加一次修正共四条 Wan 原片，另有一条对照。R08 包含同一结果的 Wan 解码、Turbo 解码和处理版。全部为无声研究样片。仓库内的 [r16.mp4](r16.mp4) 是另一次 432p 实验。

在仓库根目录执行以下 Bash 命令。需要 Python 3.11+、NumPy、OpenCV、FFmpeg、ffprobe 及 libx264。下载不需要 GPU。

```bash
mkdir -p scratch
cp examples/q08-head9.json scratch/
url=https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0
for name in R07-native16-vs-v3-low8 q07-native16-wan q07-low8-wan q07-mix8-wan q07-wash9-wan q08-head9-wan q08-head9-turbo q08-head9-glint; do
  curl -fL "$url/$name.mp4" -o "scratch/$name.mp4" || exit 1
done
python tools/check.py --samples scratch
python tools/compare.py scratch/q07-*-wan.mp4
python lab/qedges.py scratch/q08-head9-wan.mp4
python lab/qglint.py scratch/q08-head9-wan.mp4 scratch/result.mp4 1.09 1.26 0 250
```

R07 测量第 0–74 帧的远塔、柱廊、水面和亮部，以及第 155–234 帧的脸部和近景。与[原记录](../results/R07-regions.txt)对照时请结合动态画面判断。运动补偿残差同时受运动、遮挡、压缩和真实纹理变化影响，不能直接视为噪声强度。

R08 在第 123 帧检测到切镜。请保留两个解码文件和 JSON 的对应命名。本次复跑的 250 帧结果与发布的 glint 文件逐字节相同。换用不同版本的编码器时，输出摘要可能不同。
