# V40 · 拱廊远景

[English](wide-v40.en.md) · **简体中文**

[5 秒三栏原尺寸局部对比](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-wide-comparison.mp4) · [10 秒 V40B 成片](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-clear40b.mp4) · [10 秒较轻处理 V40A](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-clear40.mp4)

同一个 R07 的两条底片。左栏原生 16 步，中栏 V3 8 步 0.65，右栏是对中栏做 V40B 后期。上排看整幅光线，中排看石柱与城堡，下排看水面。三栏底片的画面和运镜有细微差异，判断后期效果请对比中栏和右栏。

## 实测

V40A 在本机用时 14.67 秒，V40B 用时 16.58 秒，均包含解码、处理、编码、拼接及逐帧校验。两版都复用 31 分 24 秒生成的底片。V40B 对应完整折算时间约 31 分 41 秒。

| 区域 | 原生 16 | 加速 8 | V40A | V40B | B 相对加速 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 远塔 | 0.764 | 0.775 | 0.759 | 0.741 | −4.4% |
| 石柱 | 1.546 | 1.595 | 1.525 | 1.498 | −6.1% |
| 水面 | 0.858 | 0.932 | 0.865 | 0.842 | −9.7% |
| 亮部 | 1.064 | 1.070 | 1.017 | 0.992 | −7.3% |
| 面部 | 0.730 | 0.791 | 0.791 | 0.791 | 0% |

表中是 [compare.py](../tools/compare.py) 的运动补偿后高频帧差均值。它受运动估计误差、水流、压缩和对比度影响，低于原生也不能说明画质超过原生。水面高频细节均值从 1.454 降到 1.352，原生为 1.283。请在全屏下确认是否接受纹理变化。

## 处理范围

- 只处理前 125 帧。先把相邻帧对齐，依照局部误差限制高频修正。亮度曲线取自本镜头前 75 帧的分布统计，减轻暗部偏青和高光过硬，保留高饱和蝶翼。没有把原生画面混入加速版。
- 从第 125 帧的切镜关键帧开始直接复制视频流。比较解码后的全部 125 帧，近景完全一致。
- 参数只针对 R07 这个镜头做过匹配，尚未在其他场景验证。不能修正模型生成的轮廓、动作和遮挡错误。
- V41 是另一个生成端试验，单独调整最后几步的 LoRA 强度和混合精度。上表不包含 V41。

## 复现

从[样片页](../examples/README.md)获取 `q07-low8-wan.mp4`，使用空的输出路径。依赖 Python、NumPy、OpenCV、FFmpeg 和 ffprobe。

```bash
python lab/qclear_test.py
python lab/qclear.py scratch/q07-low8-wan.mp4 scratch/q07-clear40.mp4
python lab/qclear.py scratch/q07-low8-wan.mp4 scratch/q07-clear40b.mp4 --tone 1 --strength 1.15
python tools/compare.py scratch/q07-low8-wan.mp4 scratch/q07-clear40.mp4 scratch/q07-clear40b.mp4
```

文件 SHA-256 见[校验表](wide-v40.sha256)。模型及生成素材限非商业使用，参阅 [MAGI 许可及附件](../licenses/MAGI-LICENSE) 与 [NOTICE](../NOTICE)。
