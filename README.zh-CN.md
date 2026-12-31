# 逐蝶 · MAGI-2 INT4 加速实验

[English](README.md) · **简体中文**

**NVIDIA RTX PRO 6000 96 GB 单卡实测** · MAGI-2 482B MoE · GPTQ INT4 · 720p 源片

[**新增 · V40 远景修正三栏对比**](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-wide-comparison.mp4) · [10 秒 V40B 成片](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-clear40b.mp4) · [画质测量与复现](results/wide-v40.md)

### [▶ 在线播放《逐蝶》全版本对比 · 09:50](https://232185qqq.github.io/magi2-acceleration-lab/zh/)

[![点击观看 59 章完整对比。动图节选第 7 轮远景与近景，完整画质请看视频。](docs/preview.gif)](https://232185qqq.github.io/magi2-acceleration-lab/zh/)

[从头播放](https://232185qqq.github.io/magi2-acceleration-lab/zh/)　·　[01:40 直达第 7 轮](https://232185qqq.github.io/magi2-acceleration-lab/zh/?t=100)　·　[01:46 看人物近景](https://232185qqq.github.io/magi2-acceleration-lab/zh/?t=106)　·　[下载完整 MP4 · 817 MB](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/MAGI-2-all-versions-1440p.mp4)

37 条底片、206 个版本，按 59 个章节对照步数和耗时。上方动图是压缩预览。完整视频将 720p 源片排在 2560 × 1440 画布上，建议全屏比较远塔、水纹、人物发丝和蝶翼。

[下载第 7 轮同步对比视频](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/R07-native16-vs-v3-low8.mp4) · [原片与后期复现素材](https://github.com/232185qqq/magi2-acceleration-lab/releases/tag/v1.0.0) · [实验权重](weights/) · [九轮参数](experiments/runs.json) · [逐次计时](results/timing.csv)

> **非官方研究项目。** R16 是基于 MAGI-2 的修改。模型材料、衍生模型和模型输出仅供非商业使用，商业使用须向 Sand AI 取得单独书面授权。下载、使用或再分发前请阅读并遵守 [MAGI Model Community License v1.0 全文](licenses/MAGI-LICENSE)、附件 1、第三节商用限制、第四节分发条款、第五节第 2 款关于开发其他模型的限制及 [NOTICE](NOTICE)。这些限制同样适用于下游接收者。独立工具代码采用 [MIT](LICENSE)，不包含对模型、图像、视频或第三方材料的额外授权。

| 人物参考 · ref_1 | 场景参考 · ref_2 |
| --- | --- |
| ![白发精灵的正侧背三视图](references/court/elf.png) | ![阳光下的拱廊与浅水庭院](references/court/arcade.png) |

**声音说明**　《逐蝶》720p 样片及中英文合集均无音轨。[采样阶段](lab/quality720.py#L124-L139)同步更新音频和画面的潜变量，但本实验的[导出流程](lab/quality720.py#L36-L91)只解码画面。计时未包含音频波形解码及音视频封装。

[新版八步实验支持原生立体声导出与可选直接加载](lab/audio.zh-CN.md)，验证范围见文档。

## 第 7 轮 · 8 步能省多少时间，画质有何差异？

**测试硬件为 NVIDIA RTX PRO 6000 96 GB。** 两台机器分别进行单卡推理，表内每项时间对应一张卡。

[完整中文提示词](prompts/R07.txt) · 固定种子 `796715211` · 1280 × 720 · 25 fps · 250 帧 · Wan 解码。参考图不绑定到首尾帧。建议先看前 3 秒的石柱、远处城堡和水纹，再看第 6 秒后的发丝、手指和蝶翼。

| 版本 | 10 秒成片用时 | 每秒成片约耗时 | 看原片 |
| --- | ---: | ---: | --- |
| 原生 16 步 | 79 分 14 秒 | 7 分 55 秒 | [A](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-native16-wan.mp4) |
| V3 8 步 · 0.65 | 31 分 24 秒 | 3 分 08 秒 | [B](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-low8-wan.mp4) |
| V3 8 步 · 0.80 | 32 分 00 秒 | 3 分 12 秒 | [C](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-mix8-wan.mp4) |
| V3 8 步后加一次原生修正 | 折算 35 分 29 秒 | 3 分 33 秒 | [D](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-wash9-wan.mp4) |

B 的端到端折算速度约为 A 的 **2.52 倍**。两版近景接近，A 的远景更自然。C 的开场水面细节变化较强。D 在 B 的基础上新增约 5 分 04 秒计算与 Wan 解码，表中还计入了复用步骤和编码。各行包含输入编码、准备、采样和一次 Wan 解码，不含冷启动、模型下载或另跑的 Turbo 解码。原生和加速组的设备实例、注意力实现与读盘安排有差异，不能将全部差异归因于 LoRA。

### 这里有两类不同的加速实验

1. **V3 / V4 双参考图推理。** 使用 [Alissonerdx 上游 DMD2](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras)。这里提供经校验的下载器、逐步调权、分支复用、混合精度保护、专家分层预取和画质检测代码。V3/V4 由上游发布。
2. **[自研 R16 合步实验](weights/README.md)。** [6.3 MB 权重](weights/MAGI2-16to12-R16-v1.safetensors)针对原生 16 步时间表的四个指定位置，实际前向 12 次。[432p 验证片](examples/r16.mp4)中潜变量 RMSE 相比直接跳步降低 2.63%。尚未证明画质提升或两倍加速。它没有参与上面的 720p 试片，不能直接装入通用 LoRA 节点。

## 本地验证

Python 3.11 及以上。第一组命令不下载模型，不需要 GPU。

```bash
git clone https://github.com/232185qqq/magi2-acceleration-lab.git
cd magi2-acceleration-lab
python tools/check.py
python lab/replay.py q07-low8
```

需要实际做后期或复跑 CPU 测试时，请安装 FFmpeg（含 ffprobe、libx264）以及 NumPy、OpenCV。测试使用过 NumPy 2.5.4 与 OpenCV 5.0.0。

```bash
python -m pip install numpy opencv-python-headless
python tools/check.py --cpu
```

- [复跑双解码后期和远近景检查](examples/README.md)，用已生成视频即可。
- [准备上游权重和单卡推理](lab/README.md)，含显存、内存、运行条件和已知限制。
- [下载器](tools/fetch_dmd2.py)以固定版本读取上游 V3 和 V4，分别校验文件长度与 SHA-256。默认不覆盖已有文件。

```bash
python tools/fetch_dmd2.py both --dest lab/single_v2
python tools/fetch_dmd2.py both --dest lab/single_v2 --verify-only
```

## 数据怎么读

| 内容 | 索引 |
| --- | --- |
| 参考图与正向提示 | [10 张参考图](references/) · [提示词](prompts/) · [图像摘要](references/index.json) |
| 4 条前测与九轮正式实验 | [前测](results/pilot.csv) · [33 次完成、4 次未完成](results/timing.csv) |
| 实际时间表、逐步权重、复用关系和注意力 | [实验记录](experiments/runs.json) |
| 不同解码与后期版本 | [206 条去重记录](results/variants.csv) · [116 条后期参数](experiments/finishing.json) |
| 第 7 轮局部测量 | [计算脚本](tools/compare.py) · [按区域列出的数据](results/R07-regions.txt) |

206 个版本来自 37 条有成片的底片，包含重解码、降噪、细节处理和帧率实验。统计总算力时不能把这些版本的完整耗时直接相加。完整合集涵盖全部 206 个版本，其中部分画面会在不同章节重复出现，方便对照。发布页另附 8 条可单独下载的样片。

## 来源与许可范围

- [Sand AI MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 和 [RadixArk GPTQ INT4 V1](https://huggingface.co/RadixArk/MAGI-2-INT4)。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
- 独立编写的下载、核验、画面测量及通用后期软件代码按 MIT 提供。涉及 MAGI 模型材料的修改、适配器和模型专用代码受上游协议约束。R16 修改仅为四组时间门控的低秩速度修正，未打包基座权重。有关实验源代码整理与修改见 [版本记录](CHANGELOG.md)。
- [SGLang](https://github.com/sgl-project/sglang)、Qwen、视频 VAE、上游 LoRA 等组件各自保留原许可。参考图和示例视频为合成研究素材，供本实验对照使用。请勿把生成画面作为真实事件的记录。
