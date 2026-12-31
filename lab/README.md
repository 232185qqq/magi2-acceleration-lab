# 单卡复现实验

[English](README.en.md) · **简体中文**

只想看画质差异可先看[样片与离线复现](../examples/README.md)。以下入口提供四组 R07 实验。其他脚本记录研发过程，部分依赖中间张量、设备或曾用的运行环境，不保证能单独运行。

## 检查输入

在仓库根目录运行。计划模式仅读取本地文件并核对两张图和提示词的 SHA-256。

```bash
python tools/check.py
python lab/replay.py q07-native16
python lab/replay.py q07-low8
python lab/replay.py q07-mix8
python lab/replay.py q07-wash9
```

原生组采用布局 4，加速组采用布局 5。数字仅表示专家分区和执行路径。两组分别用一张卡，不需要双机连接。wash9 会重新执行 low8，再从中间结果增加一次修正。R16 的合步实验另见[权重说明](../weights/README.md)。

## 准备已有 Linux 推理环境

- 请先阅读[模型许可](../licenses/MAGI-LICENSE)及 [NOTICE](../NOTICE)。本项目没有包含基座、VAE、文本编码器、第三方 LoRA 或云端资源申请工具。
- 实验使用 RTX PRO 6000 96 GB。入口会检查可见 GPU 只有一张，空闲显存超过 93 GiB。建议主机内存至少 192 GiB，预留完整模型及中间文件的本地高速盘空间。首次执行前请检查可用内存及磁盘。
- 参考环境为 Python 3.12、PyTorch 2.15.0+cu134、Transformers 5.19.0、[SGLang 参考提交](https://github.com/sgl-project/sglang/tree/5da14ce723b7c3ac6b996e5ebdb27ebdaaa38546)。依赖包括 safetensors、requests、NumPy、OpenCV、FFmpeg 含 libx264 和对应版本的 CUDA 注意力依赖。加速布局还会导入 cudnn（nvidia-cudnn-frontend）。此处记录实验环境，未在全新机器上重装验证。
- 按上游说明准备 [RadixArk INT4 V1](https://huggingface.co/RadixArk/MAGI-2-INT4/tree/f40a2bb8c427bf91c435bab9a0bdda5f8ce08f21/v1/MAGI-2-int4/base) 与配套组件。保留原始分片名。目录结构如下，仅列出主要检查项。

```text
lab/model/
  base/           model.safetensors.index.json、完整基座与 36 个专家分片
  text_encoder/   model.safetensors.index.json、配置、词表和完整权重
  vae/            Wan2.2_VAE.pth
  turbo_vae/      配套快速解码器
```

预检会核对专家文件大小，请另外与可信上游核对模型摘要。加速组从仓库根目录下载适配器。原生组无需此步骤。

```bash
python tools/fetch_dmd2.py both --dest lab/single_v2
python tools/fetch_dmd2.py both --dest lab/single_v2 --verify-only
```

## 加速组的注意力预检

在现有空闲 GPU 上执行。三个测试会测量当前设备的误差、速度和回退行为，并在 single_v2 下写入设备测试结果。换硬件或更新依赖后请用新的工作目录进行测试。不要把其他机器的 JSON 复制过来。

```bash
cd lab
mkdir -p -m 700 single_v2
python qattn_full.py
python qfrost.py 235785 fp8 bf16
python qmix_test.py
python -c "import qmix_attn as q; print(q.ready([1,2,3,4,5],.075)); q.close()"
cd ..
```

验证未通过时先检查 cuDNN、显存及版本。V41 的试验入口是 `python lab/qclear_trial.py q07-low8`，默认仅打印方案。与 low8 相比，最后三步强度降到 0.52、0.32、0.12，最后两步停用 FP8。与 [V40 的后期处理](../results/wide-v40.md) 可独立测试。

## 实际运行

以下命令将使用本机 GPU。在仅本人可写的工作目录中运行，不要同时启动多个任务。选择上面四个名称之一。

```bash
cd lab
export SGLANG_MAGI2_BASE_TIER=gptq_int4
export SGLANG_BUILD_RUST_EXTS=none
python replay.py q07-low8 --execute --minutes 120
```

- 默认从本地完整分片映射和预取。选用 `--hybrid` 时允许从公开仓库分段读取专家，仍需完整本地文件。请留意网络流量。
- 时间预算从输入编码后开始计算，不能作为整机硬超时。目录中已有 `single_v2/pause` 会阻止启动。
- 结果位于 `single_v2/<运行标识>/<实验名>/`。先看 `timing.json` 与 `wan.mp4`，另有快速解码结果 `clip.mp4`。记录具体软件和硬件版本后再与历史计时比较。
- 发布版把原来的常驻服务整理为单次本机入口，离线检查与计划模式通过。公开版尚未在新 GPU 上重跑全流程。读盘布局、注意力内核及初始化路径都会影响耗时。
