# 可选的原生声音导出和直接加载

[English](audio.md) · [先准备单卡环境](README.md)

原来的 59 章对比片仍为无声版本，历史计时不变。这两个功能可单独使用，不包含私人素材、模型权重、账号或云端入口。

## 使用声音

按[原有 GPU 指南](README.md)准备 Linux、完整权重、LoRA 和注意力预检。按上游使用条件取得 [EAR VAE](https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093) 的 `pretrained_weight/ear_vae_44k.pyt`，保留相对目录放在 `lab/model/ear_vae/` 下。准备命令只在缺失时下载 [MAGI-2](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c) 的 672 字节音频归一化参数，并核对两个文件的 SHA-256。

```bash
cd lab
python native_av.py --prepare
python native_av.py --probe
python native_av_test.py
```

GPU 探针用零潜变量检查立体声解码。CPU 测试使用临时黑画面和测试噪声，检查音轨时长、声道数、非静音、视频数据完整性和防覆盖。它们不能证明音质和口型效果。

在仓库根目录的 scratch 中放入 UTF-8 提示词、人物 PNG、场景 PNG。下列命令在 lab 目录运行。首次只看计划。实际执行时使用同一种子可以复用参数。

```bash
python new_scene.py ../scratch/prompt.txt ../scratch/person.png ../scratch/location.png --seed 12345
export SGLANG_MAGI2_BASE_TIER=gptq_int4
export SGLANG_BUILD_RUST_EXTS=none
python new_scene.py ../scratch/prompt.txt ../scratch/person.png ../scratch/location.png --seed 12345 --execute
```

第二条 Python 命令会实际消耗 GPU 时间。默认双参考、无首尾帧，720p、25 帧每秒、10 秒、DMD2 V3 0.65、8 步。视频子进程退出后加载 EAR，得到 44.1 kHz 立体声并与视频无损复用封装。如果只需重试声音导出，在没有已有音频输出的目录运行 `python native_av.py --run single_v2/运行编号/q-av8`。必须保留本次任务的音视频潜变量和 Wan 视频。只有旧无声 MP4 无法恢复原生声音。

- 成片为 wan-av.mp4，原生波形为 native.wav。校验指定帧数、双声道、时长、视频包和非静音。
- av-wall.json 包含启动、视频推理和音频处理，不含搭环境和预下载模型。audio.json 保存声音校验结果及用时。
- attention.json 用 CUDA 事件记录每层注意力调用时间，含精度检查，可能与其他工作重叠，不能再与采样总时间相加。

## 跳过重复加载

```bash
python replay.py q07-low8 --direct-layout
python startup_layout_test.py
```

new_scene.py 和两个 V3 八步复现实验支持追加 `--direct-layout`。去掉该参数恢复旧流程。原生 16 步和分支复用方案不接受该参数。

原模式加载 8 个 GPU 专家块、5 个主机内存块，再释放 5 个 GPU 块、替换 3 个内存块。新模式直接加载显存中的 20–22 和主机中的 25、27、30、32、35。另有 18 个常驻块和 10 个流式读取位置不变。新路径复用本地 SHA-256 校验，少加载 8 个完整专家分片，约 56.37 GB 逻辑读取量。系统缓存会影响物理读盘量。采样期间仍需流式读取。

已通过离线布局和异常路径检查。直接加载尚无完整 GPU 对照计时，不承诺加速比例。对照时保持输入、种子、硬件、缓存条件和注意力设置一致。遵守[模型协议及附件](../licenses/MAGI-LICENSE)与 [NOTICE](../NOTICE)。

## 采样与缓存实验

在 new_scene.py 命令后加 `--frames 188`，在 25 fps 下得到 7.52 秒。模型生成 48 个视频潜帧，解码器交付的 190 帧中只保留前 188 帧。立体声同步保留前 331632 个采样点。默认仍为 250 帧。

`--hybrid --cache-mib 512` 允许在充足显存下为后八个流式层分别缓存最多 512 MiB。本机默认 128 MiB。按序列长度、可用显存、预估峰值和已测峰值自动降低上限。短序列不超过 18 万个位置时才使用较低的工作集估计。每步最多多命中 3 GiB 的本地数据，首步需要填充。网络范围、下载线程数、摘要检查和异常回退保持不变。查看 timing.json 下的 bank.chunk_MiB 和每步等待时间，不能从命中量直接推算耗时。

混合读取若开始时未达到申请上限，第 2 步完成后会再检查一次显存峰值、空闲空间及其他进程占用。只在预取队列仅剩下一步的两个本地读取时尝试扩容。分配失败保留原缓存，扩容时保留已验证部分，新增长度要重新填充并校验。请查 bank.history 中的每层实际容量，以及 rows[].hybrid[].cache_MiB 中的实际复用量。该扩容路径仅通过离线测试。

### 独立的稀疏注意力微基准

在空闲的兼容 Linux GPU 上使用隔离环境，需匹配的 PyTorch、cuDNN 前端和 comfy-kitchen 0.2.45。运行命令示例为 `python attention_probe.py --tokens 177753 --report scratch-probe.json`。该报告比较同一组人造张量在 BF16、FP8、Spark 40% 与 30% 下的耗时，含布局转换。只测注意力，不读取用户素材。参考 [MAGI-2 ComfyUI 的后端说明](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/f11ff6f3f2950566ed26a1c3c7192b9f974c460b/ATTENTION.md)和 [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen)。

Spark 只按保留比例精算部分块，其他块仍有汇总开销。探针使用近似的零值吸收项。非视频位置移到密集计算前缀。耗时与误差都不能当作整片表现。默认视频采样保持原有混合精度保护，不会启用这条探针。

## RTX PRO 6000 96 GB 单卡探针结果

[每种内核三次计时与抽样误差](../results/attention-synthetic.json) · PyTorch 2.15.0+cu134 · comfy-kitchen 0.2.45。表内为预热后三次单次注意力调用的中位秒数，含布局转换。

| 序列长度 | BF16 | FP8 | Spark 40% | Spark 30% | Spark 30% 相对 FP8 |
|---:|---:|---:|---:|---:|---:|
| 177,753 | 2.647 | 1.547 | 0.890 | 0.718 | 2.16 倍 |
| 235,825 | 4.657 | 2.714 | 1.583 | 1.284 | 2.11 倍 |

合成数据抽样相对 BF16 的 L2 误差，FP8 约为 0.032，Spark 约为 0.49–0.55。该结果还包含吸收项处理和分组的差异，不能直接表示画质。Spark 仍限独立测试，尚无整片提速结论。

[双缓冲预取实验与音视频一致性校验](paired_io.md#中文)

[分段缓存实验与逐层命中报告](elastic_cache.md#中文)

[全注意力独立优化实验](dense_attention.zh-CN.md)
