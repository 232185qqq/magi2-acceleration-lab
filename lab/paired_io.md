# Paired expert prefetch · 双缓冲预取实验

[English](#english) · [简体中文](#中文) · [Run guide](audio.md)

## English

This opt-in experiment changes **when** the two staging buffers read expert weights. It preserves the eight-step schedule, resolution, frame rate, reference conditioning, LoRA strength, precision guards and Wan / EAR output paths. Production defaults remain unchanged. No new GPU test or perceptual quality claim is included.

Use `--paired-io` together with `--direct-layout --hybrid` in a **fresh working directory**, only when your GPU is idle. The option is scoped to the V3 eight-step path. To revert, omit `--paired-io` on a new run. The following is an offline plan, not a render.

```bash
python lab/replay.py q07-low8 --direct-layout --hybrid --paired-io
python lab/paired_io_test.py
python tools/replay_reads.py /path/to/original/timing.json
python tools/compare_av.py /path/to/baseline /path/to/candidate
```

| Placement | Previous | Paired |
|---|---|---|
| GPU | 20, 21, 22 | 22, 26, 34 |
| Additional host blocks | 25, 27, 30, 32, 35 | 23, 27, 30, 31, 35 |
| Stream | 23, 24, 26, 28, 29, 31, 33, 34, 36, 37 | 20, 21, 24, 25, 28, 29, 32, 33, 36, 37 |

The remaining 18 host blocks stay put. Each buffer has four layer indices between successive uses. The first two reads still share a single local worker. The change leaves the existing file ranges and concurrency limits intact. If the expert cache grows after step two, only the verified prefix can be reused until the larger slot has passed integrity checks. A corrupt hit still forces a verified reread.

### What the replay measures

The replay uses the original per-slot service durations, spreads non-wait sampling time evenly over 40 blocks, and advances each slot only after its previous consumer returns. It simulates two pending reads across steps. Timing is sensitive to per-layer costs and I/O contention. The loader can start the first two reads before the first forward call, which the simulation does not credit. For 188 and 250 frames, the following reference rows are **offline timing estimates**, not new renders or speedup measurements.

| Frames | Historical sampling | Measured wait | Replayed original wait | Replayed paired wait | Modeled difference |
|---:|---:|---:|---:|---:|---:|
| 188 | 1245.89 s | 226.50 s | 202.37 s | 124.11 s | 78.27 s |
| 250 | 1637.20 s | 66.49 s | 56.03 s | 1.58 s | 54.45 s |

Figures are independently rounded. The simulation already underestimates the observed wait. No improvement from increased cache size is assumed. The 188-frame run targets 451.2 s for a one-minute-per-output-second budget. Even subtracting all measured blocking would leave 1019.39 s of sampling if everything else stayed constant.

### Quality gate

Use the same input hashes, seed, software, model, attention precision, cache limit and device for both runs. Each run directory must contain `timing.json`, `av-wall.json`, `audio.json`, `wan-av.mp4` and `native.wav`. The comparison checks export receipts, decoded frames, decoded AAC, original WAV samples and the recorded final latent digests. It rejects mismatched conditions and withholds speedup ratios on content differences. A difference is not automatically a degradation. It requires investigation before any rollout. The CPU hook test checks all 36 expert identities on each of eight steps and cleanup at all 40 simulated interruption points.

## 中文

仅在新任务中把 `--paired-io` 与 `--direct-layout --hybrid` 一起使用。该实验把两个缓冲区各自负责的读取位置每隔四层排一次。改变预取顺序和权重位置，保留相同的模型、输入、采样步数、精度保护、音视频解码和网络并发数。扩容时只复用已校验的部分，新增长度必须重新填充并验证。关闭此选项即可恢复原预取布局。

表中 78.27 秒和 54.45 秒来自历史记录离线回放。按原有每次读取耗时计算，假设每个模型块的计算时间相等。回放也低估了原方案的真实等待，因此不能把这两个数作为实测节省。没有启动新的云端生成。

在独立目录用完全相同的输入、种子、设备和其他参数做测试。使用上方 compare_av.py 检查逐帧视频、AAC、原始波形以及两份记录里的音视频潜变量摘要。输入不匹配或任一内容有差异时，不报告通过的提速倍数。未验证新方案前保留原生产配置。

[License and attachment](../licenses/MAGI-LICENSE) · [NOTICE](../NOTICE)
