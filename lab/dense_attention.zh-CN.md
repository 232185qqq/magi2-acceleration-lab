# 全注意力优化实验

[English](dense_attention.md) · [单卡与音频环境](audio.zh-CN.md) · [CPU 局部测试数据](../results/dense-cpu.json)

这组实验只用于新建的 V3 八步任务。默认仍走原来的同步路径。保留全注意力、逐步精度策略、误差检查、输入、采样步数、LoRA 强度、解码器及声音。不启用稀疏注意力或跳步。**尚未在目标 GPU 上验证提速和成片一致性。不要替换正在出片的生产环境。**

| 参数 | 作用 |
|---|---|
| `--attention-mode standard` | 原有同步路径，作为对照 |
| `--attention-mode write` | 在独立 FP32 临时块内完成乘法，减少门控输出和 FP8 打包的中间读写 |
| `--attention-mode ahead` | 首步完成第一次 BF16 调用后，提前准备 FP8 执行计划 |
| `--attention-mode both` | 两项单独验证通过后，再测试组合 |

## 数值与并发保护

写回仍按 4096 行分块，保持原 FP32 门控计算，不改写输入。有限 BF16 输入按原 FP8 比例缩放后，最大幅度约 444，在 448 范围内，实验路径省去一次重复截断。使用前在当前设备逐字节核对代表性张量，失败即停止该试验。逐层误差保护和 BF16 回退仍保留。

提前准备时只传张量形状、步幅、数据类型及设备信息。后台线程单独创建句柄。等线程结束且全部元信息一致才接管，形状变化或可恢复的准备错误会退回原同步构建。新视频子进程单独开启 FROST 选项。驱动、编译、首次执行、线程调度都可能造成首次调用慢，不能将全部差额直接算作提速。查看 timing.json 中的 attention_mode、attention_write_check 和 attention_build。后者记录构建、实际等待或回退情况。

## 测试

以下命令在仓库根目录运行。前两项需 PyTorch，默认 CPU。记录的 CPU 结果使用两个线程，只测转换操作，不包含注意力矩阵计算、读盘或视频生成。第一次尝试混合类型直接输出在 CPU 上变慢，已舍弃。

```bash
python -B lab/dense_cpu_check.py
python -B lab/dense_conversion_bench.py --tokens 8193 --rounds 9
python -B tools/attention_trace.py 已完成任务目录
python lab/attention_device_check.py --tokens 181967
```

最后一条只打印计划。只有独立、空闲且显存空闲超过 93 GiB 的兼容 SM120 设备获准测试时，才可为最后一条加上 `--execute --report probe.json`。该单独测试在同一启用 FROST 的进程中，对比合成张量的打包字节、输出、归一化统计和门控数据。不能据此判定真实成片一致。

完整出片对照须从同一版代码分别启动 standard 和一个候选模式。保持同样的种子、输入、缓存和其他配置。用 tools/compare_av.py 检查解码画面、AAC、原声及最终音视频潜变量摘要。任一不同先查原因，不切入生产。用 tools/attention_trace.py 查看耗时，区分冷启动和预热后的速度，注意力计时和数据搬运可能重叠。

[许可及附件](../licenses/MAGI-LICENSE) · [NOTICE](../NOTICE)
