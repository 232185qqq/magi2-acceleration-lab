# Dense attention staging experiments

[简体中文](dense_attention.zh-CN.md) · [Audio and single-GPU setup](audio.md) · [CPU measurements](../results/dense-cpu.json)

These changes are opt-in and apply only to new eight-step V3 scenes. They retain full attention, the same per-step and per-layer precision policy, the learned sink, precision checks, conditioning, LoRA scale, frame rate and decoders. No Spark, pruning or token skipping is used. **No GPU speedup or output equivalence has been established for these modes.** Use a separate idle evaluation instance. Do not replace a production runner.

| `--attention-mode` | Purpose |
|---|---|
| `standard` | Original synchronous setup and conversion path. Default. |
| `write` | Multiply into a private FP32 tile before casting to BF16. Pack FP8 with the same per-tensor scale and less intermediate traffic. |
| `ahead` | Prepare a shape-specific cuDNN FP8 graph after the first BF16 call in the first step. |
| `both` | Combine the two options only after checking them independently. |

## What changed

The write path keeps FP32 gate multiplication and the original 4096-row tiles. The input tensor is never overwritten. With finite BF16 inputs the original FP8 scale bounds magnitudes around 444. This stays within the original ±448 clamp. The guarded trial removes the redundant clamp pass. A device fixture checks actual bytes, strides and padding for representative inputs before the write path is used. Failure stops the trial. The existing per-layer checks and BF16 fallback remain active.

The ahead path passes only shape, stride, dtype and device metadata to one helper thread. It creates a dedicated cuDNN handle after foreground initialization. Ownership transfers only after the thread joins and the complete key matches. The sampling thread creates scaling tensors on first use. Shape changes and recoverable setup failures discard the speculative result and use synchronous setup. A run that ends early joins the worker and releases unused resources. See [cuDNN thread safety](https://docs.nvidia.com/cudnn/developer/misc/).

The trial enables the FROST engine flag in its isolated video child. Driver compilation, host scheduling, Python locking or first kernel execution can still dominate a first call. Never count all first-call excess as savings. Check `timing.json` fields `attention_mode`, `attention_write_check`, and `attention_build`. An adopted plan records build time and exposed host wait. Timing does not measure kernel execution inside that wait.

## Tests and interpretation

Run these on CPU with PyTorch installed. The checks cover gaps in fused K/V views, odd lengths, both head counts, partial tiles, padding and every finite BF16 bit pattern. The benchmark measures only conversion operations. It excludes the attention matrix multiplications, model, I/O and rendering.

```bash
python -B lab/dense_cpu_check.py
python -B lab/dense_conversion_bench.py --tokens 4097 --rounds 9
python -B lab/dense_conversion_bench.py --tokens 8193 --rounds 9
python -B tools/attention_trace.py PATH_TO_COMPLETED_RUN
```

The [recorded CPU sample](../results/dense-cpu.json) uses two CPU threads. Ratios are reference time divided by candidate time. CPU speedups do not transfer directly to GPU kernels. A separate attempt using an explicit mixed-dtype output buffer regressed on CPU and was discarded.

The next commands only print plans. To run a hardware check, use an isolated idle SM120 GPU with more than 93 GiB free, the original dependencies, and a fresh report path. Add `--execute --report probe.json` only to the device check. The synthetic GPU check compares packed bytes, attention output, log-sum-exp values and gated output between two plans in the same FROST-enabled process. It cannot establish parity across process settings, model inputs or whole videos.

```bash
python lab/attention_device_check.py --tokens 181967
python lab/new_scene.py prompts/R07.txt references/court/elf.png references/court/arcade.png --direct-layout --hybrid --frames 188 --cache-mib 512 --seed 796715211 --attention-mode ahead
```

For a full authorized A/B, use the [single-GPU procedure](audio.md) in the same release for both jobs. Keep seed, inputs, configuration and cache policy fixed. Change only attention mode. Use `tools/compare_av.py` on the two exported job folders and `tools/attention_trace.py` on each. Require identical decoded frames, decoded audio, waveform and recorded audio/video latent hashes. Do not adopt a run with a mismatch. Time both cold and warm runs separately. The trace report uses CUDA events that can include scheduling stalls and overlap data loading. They are not additive with recorded wall time.

[Model license and attachment](../licenses/MAGI-LICENSE) · [NOTICE](../NOTICE)
