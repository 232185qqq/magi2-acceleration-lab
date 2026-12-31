# Elastic expert cache · 分段专家缓存

[English](#english) · [中文](#中文) · [Setup](audio.md) · [Previous paired loader](paired_io.md)

## English

The opt-in `--elastic-cache` path keeps a verified GPU allocation and appends only the extra bytes when memory permits. It overlaps reads of the cached prefix with local disk reads into disjoint CPU ranges. The same nine network workers can reuse their HTTP sessions within one run. Timeouts, status checks, the network cooldown, range boundaries and SHA-256 checks stay in place. There is no change to the denoising equations, precision guards, model, seed, frame rate, LoRA strength or decoder.

### Reproducible check

The commands below run on CPU. They do not download a checkpoint, submit a job or change an existing runtime.

```bash
python -B lab/elastic_cache_test.py
python -B lab/pooled_reads_test.py
python -B lab/sampling_report_test.py
python -B lab/new_scene.py prompts/R07.txt references/court/elf.png references/court/arcade.png --hybrid --direct-layout --elastic-cache --cache-mib 512 --frames 188 --seed 796715211
```

For an authorized A/B test on a separate idle GPU, follow the [setup guide](audio.md) and keep the same scene, seed, hardware, loading policy and sampler. Compare two jobs at 512 MiB per layer first, changing only `--elastic-cache`. Only after verifying those results, try a higher cap. Above 512 MiB requires hybrid reading and elastic growth. For every job use a fresh run ID. Do not mix a prefetch layout change into the same comparison.

| Capacity per streamed layer | Maximum across 8 eligible layers | Additional local bytes reusable per fully warm step vs. 128 MiB |
|---:|---:|---:|
| 128 MiB | 1 GiB | 0 |
| 512 MiB | 4 GiB | 3 GiB |
| 640 MiB | 5 GiB | 4 GiB |
| 768 MiB | 6 GiB | 5 GiB |

The two local-only reads are unchanged. Each of eight hybrid reads can cache part of its local slice. A larger capacity cannot reduce the nine public ranges by itself. The table states byte limits, not a wall-time guarantee.

The initial cap stays at 512 MiB or below. On the opt-in path a 188-frame RTX PRO 6000 Blackwell Server Edition job with 172,801 to 182,000 sequence positions and at least 95.5 GiB total VRAM can start at 512 MiB. The budget uses the larger of the observed reserved peak and 83.5 GiB before adding the bank. It subtracts measured external usage and leaves at least 7.125 GiB of estimated headroom. This is a profile-based estimate, not a guarantee against memory pressure. Other shapes keep the previous initial caps. Allocation failures step down through smaller sizes. After step two, growth may occur only with the first two local reads pending. The budget deducts the observed peak reservation and other clients' current usage and leaves at least 7.125 GiB of estimated headroom for a new extension. The loader tries smaller extensions on allocation failure. The first step fills the initial allocation. On the first step after growth, only the old verified prefix can count toward a hit. The new suffix must be filled and verified before it can be used. Pressure, fallback or a failed check can prevent a full hit.

### Reading a real run

```bash
python tools/sampling_report.py PATH_TO_RUN
python tools/compare_av.py PATH_TO_CONTROL PATH_TO_TRIAL
```

Read `requested_mib` as desired, `bank_mib` as current capacity, and `verified_cache_mib` as the sum of successful per-layer cache reads in each step. A 4096 MiB sum by itself does not establish eight hits of 512 MiB when multiple sizes are possible. `full_512_steps` checks each eligible layer separately and conservatively excludes any recovered reads. Old receipts may have no request field. `timing.json` also records the local, remote and cache completion times from the same layer start. These intervals overlap.

The comparison gate rejects changed inputs and checks the final latent digests, decoded video, decoded AAC and raw audio. Verify real outputs before adopting the new path. The offline tests cover byte layout, connection reuse, fallback, multiple workers and failure cleanup. No end-to-end GPU result is claimed for this option.

## 中文

`--elastic-cache` 是独立的可选实验。扩容只申请新增空间，保留已校验的缓存部分。缓存回读和本地磁盘读取写入互不重叠的内存区域，可以并行。9 个网络线程各自复用本次任务的连接，原来的远端读取范围、错误处理、冷却和校验不变。采样步数、精度保护、帧率、模型、LoRA 和解码器均保持原设置。

启动时每层最多 512 MiB。仅在分段缓存实验中，为 RTX PRO 6000 Blackwell 服务器版、至少 95.5 GiB 显存、188 帧且序列长度为 172801 至 182000 的任务增加起始容量评估。以 83.5 GiB 和已观测的保留显存峰值中更高的一项为工作集估计，扣除外部占用并预计保留 7.125 GiB 余量。分配失败自动逐级降档，其他机型与长度保留原起始上限。完成前两步后，根据显存峰值、其他程序占用和剩余空间决定能否扩容。扩容时预计至少保留 7.125 GiB 余量。新增显存分配失败会尝试更小档位。640 和 768 MiB 仅供独立验证。缓存增大后，下一步先复用旧部分并填充新部分，再下一步才可能全部命中。更少的磁盘读取不直接等于耗时按比例下降。

用上方 sampling_report.py 读取本地结果目录。requested_mib 是申请值，bank_mib 是实际容量，verified_cache_mib 是每步确认读到的缓存总量。full_512_steps 表示当步八层各自至少命中 512 MiB，排除回退和校验异常。只有申请参数和容量不能证明已命中。分别检查采样秒数和包含加载、编码、解码、封装的任务总时间。

先在 512 MiB 档只切换这一个选项做对照。用 compare_av.py 检查同条件下的音视频和潜变量一致性，再决定是否尝试更大上限。只通过了离线测试，尚未实测该选项的整片提速或画质。不可在正在生产的任务上切换。

[Model license](../licenses/MAGI-LICENSE) · [NOTICE](../NOTICE)
