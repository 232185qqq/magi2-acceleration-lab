# MAGI-2 INT4 video generation on one RTX PRO 6000

**English** · [简体中文](README.zh-CN.md)　|　[Watch the 10s demo](https://232185qqq.github.io/magi2-acceleration-lab/?demo=1) · [All 59 chapters](https://232185qqq.github.io/magi2-acceleration-lab/) · [Reproduce a run](lab/README.en.md) · [Timing CSV](results/timing.en.csv)

**How much quality do you lose going from 16 steps to 8?** In round 7, a 10-second, 720p clip took **79m 14s** with native sampling and **31m 24s** with DMD2 V3 at strength 0.65. Each run used a single NVIDIA RTX PRO 6000 96 GB. Both used the same seed, character sheet and location image.

[![Watch the side-by-side benchmark. A blue butterfly crosses a flooded arcade and lands near a white-haired elf. Native 16 steps on the left, accelerated 8 steps on the right.](docs/r07.gif)](https://232185qqq.github.io/magi2-acceleration-lab/?demo=1)

*Chasing the Butterfly* · [Full screen comparison at 01:40](https://232185qqq.github.io/magi2-acceleration-lab/?t=100) · [Close-up at 01:46](https://232185qqq.github.io/magi2-acceleration-lab/?t=106) · [Download the English film](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.2.0/MAGI-2-INT4-English-1440p.mp4)

The GIF shows two short excerpts. Use the 720p files below to judge fine detail. In the first three seconds the accelerated run has stronger cyan shadows and more shimmer on the water. After the cut, compare hair, fingertips and wing edges. The close-ups are much closer in quality.

**Audio scope.** The 720p samples and both films are silent. This [sampler](lab/quality720.py#L124-L139) updates audio latents alongside the picture. Our [export path](lab/quality720.py#L36-L91) decodes video only. Timings exclude waveform decoding and audio muxing.

[Try native stereo export and optional direct expert loading](lab/audio.md) for new eight-step runs. The new flags have separate validation notes.

## Four runs you can compare

MAGI-2 482B MoE · RadixArk GPTQ INT4 V1 · 1280 × 720 · 25 fps · 250 frames · Wan decode · seed `796715211`. The two references condition the scene without fixing the first or last frame.

| R07 clip | Sampling | Time for 10 s | Per output second | Peak allocated¹ |
|:--|:--|--:|--:|--:|
| [A · Native](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-native16-wan.mp4) | 16 steps | 79m 14s | 7m 55s | 87.1 GiB |
| [B · V3, 0.65](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-low8-wan.mp4) | 8 steps | 31m 24s | 3m 08s | 88.2 GiB |
| [C · V3, 0.80](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-mix8-wan.mp4) | 8 steps | 32m 00s | 3m 12s | 88.2 GiB |
| [D · Refinement](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.0.0/q07-wash9-wan.mp4) | B + 1 native step | 35m 29s | 3m 33s | 88.2 GiB |

¹ Peak GPU allocation during the recorded steps. The checkpoint also needs host RAM and storage for expert offloading. See [memory and disk requirements](lab/README.en.md#gpu-replay).

**Reading the 2.52× difference.** Times include input encoding, preparation, sampling and one Wan decode. We count reused work at its full equivalent cost and exclude downloads, cold startup and a separate Turbo decode. D added about 5m 04s of work including the Wan decode. The native and accelerated runs used different instances, attention kernels and I/O schedules. The ratio compares two complete configurations on this shot. It cannot isolate the effect of LoRA alone.

| Character reference | Location reference |
|:--|:--|
| ![Front, side and back views of the elf](references/court/elf.png) | ![Sunlit arches, a stone bridge and reflections in shallow water](references/court/arcade.png) |

[Original Chinese prompt](prompts/R07.txt) · [English translation](prompts/R07.en.txt) · [Exact settings and per-step timings](experiments/runs.json) · [Image hashes](references/index.json)

## Try it without a GPU

Use Python 3.11+ to verify the archive and print the eight-step plan. These commands need no model download or credentials.

```bash
git clone https://github.com/232185qqq/magi2-acceleration-lab.git
cd magi2-acceleration-lab
python tools/check.py
python lab/replay.py q07-low8
```

| Goal | Start here |
|:--|:--|
| Inspect the trade-off on your own screen | [R07 originals and offline measurements](examples/README.en.md) |
| Reduce wide-shot flicker on an existing clip | [V40 processing recipe and regional measurements](results/wide-v40.en.md) · [5s comparison](https://github.com/232185qqq/magi2-acceleration-lab/releases/download/v1.1.0/q07-wide-comparison.mp4) |
| Run MAGI-2 on a single GPU | [Linux setup, DMD2 download and preflight](lab/README.en.md) |
| Check the evidence | [37 formal runs, including 4 failures](results/timing.en.csv) · [Every panel in the film](results/chapters.en.csv) · [4 pilot runs](results/pilot.csv) |
| Study our experimental R16 adapter | [432p validation and limitations](weights/README.en.md) · [6.3 MB weights](weights/MAGI2-16to12-R16-v1.safetensors) |

The 9m 50s film ([SHA-256](results/film.en.sha256)) compares **206 distinct variants from 37 source clips** across 59 chapters. Four pilots and 33 completed formal runs produced those clips. Some chapters repeat a baseline. Changing the decoder, post-processing or frame rate can yield a new variant without another generation. The chapter CSV lists every appearance. Avoid adding up equivalent times across variants.

## What we built

- **Inference experiments.** We tested step-dependent strength, branch reuse, guarded mixed precision and expert prefetching. The 720p DMD2 adapters come from [Alissonerdx](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras). Our [downloader](tools/fetch_dmd2.py) pins revisions and verifies size and SHA-256.
- **Wide-shot correction.** V40B took 16.58 seconds on a local machine to process B. It changes the opening five seconds and preserves all 125 decoded frames after the cut. Read the [limitations](results/wide-v40.en.md) before applying it to another scene.
- **R16 research.** Our separate rank-16 prototype merges four intervals in a 16-step schedule. It needs a custom sampler. It was tested at 432p and was never used for the 720p headline result.

## Use and attribution

Unofficial, non-commercial research. R16 is a modification of [Sand AI MAGI-2](https://huggingface.co/sand-ai/MAGI-2), using the [RadixArk INT4 checkpoint](https://huggingface.co/RadixArk/MAGI-2-INT4). Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.

Read the [MAGI Model Community License v1.0 and Attachment 1](licenses/MAGI-LICENSE) and [NOTICE](NOTICE) before use or redistribution. Model materials, derivatives and outputs are for non-commercial use only. Commercial use requires separate written permission from Sand AI. See sections 3, 4 and 5.2 for use, redistribution and other-model restrictions. Pass these conditions on to recipients.

[MIT](LICENSE) applies to independent utility code only. Model-specific adaptations follow the upstream license. SGLang, Qwen, VAEs and third-party adapters retain their own terms. The images and videos are synthetic research examples. [Change history](CHANGELOG.md)
