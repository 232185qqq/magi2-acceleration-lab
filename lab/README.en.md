# Replaying MAGI-2 INT4 on one GPU

[Benchmark](../README.md) · [简体中文](README.md) · [CPU-only analysis](../examples/README.en.md)

## Check the inputs first

From the project root, with Python 3.11 or later, run:

```bash
python tools/check.py
python lab/replay.py q07-low8
```

The second command checks the prompt and two image hashes, then prints a JSON plan. No GPU is touched. Available plans are `q07-native16`, `q07-low8`, `q07-mix8` and `q07-wash9`. The wash9 plan first runs low8, then adds one correction using its intermediate result. Profiles 4 and 5 select different expert layouts for native and accelerated runs. Run each on **one GPU**. Other scripts are research records and can depend on private intermediate tensors that are not distributed.

## GPU replay

Read [the MAGI license](../licenses/MAGI-LICENSE) and [NOTICE](../NOTICE). Supply your own compatible Linux host and upstream files. The preflight requires exactly one visible GPU with **over 93 GiB free**. We used an RTX PRO 6000 96 GB and recommend at least 192 GiB of host RAM plus fast local storage for the full checkpoint and intermediates. INT4 uses host RAM, disk and expert prefetching to fit the workload.

Recorded environment: Python 3.12, PyTorch 2.15.0+cu134, Transformers 5.19.0 and [this SGLang commit](https://github.com/sgl-project/sglang/tree/5da14ce723b7c3ac6b996e5ebdb27ebdaaa38546). Other dependencies include safetensors, requests, NumPy, OpenCV, FFmpeg with libx264 and matching CUDA attention libraries. The accelerated path imports `cudnn` from nvidia-cudnn-frontend. The public one-shot runner has passed offline checks. A full clean-machine GPU replay has yet to be verified.

Follow [RadixArk INT4 V1](https://huggingface.co/RadixArk/MAGI-2-INT4/tree/f40a2bb8c427bf91c435bab9a0bdda5f8ce08f21/v1/MAGI-2-int4/base) and upstream component instructions. Preserve shard names and verify upstream hashes. The file-size preflight alone cannot verify content.

```text
lab/model/
  base/          model.safetensors.index.json, dense weights and 36 expert shards
  text_encoder/  full encoder weights, index, config and tokenizer
  vae/           Wan2.2_VAE.pth
  turbo_vae/     matching fast decoder
```

### Accelerated path only

On an idle machine with enough free memory, in a working directory only you can write to, fetch the [upstream DMD2 weights](../weights/dmd2.json) and run local hardware checks. These write device-specific reports under `single_v2/`. Start with a fresh working directory after changing GPUs or dependencies. Never substitute reports from a different GPU.

```bash
mkdir -p -m 700 lab/single_v2
python tools/fetch_dmd2.py both --dest lab/single_v2
python tools/fetch_dmd2.py both --dest lab/single_v2 --verify-only
cd lab
python qattn_full.py
python qfrost.py 235785 fp8 bf16
python qmix_test.py
python -c "import qmix_attn as q; print(q.ready([1,2,3,4,5],.075)); q.close()"
cd ..
```

If validation fails, check cuDNN, available memory and package versions before proceeding. The separate V41 plan (`python lab/qclear_trial.py q07-low8`) tapers the last three strengths to 0.52, 0.32 and 0.12 and disables FP8 on the final two steps. No completed V41 comparison is included.

### Execute one plan

These commands consume GPU time. Run from the repository root and avoid concurrent jobs.

```bash
cd lab
export SGLANG_MAGI2_BASE_TIER=gptq_int4
export SGLANG_BUILD_RUST_EXTS=none
python replay.py q07-low8 --execute --minutes 120
```

The default uses local shards. Optional `--hybrid` permits ranged reads from a public Hugging Face repository and still requires the local files. Network traffic can reach hundreds of GiB. The time budget starts after input encoding. It does not cap total machine time. A `single_v2/pause` file blocks startup.

Look in `single_v2/<run-id>/<plan>/` for `timing.json`, `wan.mp4` and the Turbo decode `clip.mp4`. Record your software versions, I/O policy, attention backend and peak memory before comparing against [the 37 formal runs](../results/timing.en.csv).
