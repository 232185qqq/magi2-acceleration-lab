# Optional audio export and direct expert placement

[简体中文](audio.zh-CN.md) · [Start with the single-GPU prerequisites](README.en.md)

The 59-chapter benchmark stays silent and its original timing convention is unchanged. These additions are opt-in. No cloud account, model checkpoint, private input or access link is bundled.

## Audio

For an eight-step V3 joint run, the sampler already stores the final audio latents. `native_av.py` decodes them with the pinned EAR decoder, checks that video and audio come from the same job and writes a 44.1 kHz stereo WAV. It copies the H.264 video stream into a second MP4 with AAC audio. The raw video and audio latents stay in the run directory.

Use the Linux environment described in the [GPU guide](README.en.md). Follow the upstream terms for [EAR VAE](https://huggingface.co/earlab/EAR_VAE/tree/5950873f1bca6d105fb873af8b68f43b05380093) and [MAGI-2](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c). Place the upstream `pretrained_weight/ear_vae_44k.pyt` under `lab/model/ear_vae/`. The prepare command fetches only the missing 672-byte normalization file into `model/base/` and checks SHA-256 for both inputs.

```bash
cd lab
python native_av.py --prepare
python native_av.py --probe
python native_av_test.py
```

The probe uses zero latents on the GPU to check output shape. The CPU test uses temporary unpitched noise and a black test clip to check muxing, silent inputs, NaNs, channel count, output duration, video packet preservation and overwrite protection. Neither test demonstrates subjective audio quality or lip sync.

### New scene

Prepare a UTF-8 prompt and two PNG references under `scratch/` at the repository root. The first is the character, the second is the setting. There is no fixed first or last frame. The plan prints the seed. Pass that same seed explicitly if you want to reproduce it.

```bash
# Run from lab/
python new_scene.py ../scratch/prompt.txt ../scratch/person.png ../scratch/location.png --seed 12345
export SGLANG_MAGI2_BASE_TIER=gptq_int4
export SGLANG_BUILD_RUST_EXTS=none
python new_scene.py ../scratch/prompt.txt ../scratch/person.png ../scratch/location.png --seed 12345 --execute
```

The second invocation consumes GPU time. It targets 1280×720, 25 fps, 10 seconds, DMD2 V3 strength 0.65 and eight steps. The child process exits before EAR loads. To retry only audio after a successful joint run, use `python native_av.py --run single_v2/RUN_ID/q-av8` in a directory without existing audio outputs. The command requires matching final latent hashes and the original Wan output. Silent MP4 files without audio latents cannot recover original sound.

- `wan-av.mp4` and `native.wav` are the deliverables. The MP4 is checked for the requested frame count, two channels, matching duration, unchanged video packets and nonzero decoded audio.
- `av-wall.json` measures the whole video subprocess plus audio subprocess, including worker startup and excluding environment setup and initial weight downloads. `audio.json` records checksums and audio costs.
- `attention.json` records CUDA event timings around each attention call, including precision checks. They can overlap other work. Do not add these times to the sampling wall time.

## Loading the final layout directly

```bash
python replay.py q07-low8 --direct-layout
python startup_layout_test.py
```

Add `--direct-layout` to the new scene command or either V3 eight-step replay. A dry run prints the selected mode. Omit the flag for the previous behavior. The native 16-step and branching plans reject the flag.

The previous startup reads 8 GPU and 5 host experts, releases 5 GPU experts, then loads 3 replacements into host memory. The new path starts with GPU blocks 20–22 and host blocks 25, 27, 30, 32 and 35. It uses the same final assignment and the same 10 streaming slots. The 18 other resident experts are unchanged. Host reads use the existing local-only SHA-256 reader. The change skips 8 full expert loads, about 56.37 GB of logical reads. Physical traffic depends on the filesystem cache. This does not remove the per-step streaming cost.

**Validation scope.** Offline layout and corruption-path checks passed. The GPU decoder probe and CPU mux test are separate. The new direct-start option has no measured end-to-end GPU speedup yet. Use identical input, seed, device, cache state and attention settings when benchmarking. Keep [the original model terms](../licenses/MAGI-LICENSE) and [NOTICE](../NOTICE) with derivatives.

## Sampling and cache experiments

Pass `--frames 188` to new_scene.py for 7.52 seconds at 25 fps. This uses 48 latent frames. Keep the first 188 of 190 decoded frames and 331,632 audio samples per channel. The default is 250 output frames.

With `--hybrid --cache-mib 512`, up to 512 MiB can be cached on each of the last eight streaming layers. The default is 128 MiB. Available memory, measured peak, sequence length and a working-set estimate can reduce the amount. Only sequences up to 180,000 positions qualify for a smaller working-set estimate. A full cache avoids at most 3 additional GiB of local reads on subsequent steps. The network ranges, thread counts, integrity checks and fallback are unchanged. Check `bank.chunk_MiB` and actual wait times in timing.json.

For a hybrid run that starts below the requested size, the sampler checks once after step two. It only grows the cache if the observed GPU peak, current free space and external allocations leave enough headroom. At most two local reads may be pending. The old bank stays intact on allocation failure. During growth only the previously verified portion remains usable until the enlarged slots pass full verification. Compare the requested size with actual per-layer capacity in bank.history and the bytes reused per step in rows[].hybrid[].cache_MiB. This path has offline tests only.

### Standalone sparse attention probe

Use a separate compatible Linux environment on an idle GPU with PyTorch, the cuDNN frontend and comfy-kitchen 0.2.45. Run `python attention_probe.py --tokens 177753 --report scratch-probe.json` from lab/. The probe compares BF16, FP8 and two Spark retention ratios on the same synthetic data, including layout conversion. No media input is read. See [MAGI-2 ComfyUI attention research](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/f11ff6f3f2950566ed26a1c3c7192b9f974c460b/ATTENTION.md) and [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen).

Spark computes the selected blocks in full and summarizes the rest. The probe places non-video positions in a dense prefix and approximates the learned sink with a zero row. Neither its timings nor sampled numerical differences establish end-to-end speed or perceptual quality. The default video sampler keeps the existing guarded precision path.

## Probe results on one RTX PRO 6000 96 GB

[Three timings per kernel and sampled errors](../results/attention-synthetic.json) · PyTorch 2.15.0+cu134 · comfy-kitchen 0.2.45. Times are median seconds per attention call after warm-up, including conversion to the kernel layout.

| Tokens | BF16 | FP8 | Spark 40% | Spark 30% | Spark 30% vs. FP8 |
|---:|---:|---:|---:|---:|---:|
| 177,753 | 2.647 | 1.547 | 0.890 | 0.718 | 2.16× |
| 235,825 | 4.657 | 2.714 | 1.583 | 1.284 | 2.11× |

On these synthetic rows the relative L2 error against BF16 was approximately 0.032 for FP8 and 0.49–0.55 for Spark. This includes differences in sink handling and grouping. It does not measure perceptual quality. Spark stays in the standalone benchmark. No end-to-end speedup is inferred.

[Experimental paired prefetch and exact output comparison](paired_io.md)

[Elastic cache and verified cache reports](elastic_cache.md)

[Opt-in dense attention staging](dense_attention.md)
