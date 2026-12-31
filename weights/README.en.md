# R16 experimental step merging

[简体中文](README.md) · [Validation video](../examples/r16.mp4) · [Rank-16 weights](MAGI2-16to12-R16-v1.safetensors)

Unofficial modification of MAGI-2. Non-commercial research only. See the [license and attachment](../licenses/MAGI-LICENSE) and [NOTICE](../NOTICE). For the DMD2 V3 and V4 weights used in the 720p tests, see the [upstream downloader](../tools/fetch_dmd2.py).

This separate pilot used RadixArk MAGI-2 GPTQ INT4 V1 at 768 × 432. The 65 silent frames were generated at 12.5 fps and packaged at 13 fps for a five-second clip. In the video, the top row uses 16 evaluations, the middle uses 12 with R16, and the bottom merges steps directly.

**How to read the result.** The final video latent RMSE against the 16-step teacher fell from 0.116798 to 0.113724, a 2.63% relative decrease. The visual difference is small. Training used two teacher trajectories. The held-out letter handoff shared a character and location with one training example. The test establishes neither a perceptual quality gain nor a twofold speedup.

| Zero-based interval start | Direct merge RMSE | R16 RMSE |
|---:|---:|---:|
| 4 | 0.090201 | 0.090677 |
| 7 | 0.054897 | 0.055155 |
| 10 | 0.044551 | 0.044393 |
| 13 | 0.070179 | 0.066759 |

**Sampler requirements.** Keep the original 16-step timeline with video shift 7 and audio shift 3. At starts 4, 7, 10 and 13, traverse two intervals and apply the corresponding velocity correction to `post_adapter.final_linear_video`. This yields 12 forward evaluations. A generic always-on LoRA loader or a 12-step schedule will not reproduce the experiment.

The fit uses paired Euler velocities, regularized least squares and a rank-16 projection. It inherits no DMD2 weights. Training excerpts depend on intermediate features. The measured 16-step batch contained three inputs and the 12-step batch two inputs. Their combined times cannot establish a single-clip speed ratio.
