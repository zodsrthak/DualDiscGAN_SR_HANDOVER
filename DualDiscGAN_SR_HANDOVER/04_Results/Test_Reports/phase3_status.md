# Phase 3 status: COMPLETE

CPU work verified on 2026-12-03 at commit `3c0d5f7`. GPU validation run on a Colab **Tesla T4**
on 2026-12-03 (run `20261203T180453Z`, code commit `b663e3e`): **19/19 checks PASS, 0 FAIL, 0 NOT
RUN**. The full report, status, logs and JUnit XML are in
`results/gpu_validation_t4/20261203T180453Z/`.

## Done (CPU-verifiable)

| Item | Evidence |
|---|---|
| Phase 3 tests | **19/19 pass**: 16 fast + 3 slow (200 emulated-fp16 steps per arm) |
| spectral_map as specified | fp32 FFT with autocast disabled; eps inside the sqrt; one shared function |
| Spectral stats computed and saved | `configs/spectral_stats.json`, tracked in git; content hash verified on load |
| Spectral stats reproducible | recomputed from scratch: mu, sigma, crop-list hash and content hash all identical |
| Spectral stats sane | finite; normalised mean 0 and std 1; HF across-crop std >= 0.31 (pixel), >= 0.48 (bin) |
| D_s, D_f, all losses | implemented; covered by the tests |
| Three arms (audit of a real train.py run, full-size G, Stage 1 -> Stage 2) | see below |
| Kill + `--resume` | bit-identical to an uninterrupted run (CPU) |

Arm audit (Stage 2, 4 iterations each from the SAME Stage-1 snapshot `85a51126…`; spectral ramp shortened to 2 iterations for the test; LR milestones at 50% / 75%):

| Arm | D_f built | spectral stats loaded | G loss terms | D losses | spectral weight per iter | LR factor per iter | global data iters |
|---|---|---|---|---|---|---|---|
| baseline | no | no | l1, vgg, adv_s | d_s | 0, 0, 0, 0 | 1, 1, .5, .25 | 3-6 |
| spectral_loss | no | yes | l1, vgg, adv_s, spec | d_s | 0, .05, .1, .1 | 1, 1, .5, .25 | 3-6 |
| dual | yes | yes | l1, vgg, adv_s, adv_f | d_s, d_f | 0, .0025, .005, .005 | 1, 1, .5, .25 | 3-6 |

## T4 GPU validation (done)

Environment: Tesla T4 15.6 GB (sm_75), driver 580.82.07, torch 2.6.0+cu124, CUDA 12.4, cuDNN 9.1,
Python 3.13.16; all 13 pinned packages matched.

| Check | Result |
|---|---|
| Pretrained SHA-256 (init `f372b59f…`, external `65fece06…`) + strict init load | pass (702 tensors, 16,697,987 params) |
| Quick test suite on the Colab machine | 55 passed, 7 skipped (DIV2K not staged there), 0 failed |
| FFT under CUDA fp16 autocast | float32, max abs difference vs fp32 = 0.0 |
| Gradient flow to SR through D_f and L_spec (CUDA AMP) | finite, non-zero (abs sums 1.78 and 6.29) |
| 200 real fp16 steps, full size, mb 16: baseline | 0 non-finite steps, 1/20 skipped G steps, params finite, 0.44 s/it |
| 200 real fp16 steps, full size, mb 16: spectral_loss | 0 non-finite steps, 2/20 skipped G steps, params finite, 0.45 s/it |
| 200 real fp16 steps, full size, mb 16: dual | 0 non-finite steps, 1/20 skipped G steps, params finite, 0.48 s/it |

Full training step on the T4 (D + G phase, VGG, AMP, effective batch 16, synthetic data in GPU
memory; `results/phase3/profile_step.json`):

| Microbatch | baseline | spectral_loss | dual |
|---|---|---|---|
| 16 | 2.358 it/s, 2.73 GB | 2.408 it/s, 2.73 GB | 2.260 it/s, 2.77 GB |
| 8 | 1.900 it/s, 1.69 GB | 1.675 it/s, 1.70 GB | 1.786 it/s, 1.74 GB |
| 4 | 0.965 it/s, 1.09 GB | 0.984 it/s, 1.09 GB | 0.938 it/s, 1.12 GB |
| 2 | 0.508 it/s, 0.80 GB | 0.474 it/s, 0.80 GB | 0.470 it/s, 0.83 GB |

(GB = peak reserved.) **`data.microbatch = 16`** (D17): it is the fastest and fits every arm with a
large margin (2.77 GB of 15.6 GB). It was already the config value, so no setting changed.

Phase 2 item closed here: generator alone at the training crop (`results/phase2/profile_generator.json`),
mb 16: fp16 2.26 GB allocated / 2.47 GB reserved, 61.0 samples/s; fp32 4.29 / 4.63 GB, 36.1 samples/s.

Notes for later phases (observations, not failures):
- The speeds above use synthetic tensors already in GPU memory. They do not include data loading
  (Colab has 2 CPU cores), validation or checkpointing, so the real wall-clock time is not yet
  known; it is measured in the pilot.
- In the dual-arm fp16 check, the D_f hinge loss was 0.0 at step 200 (real logit 1.05, fake -1.80,
  both past the margin). That run uses random-noise inputs, so it says nothing about real data, but
  D_f saturation is worth watching in the pilot.
- The 3 `slow` tests (CPU fp16 emulation) were not re-run on the GPU; the real-CUDA fp16 check above
  covers the same ground.
