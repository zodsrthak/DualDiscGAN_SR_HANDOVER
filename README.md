# Dual-Domain GAN for 4x Single-Image Super-Resolution

Does adversarial spectral supervision (an FFT-magnitude discriminator `D_f` added to a spatial
PatchGAN `D_s`) reduce frequency-domain error in GAN-based 4x SR? Does the adversarial form matter
compared with a plain, non-adversarial spectral L1 loss? Primary metrics: **LPIPS** and **RSE_HF**.
Any outcome (improved, trade-off, no benefit, inconclusive) is valid; results are reported as
measured.

- Synopsis: `docs/synopsis_CSE63.pdf`
- Locked design and phase plan: `docs/project_plan.md`
- Deviations and decisions log: `docs/deviations.md`

## Layout

```
configs/default.yaml     every hyperparameter (single config file)
data.py                  deterministic paired-crop training loader + whole-image eval datasets
models.py                RRDBNet G + strict init loader; PatchGAN D_s; spectral D_f
losses.py                spectral_map (shared), hinge D/G, L1, VGG-19 conv5_4, L_spec
trainer.py               Trainer: per-arm components, D phase / G phase step, microbatches, AMP
metrics.py               PSNR/SSIM (studio Y), LPIPS, RSE/RSE_HF/RSE_bias_HF, Haar HF error; FID later
train.py                 Stage 1 / Stage 2 (--arm) loop, --resume, logs, val monitoring, final.pt
evaluate.py              locked eval protocol; refuses test sets before analysis plan is committed
utils/color.py           to_vgg, to_lpips, rgb_to_y_studio, rgb_to_y_full
utils/checkpoint.py      atomic save (temp, fsync, rename), find_latest, resume
utils/seed.py            seeding + counter-based per-sample RNG
utils/imresize.py        MATLAB-style bicubic (validated against official DIV2K LR)
utils/runinfo.py         config loading/overrides, version + hardware record per run
scripts/stage_data.sh    download + stage DIV2K, BSD100, Urban100, write manifest
scripts/prepare_benchmarks.py   test-set mod-4 crop + LR generation + report
scripts/make_manifest.py        data/manifest.csv (path, size, SHA-256)
scripts/check_alignment.py      alignment figure + shift test
scripts/fetch_pretrained.sh     download + SHA-256-verify init and external ESRGAN checkpoints
scripts/verify_init.py          init output alignment (shift test) + colour check + crops
scripts/profile_generator.py    params + peak VRAM / speed at training crop size
scripts/write_init_record.py    compiles pretrained/INIT_RECORD.json from measured results
scripts/compute_spectral_stats.py  frozen mu/sigma for spectral_map + radial-profile figure
scripts/profile_step.py         full-step speed / peak VRAM per arm, recommends the microbatch
scripts/gpu_check.py            real CUDA fp16 checks (FFT dtype, grad flow, 200 steps per arm)
scripts/build_colab_bundle.py   dist/ ZIP + Colab GPU-validation notebook from the committed code
notebooks/gpu_validation_colab.py  source of the Colab notebook (T4 gate, all GPU checks, report)
tests/                   pytest suite
docs/                    plan, deviations, env records, figures
```

## Setup

```bash
pip install -r requirements.txt
```

```bash
bash scripts/stage_data.sh ./data
```

```bash
bash scripts/fetch_pretrained.sh
```

Staging downloads about 4.3 GB, takes roughly 8 GB once extracted, and the npy cache adds about
6.7 GB. Keep `data/` on LOCAL disk; `paths.runs_root` may point to a mounted drive. Re-running the
script is safe: finished steps are skipped and partial downloads resume.

Staged layout:

```
data/DIV2K/DIV2K_{train,valid}_HR/0001.png
data/DIV2K/DIV2K_{train,valid}_LR_bicubic/X4/0001x4.png     (official bicubic LR)
data/benchmark/{BSD100,Urban100}/HR/*.png                   (mod-4 cropped)
data/benchmark/{BSD100,Urban100}/LR_bicubic/X4/*.png        (MATLAB-style bicubic, see D3)
data/manifest.csv, data/manifest_archives.csv, data/benchmark/staging_report.json
```

BSD100 and Urban100 are **test only**. Never use them for tuning, checkpoint choice or training
decisions.

## Phase 1 checks

Run the test suite (28 tests; the real-data tests are skipped if `data/` is not staged):

```bash
python -m pytest -q
```

Save the alignment figure (`docs/figures/alignment.png`) and run the shift test:

```bash
python scripts/check_alignment.py
```

Check that the data order survives a kill and resume:

```bash
python train.py --run-dir runs/dc_a --data-check 2500 --set train.ckpt_every=500
```

```bash
python train.py --run-dir runs/dc_b --data-check 2500 --set train.ckpt_every=500   # kill it part-way
```

```bash
python train.py --run-dir runs/dc_b --data-check 2500 --set train.ckpt_every=500 --resume
```

```bash
cmp runs/dc_a/batches.log runs/dc_b/batches.log
```

Results recorded in Phase 1 (CPU container, `docs/env_phase1.json`):

| Check | Result |
|---|---|
| Batch shapes / dtype / range | LR (16,3,32,32), HR (16,3,128,128), float32 in [0,1] |
| Exact 4x alignment (synthetic, block-mean LR, all 8 flips/rotations) | exact equality |
| Alignment on real DIV2K (bicubic-up LR vs HR, aligned vs ±1 LR-px shift) | aligned best in 20/20 samples |
| Same seed gives same batches; different seed differs | pass |
| Stream independent of workers / microbatch / npy cache | pass |
| Kill (SIGKILL at ~iteration 1255) + `--resume` vs uninterrupted, 2,500 batches | byte-identical batch log |
| Killing a save mid-write | previous checkpoint still loads |
| Colour endpoints (studio Y 16/235, full Y 0/1) | pass |
| Staged data | DIV2K 800 + 100, BSD100 100, Urban100 100; 2,200 images in manifest |

## Phase 2: generator and initialization

The init is the official ESRGAN `RRDB_PSNR_x4.pth` (reconstruction-only). It comes from the
authors' Google Drive and is byte-identical to the HF mirror.
SHA-256 `f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc`. It is frozen (read-only)
and every arm loads this same file. Full record: `pretrained/INIT_RECORD.json`; details and
unknowns: `docs/deviations.md` D7-D9.

DIV2K val (100 images, fp32, locked protocol; results/phase2/):

| Method | PSNR-Y | SSIM-Y | LPIPS | RSE | RSE_HF | RSE_bias_HF |
|---|---|---|---|---|---|---|
| Bicubic (MATLAB-style) | 28.104 | 0.7744 | 0.4098 | 4.795 | 6.229 | -6.229 |
| Init RRDB_PSNR (RGB) | 30.925 | 0.8486 | 0.2531 | 1.431 | 1.902 | -1.901 |

- The init gains **+2.82 dB** over bicubic: median per image +2.48, minimum +0.72, and 9 of 100
  images gain less than 1 dB.
- LPIPS is better than bicubic on 100 of 100 images.
- Alignment: on 4 val images, PSNR is highest at zero shift among all integer shifts in
  [-2,2]^2 (by 2.5-9.3 dB).
- Colour: the per-channel mean difference SR - HR is at most 0.2 grey levels; crops are in
  `results/phase2/verify_init/crops.png`.
- RGB vs BGR (all 100 val images): RGB is better (PSNR 30.925 vs 30.880, better on 90/100), so RGB
  is kept (D18).
- Phase 2 completion audit: `docs/phase2_audit.md` (generated from the evidence by
  `scripts/phase2_audit_report.py`).
- Parameters: 16,697,987.
- Peak VRAM at the training crop (Tesla T4, `results/phase2/profile_generator.json`), microbatch
  16: fp16 2.26 GB allocated / 2.47 GB reserved (61.0 samples/s); fp32 4.29 / 4.63 GB.

## Phase 3: discriminators, losses and training step

The pieces:
- **Spectral map:** `losses.spectral_map` is the single shared transform. The FFT always runs in
  fp32 with autocast disabled, and epsilon sits inside the sqrt.
- **Frozen statistics:** mu = 0.974338 and sigma = 0.861529, from 2,000 fixed-seed DIV2K-train
  crops, saved in `configs/spectral_stats.json` with the seed and hashes. All values are finite, the
  normalised map has mean 0 and std 1, and the across-crop std in the HF region is >= 0.31 per
  frequency pixel. Figure: `docs/figures/spectral_stats.png`.
- **Discriminators:** D_s is a PatchGAN (8x8 logits per 128x128 crop, 2.76M params). D_f is
  spectral_map, then 5 x [conv k3 s2, SN, LReLU], then GAP, then a linear layer (2.14M params).
- **Losses:** hinge for D and G, L1, VGG-19 conv5_4 before the ReLU (L1 distance), and L_spec.
- **Trainer:** the D phase (one step for D_s, plus D_f in the dual arm), then the G phase with D
  frozen, GradScaler unscale_, grad-norm clipping at 10, and one G step. Microbatches accumulate,
  and each arm builds only its own parts.

Commands:

```bash
python scripts/compute_spectral_stats.py
```

```bash
python scripts/profile_step.py          # on the T4: choose data.microbatch
```

Every training run names its mode (`--mode pilot` or `--mode smoke`); the whole request is checked
against the approved Phase 5 settings (`pilot/config.py`) before anything is created
(`docs/phase5_run_protection.md`, section 8). Pilot Stage 1 (DIV2K train 0001-0200, 2,000 iterations):

```bash
python train.py --mode pilot --stage 1 --iters 2000 --limit-images 200 --run-dir runs/pilot/s1
```

Pilot Stage 2 (one arm, from the verified Stage-1 snapshot, 4,000 iterations; λ from the approved grid):

```bash
python train.py --mode pilot --stage 2 --arm dual --iters 4000 --limit-images 200 --stage1-iters 2000 --snapshot runs/pilot/s1/final.pt --run-dir runs/pilot/s2_dual_lf0.005 --set loss.lambda_f=0.005
```

Add `--resume` to continue after a disconnect. Widening λ values and D_f-collapse recovery reruns are
refused until the pilot selection procedure can authorize them; the main (final) training runs are not
a mode yet (their settings are fixed after the pilot).

CHECK (tests/test_phase3.py; run `python -m pytest -m "not slow"` for the quick suite):

| Check | Result |
|---|---|
| Hinge: D(real=+2, fake=-2) = 0; real = fake = 0 gives 2; G = -mean(D) | pass |
| Baseline builds no D_f, loads no spectral stats, never calls spectral_map (monkeypatched to raise) | pass |
| dual / spectral_loss with lambda = 0 give G gradients bit-identical to the baseline | pass |
| Non-zero lambda changes the G gradients (the term reaches G) | pass |
| Gradients reach SR through D_f and L_spec; finite on an all-zero image (exactly zero there, see D11) | pass |
| Sinusoid (u=10, v=5 cycles) peaks at the expected shifted FFT bin, Hermitian-symmetric | pass |
| 200 fp16 steps per arm, no non-finite loss (`slow`) | pass |
| Microbatch 1 vs 4 give the same gradients; exactly one SN power iteration per step | pass |
| Ramp 0 -> lambda over 2k iterations; LR x0.5 at 50% and 75% for every optimizer; Stage 1 constant | pass |
| Stage 2 loads the Stage-1 snapshot for every arm | pass |
| `train.py` kill (SIGKILL) + `--resume` vs uninterrupted (CPU smoke, full-size G) | bit-identical |

T4 GPU validation (Colab Tesla T4, 2026-12-03): **19/19 checks pass**, including real CUDA fp16
for 200 steps per arm at full size with no non-finite step. Full step at microbatch 16: baseline
2.36, spectral_loss 2.41, dual 2.26 it/s; peak about 2.8 GB. `data.microbatch = 16` (D17). Details:
`docs/phase3_status.md` and `results/gpu_validation_t4/`.

## Phase 4: evaluation tools

- PSNR/SSIM (studio Y, 4-px shave, SSIM Gaussian 11x11, sigma 1.5): checked against BasicSR v1.4.2
  (BGR input) and scikit-image on 10 DIV2K val pairs; largest difference 2.3e-7 dB PSNR, 1.6e-9 SSIM.
- LPIPS (AlexNet, via `to_lpips`): matches the lpips package's own conversion (6e-8).
- RSE / RSE_HF / RSE_bias_HF per image, plus radial profiles (`rse(..., return_profiles=True)`,
  `evaluate.py --save-profiles`).
- RSE tests from the plan: `tests/test_phase4_rse.py`.
- Haar HF energy error / bias (descriptive, definition in D21): `metrics.haar_hf`, tests in
  `tests/test_phase4_haar.py`, DIV2K val validation in `docs/haar_hf_metric.md`
  (`scripts/validate_haar_div2k.py`).
- Analysis plan: `docs/analysis_plan.md`, FROZEN in commit `60e6dc3` (D20).

```bash
python scripts/check_metrics_reference.py --basicsr /path/to/BasicSR-v1.4.2
```

```bash
python -m pytest -q -m "not slow"
```
