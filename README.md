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
models.py                RRDBNet G, PatchGAN D_s, spectral D_f            (Phase 2)
losses.py                hinge GAN, L1, VGG-19 conv5_4, spectral_map, L_spec  (Phase 2)
metrics.py               PSNR/SSIM/LPIPS/RSE/FID                            (later phase)
train.py                 run dir, config, --resume; Phase 1 --data-check mode
evaluate.py              evaluation protocol                                (later phase)
utils/color.py           to_vgg, to_lpips, rgb_to_y_studio, rgb_to_y_full
utils/checkpoint.py      atomic save (temp, fsync, rename), find_latest, resume
utils/seed.py            seeding + counter-based per-sample RNG
utils/imresize.py        MATLAB-style bicubic (validated against official DIV2K LR)
utils/runinfo.py         config loading/overrides, version + hardware record per run
scripts/stage_data.sh    download + stage DIV2K, BSD100, Urban100, write manifest
scripts/prepare_benchmarks.py   test-set mod-4 crop + LR generation + report
scripts/make_manifest.py        data/manifest.csv (path, size, SHA-256)
scripts/check_alignment.py      alignment figure + shift test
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
