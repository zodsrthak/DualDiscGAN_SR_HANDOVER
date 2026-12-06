# Deviations and decisions log

Every departure from `docs/project_plan.md`, and every choice made where the plan is silent.
Format: ID, phase, what, why, impact.

## Phase 1: Setup and data

**D1: Development hardware is CPU-only (Phase 1).**
The Phase 1 container has 4 CPU cores, 15 GB RAM and no GPU. Phase 1 needs no GPU, so all Phase 1
code and tests were run there (`docs/env_phase1.json`). Training and profiling must run on the
T4-class GPU named in the plan. No impact on results.

**D2: PyTorch installed from PyPI (`torch==2.6.0+cu124` wheel).**
The PyTorch download index for wheels was not reachable from the Phase 1 container; the PyPI wheel
is the same release with CUDA 12.4 support. All versions are pinned in `requirements.txt`.

**D3: Test-set LR generated with one fixed MATLAB-style bicubic for BOTH BSD100 and Urban100.**
- Source of HR: `huggingface.co/datasets/eugenesiow/{BSD100,Urban100}` (`data/*_HR.tar.gz`); archive
  hashes are in `data/manifest_archives.csv`.
- The same source ships x4 LR images, but the BSD100 ones could not be verified as MATLAB bicubic
  x4 of the mod-4 HR. Their mean abs difference was 2.57 grey levels, with a max of 62. No crop offset
  (0 to 1 px in either direction) or PIL bicubic reproduced them. Urban100's downloaded LR was close
  (mean abs diff 0.13) but not exact (max 29).
- The plan says: "standard benchmark bicubic X4 LR if available, otherwise one fixed MATLAB-style
  bicubic (antialiasing on) for all of them". Because the BSD100 LR is unverifiable, the fallback
  is applied to **both** test sets, so one known degradation is used everywhere.
- Generator: `utils/imresize.py`, a NumPy re-implementation of MATLAB `imresize(…, 1/4, 'bicubic')`
  (cubic a = -0.5, antialiasing on, symmetric padding, uint8 rounding), using NumPy 2.2.6.
- Validation: on DIV2K val images 0801-0810 it reproduces the **official** DIV2K MATLAB bicubic X4 LR
  with mean abs difference 0.10 grey levels (max 1-8; rounding-level). Staging aborts if the mean
  exceeds 0.25. Full numbers are in `data/benchmark/staging_report.json`.
- HR is cropped bottom/right to a multiple of 4 *before* downscaling. All 100 BSD100 images
  (481x321) were cropped to 480x320. Urban100 needed no crop. The staged HR files are already
  cropped.
- Impact: absolute BSD100 numbers may differ slightly from papers that used other LR files. All arms
  and the external baseline see identical inputs, so comparisons are unaffected.

**D4: DIV2K training images cached as uncompressed `.npy` (memory-mapped).**
Decoding a 2K PNG per 128x128 crop would starve the GPU. On first access each decoded image
(HR cropped to exactly 4x the LR size) is written to `data/_npy/` and then memory-mapped. This needs
about 6.7 GB of local disk for DIV2K train. Pixel values are identical to the PNGs, as tested in
`test_stream_independent_of_workers_and_cache`. Can be switched off with `data.use_npy_cache: false`.

**D5: Data-order definition (where the plan is silent on detail).**
For global sample index `k = iteration * 16 + j`:
- image = `permutation(seed, epoch = k // 800)[k % 800]`, so each epoch visits every image once;
- crop origin and flip/rotation flags come from `numpy PCG64(SeedSequence([seed, tag, k]))`.

The DataLoader yields whole effective batches (16) and the training loop splits them into
microbatches. The stream therefore does not depend on microbatch size, worker count, cache on/off,
or resume point (all tested). The 8 dihedral variants come from independent h-flip, v-flip and
transpose flags.

**D6: Training HR alignment for DIV2K.**
Training HR is cropped bottom/right to exactly 4x the provided LR size. All 900 DIV2K images are
already exact multiples, so this is a no-op, but the code checks it and raises an error on
inconsistent sizes.

## Phase 2: Generator and initialization

**D7: Init checkpoint = official ESRGAN `RRDB_PSNR_x4.pth` (reconstruction-only), verified.**
- Source: the ESRGAN authors' Google Drive folder `17VYV_SoZZesU6mbxz2dMAIccSSlqLecY`, linked from
  `github.com/xinntao/ESRGAN` README (file id `1pJ_T-V1dpb1ewoEra1TGSWl5e6H7M4NN`).
  SHA-256 `f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc`, 66,929,193 bytes.
  The Hugging Face copy `kadirnar/RRDB_PSNR_x4` is byte-identical (same SHA-256). It is used only
  as a fallback download in `scripts/fetch_pretrained.sh`, which checks the hash.
- Architecture verified, not assumed:
  - strict load into `models.RRDBNet`: 702 tensors, 0 missing, 0 unexpected, 0 shape mismatches,
    all fp32;
  - read from the weights: nb=23, nf=64, gc=32, 3->3 channels, exactly two upsampling convs;
  - 16,697,987 parameters;
  - output is bit-identical (max abs diff 0.0) to the authors' `RRDBNet_arch.py` with the same
    weights. The residual scale 0.2 and the nearest-neighbour + conv upsampling are therefore the
    same as the official code.
- Input range: [0,1]. The official `test.py` divides by 255 and feeds RGB (cv2 BGR read, then
  `[2,1,0]`).
- Channel order checked empirically on DIV2K val 0801-0810 (fp32, locked protocol):
  - RGB: PSNR-Y 31.612, LPIPS 0.2651, RSE_HF 2.256;
  - BGR: PSNR-Y 31.542, LPIPS 0.2663, RSE_HF 2.268;
  - RGB was better on PSNR in 9/10 images and on LPIPS in 8/10. **RGB kept.**
- Training data, from the ESRGAN README: "The RRDB_PSNR PSNR_oriented model trained with DF2K
  dataset (a merged dataset with DIV2K and Flickr2K)". `models/README.md` states the models were
  trained with the MATLAB bicubic kernel.
  **Unknown / not verifiable:**
  - whether the 100 DIV2K *validation* images were part of "DIV2K" in DF2K. The usual DF2K is
    DIV2K train (800) + Flickr2K (2650), but the README does not say;
  - whether BSD100 or Urban100 images were used in any way; nothing indicates it, but it cannot be
    verified;
  - training crop size, iterations and seed.
  **Consequence:** DIV2K-val numbers for the *init* may be optimistic if DIV2K val was seen.
  This affects all arms equally, because every arm starts from the same frozen checkpoint.
  Our own fine-tuning uses DIV2K train only.
- OST is not mentioned for the PSNR model (the ESRGAN paper's perceptual models reportedly add
  OST). The init is reconstruction-only, never the GAN-trained ESRGAN.
- Frozen: the file is read-only (chmod 444) and the config pins its path and hash. Every arm loads
  this same file. The fallback L1 training (plan step 5) was **not needed**.

**D8: External GAN baseline = official `RRDB_ESRGAN_x4.pth` (evaluation row only).**
Same Google Drive folder (file id `1TPrz5QKd8DHHt1k8SRtm6tMiPjz_Qene`). SHA-256
`65fece06e1ccb48853242aa972bdf00ad07a7dd8938d2dcbdf4221b59f6372ce`, byte-identical to
`kadirnar/RRDB_ESRGAN_x4`. Externally trained (DF2K + OST per the paper; possibly different
degradation and training details). It is never used as an initialization.

**D9: Evaluation protocol details where the plan is silent.**
- Whole-image inference, no tiling, fp32 with TF32 disabled on CUDA.
- LPIPS uses the same 4-px border shave as PSNR/SSIM/RSE, for one consistent evaluated region.
  lpips 0.1.4, AlexNet, version 0.1 linear weights.
- Studio-range Y is not rounded to integers before PSNR/SSIM (BasicSR convention).
- SSIM: 11x11 Gaussian (sigma 1.5), K1 0.01, K2 0.03, valid filtering, L = 255.
- Hann windows are symmetric (`np.hanning`) in RSE, matching the "symmetric Hann" of spectral_map.
- Empty radial bins are NaN and skipped (`nanmean`). SR and HR always have the same shape, so the
  same bins are skipped for both. At eval sizes (>= 312 px after the shave) no bin is empty.
- "Bicubic" baseline = MATLAB-style bicubic x4 upsampling (`utils/imresize.py`).
- `evaluate.py` refuses BSD100/Urban100 unless `docs/analysis_plan.md` is committed and
  `--test-set-ok` is passed.

## Phase 3: Discriminators, losses and training step

**D10: Spectral-norm power iteration runs exactly once per training iteration.**
PyTorch's `spectral_norm` updates its (u, v) estimate on every train-mode forward. With gradient
accumulation that would make the number of updates, and so sigma and the D outputs, depend on the
microbatch size. With 4 microbatches D_s would get 8 updates per iteration instead of 2; this was
measured as a test failure. So at the start of each D phase, `trainer.sn_power_iteration` advances
every SN layer of D_s and D_f by exactly one power iteration and switches them to eval mode. All
D-phase and G-phase forwards of that iteration then use the same sigma, and gradients still flow
through sigma = u^T W v. Tests confirm one update per iteration, and microbatch 1 vs 4 give
gradients equal up to float32 summation order (about 4e-5 relative).

**D11: On an all-zero image the spectral path gives a finite but exactly ZERO gradient.**
This follows from the specified transform. With m = sqrt(re^2 + im^2 + 1e-12), dm/dre = re/m = 0
when F = 0. The epsilon inside the sqrt keeps it finite, which the plan requires and the tests
check. A near-zero image (1e-3 x noise) already gets a non-zero gradient. No change to the locked
design.

**D12: Discriminator and statistics details where the plan leaves a choice.**
- D_s: padding 1 on the 4x4/s2 convs and on the 3x3 logit conv, so a 128x128 input gives 8x8
  patch logits. 2,761,153 parameters.
- D_f: 5 conv layers (channels 64-128-256-256-512, k3 s2 p1), global average pool, then a linear
  layer to 1 logit. The linear layer also has spectral norm, for consistency. 2,140,417
  parameters.
- spectral_map: symmetric Hann (`torch.hann_window(periodic=False)`), the same window family as
  the RSE metric.
- Spectral stats:
  - 2,000 crops; crop i takes its image index and HR origin from `rng(12345, i)`; any HR position,
    all 800 DIV2K train images, no augmentation;
  - mu / sigma are the mean / std over all crops and all 128x128 bins, in float64;
  - result: mu = 0.974338, sigma = 0.861529;
  - crop-list SHA-256 `b022d424...`, content hash `f9528b4c...`; file `configs/spectral_stats.json`;
  - figure: `docs/figures/spectral_stats.png`;
  - D_f and L_spec refuse to run if the stored hash does not match.

**D13: Module initialisation seeds.**
G, D_s and D_f are each built under their own seed (seed+1, +2, +3). So D_s starts identically in
every arm whether or not D_f exists. In Stage 2, G and D_s come from the snapshot and D_f starts
from seed+3.

**D14: AMP handling.**
- Loss arithmetic is in float32: hinge, L1, the VGG feature distance and the spectral terms are cast
  with `.float()`.
- The HR branches of VGG and L_spec run under `no_grad`.
- A G step skipped by GradScaler (gradient overflow) is counted in the log (`skipped_g_steps`).
- Any non-finite loss or logit stops training and writes `nonfinite_dump.pt`.
- 200 fp16 steps per arm ran with no non-finite loss (CPU fp16 emulation; the test is marked
  `slow`).

**D15: Stage 2 schedule details.**
- Data continues at global iteration = Stage-1 iterations + Stage-2 iteration, identical in every
  arm.
- LR milestones fall at stage iterations round(0.5 T2) and round(0.75 T2). They apply to every
  optimizer present, and the LR is set from the iteration index, so there is no scheduler state to
  resume.
- Ramp = min(1, i / 2000), with i the 0-based Stage-2 iteration, so the spectral term is exactly 0
  at i = 0.
- Resume reloads G, D_s, D_f, all optimizers and scalers, and truncates the logs to the checkpoint.
  A real SIGKILL + `--resume` gave bit-identical weights and optimizer states compared with an
  uninterrupted run (CPU, deterministic).

**D16: GPU validation automation (no design change).**
- `notebooks/gpu_validation_colab.py` (built into a Colab notebook by
  `scripts/build_colab_bundle.py`) runs every pending GPU item in order and stops safely if there is
  no CUDA GPU or the GPU is not a T4.
- `profile_generator.py` and `profile_step.py` have `--require-cuda` (exit 2 instead of a CPU
  fallback), save their JSON after every run and record non-OOM errors instead of losing the run.
- `gpu_check.py` records every check (a crash is a FAIL with its traceback), saves after each check,
  and marks results `valid_gpu_result` only on CUDA. Its `--cpu-dry-run` is a code-path test only.
- `fetch_pretrained.sh` now falls back to the HF mirror on a download error OR a SHA-256 mismatch;
  the pinned hashes are unchanged, so only byte-identical files are accepted.
- Microbatch rule (unspecified in the plan): the fastest microbatch whose peak reserved VRAM is
  <= 85% of GPU memory in ALL three arms, judged by the slowest arm. One value for all arms, so the
  arms stay comparable. The effective batch (16) and all hyperparameters are unchanged.

**D17: Microbatch from T4 profiling.**
- The T4 profile (2026-12-03, `results/phase3/profile_step.json`) measured every arm at microbatch
  16/8/4/2. All four fit within 85% of GPU memory in every arm; 16 is the fastest (slowest arm,
  dual, 2.26 it/s; peak reserved 2.77 GB).
- `data.microbatch = 16`, the same as the config already held, so effective batch 16 is one
  physical batch with no accumulation. No hyperparameter changed.
- The earlier CPU timing of the generator is kept as `results/phase2/profile_generator_cpu.json`;
  `results/phase2/profile_generator.json` now holds the T4 measurement.

**D18: Phase 2 completion audit (full DIV2K val, reproducible).**
- The RGB-vs-BGR check was first done on 10 val images (D7) and the alignment/colour check on 4. Both
  were re-run on all 100 val images with resumable, logged runs (`scripts/run_phase2_audit.sh`;
  `run.json` holds the command, config + SHA-256, checkpoint SHA-256, git commit; `dataset_manifest.csv`
  holds the HR/LR SHA-256 of every image, all matching `data/manifest.csv`).
- RGB vs BGR (100 images): PSNR-Y 30.9245 vs 30.8804 (RGB better on 90/100), SSIM-Y better on 91/100,
  LPIPS better on 76/100. **RGB stays.** BGR was better on PSNR for 10 images (0810, 0835, 0841, 0855,
  0856, 0857, 0875, 0892, 0896, 0898; largest BGR advantage 0.056 dB).
- Reproducibility: the new bicubic, init-RGB and BGR per-image values are identical (every stored digit)
  to the earlier Phase 2 runs.
- Interruption: the BGR run was stopped by a time limit after 87 images and resumed; only the remaining
  13 were computed (two starts recorded in its `run.json`).
- Alignment/colour thresholds were fixed before the run: best shift (0,0) on every image, |channel mean
  diff| <= 2 grey levels, chroma ratio init/HR >= 0.9.
- SR images (about 540 MB) are not committed; their pixel SHA-256 is in each `per_image.csv`.
- Visual inspection: the user reviewed all 100 contact-sheet triplets (Bicubic | SR | HR, order
  verified from the pixels) and recorded **PASS** on 2026-12-04
  (`results/phase2/audit/visual_inspection.md`). Noted: some fine-texture differences from HR remain,
  as expected for a PSNR-oriented model.

## Phase 4: Evaluation tools

**D19: Phase 4 evaluation tools.**
- PSNR/SSIM settings (unchanged since Phase 2, D9): studio Y (BT.601, as MATLAB rgb2ycbcr) from the
  clamped, rounded uint8 image; 4-px border shave; data range 255; SSIM with an 11x11 Gaussian window
  (sigma 1.5), K1 0.01, K2 0.03, valid filtering.
- Reference check (`scripts/check_metrics_reference.py`, `results/phase4/metric_reference_check.json`),
  5 DIV2K val images x (bicubic, init SR) = 10 pairs:
  - vs BasicSR v1.4.2 (commit 651835a1), with the images flipped RGB -> BGR because BasicSR's Y
    conversion expects BGR: max |diff| PSNR 2.3e-7 dB, SSIM 1.6e-9 (BasicSR converts to float32);
  - vs scikit-image on the same studio Y: PSNR identical, SSIM 1e-14;
  - LPIPS vs the lpips package's own uint8 conversion (`lpips.im2tensor`): 6e-8.
  - For information: passing RGB to BasicSR WITHOUT the flip changes PSNR by up to 0.70 dB.
- `metrics.rse(..., return_profiles=True)` also returns the two radial profiles L(k) and the 65 bin
  edges; `evaluate.py --save-profiles` saves them per image to `<out>/radial_profiles/<name>.npz`
  (part of the run identity, so a resume cannot mix runs with and without profiles).
- RSE tests (`tests/test_phase4_rse.py`): RSE(HR, HR) = 0; period-4 stripes (exactly 0.25
  cycles/pixel) raise RSE_HF with the largest change in the bin holding 0.25; blur gives a negative
  RSE_bias_HF; on float arrays RSE(a*HR, HR) = 2|ln a| for a = 0.5, 1.3, 2 (to 1e-6).
- The analysis plan is drafted as `docs/analysis_plan_DRAFT.md`, NOT frozen: the non-inferiority
  margins and the open details need the owner's approval. The test-set guard in `evaluate.py` looks
  only for a committed `docs/analysis_plan.md`, so the draft does not unlock BSD100/Urban100.

**D20: Analysis plan frozen.**
- `docs/analysis_plan.md` frozen on 2026-12-04 in commit
  `60e6dc36168b8c542a510f5abca1fec20e4278f9`; file SHA-256 `e1583509add468b2cc189a73d1f77bb17dc4d6f55f056f3de1a8af7a33bad90c`.
- Approved in full by the project owner: non-inferiority margins kept (LPIPS +0.005, PSNR -0.3 dB,
  SSIM -0.01, judged on the worse-side bound of the 95% paired bootstrap CI, on both test sets);
  paired percentile bootstrap (10,000 resamples, seeds 20240 BSD100 / 20241 Urban100); two-sided
  paired Wilcoxon; Holm over the 6 confirmatory RSE_HF tests; symmetric decision rules;
  "significantly opposite" = Holm-adjusted p < 0.05 AND bootstrap CI excluding 0 in the other arm's
  favour, on RSE_HF, same comparison, other test set; relative change = 100 x (mean(A) - mean(B)) /
  mean(B) with B the reference arm (not reported for the signed RSE_bias_HF).
- Verified before the freeze: no BSD100 / Urban100 image had been evaluated or used for tuning. The
  test images were only staged (mod-4 crop, MATLAB-style bicubic LR, D3), counted and shape-checked
  by data tests; no model output or metric was ever computed on them.
- The plan text must not change from here on; any later change would be logged as a new deviation.

**D21: Haar HF energy error defined (the plans name it but give no formula). APPROVED.**
- Neither `docs/project_plan.md` nor the frozen `docs/analysis_plan.md` (commit `60e6dc3`, not
  changed) defines this metric; the frozen plan only lists it as descriptive (sections 3 and 8).
- Chosen definition (to match RSE): full-range Y, 4-px shave, crop to a multiple of 4, 2-level
  orthonormal 2D Haar; E = energy of the level-1 and level-2 detail subbands per pixel (an
  approximate, orientation-dependent high-frequency measure over a range broadly comparable to the
  RSE_HF band, not equivalent to it); `haar_hf_bias = ln((E_SR + 1e-10) / (E_HR + 1e-10))`,
  `haar_hf_err = |haar_hf_bias|`, then the dataset mean and std.
- Other choices that were possible: 1 or 3 levels, a per-subband or relative (not log) error, another
  wavelet. Not used. The choice affects only descriptive numbers, never a decision rule.
- Unit tests: `tests/test_phase4_haar.py`. Validated on DIV2K val only (`scripts/validate_haar_div2k.py`,
  `results/phase4/haar_div2k_val/`); BSD100 / Urban100 not used. Details: `docs/haar_hf_metric.md`.
- `evaluate.py` now reports `haar_hf_err` and `haar_hf_bias`; the run identity has a `metric_set`
  field so older run folders are not resumed into the new column set.
- APPROVED by the project owner on 2026-12-04, implementation unchanged (implementation commit
  `3c65d879a6ec62d8559f376f4df794513bf28a3a`).
- Validation rerun from a clean checkout of that commit, DIV2K val only:
  `results/phase4/haar_div2k_val_rerun_3c65d87/` (run.json records the commit, no modified files);
  V1-V3 pass, 100/100, and the per-image CSV is byte-identical to the first run.

**D22: Phase 5 pilot design (owner decisions of 2026-12-04, P2 approved) - rebuild branch `phase5-rebuild`.**
- Relation to `main`: `main` commit `588e9b7` (2026-12-04 20:19 UTC) added a D22 describing the
  owner's pilot decisions and the FIRST Phase 5 implementation (`scripts/run_pilot.py`,
  `scripts/pilot_select.py`, `notebooks/pilot_colab.py`, `stage_data.sh --div2k-only`, the opt-in
  guard in `tests/test_real_data.py`). That implementation is not on this branch (rebuilt from
  `96d9e86`; `main` is not merged) and `main`'s D22 stays unchanged there as history. This entry
  records the same owner decisions for this branch, corrects the one statement of `main`'s D22 that
  is out of date (P2 "pending owner approval": D22 was committed at 20:19 UTC, P2 was approved at
  20:21 UTC) and does not describe `main`'s files. This branch's implementation is documented in
  `docs/phase5_run_protection.md`.
- Plan text: "PILOT (about 200 DIV2K train images, 3-5k iterations, judged on DIV2K val)"; the details
  below are not fixed by the plan.
- APPROVED by the owner on 2026-12-04 at 20:05 UTC:
  - P1: pilot Stage 1 = 2,000 iterations, G + D_s from the frozen init, on DIV2K train 0001-0200;
    its `final.pt` is the one shared snapshot of every pilot Stage-2 run.
  - P3: seven pilot Stage-2 runs: baseline; dual with λ_f 0.002 / 0.005 / 0.02; spectral_loss with
    λ_fft 0.01 / 0.1 / 1.0 (each λ tuned separately against the pilot baseline; no λ_f x λ_fft pairs).
  - P4: selection uses the final (4,000-iteration) DIV2K val numbers of each run (all 100 images).
  - P5: qualifies if LPIPS <= LPIPS(pilot baseline) + 0.005 (inclusive); the lowest RSE_HF among the
    qualifying runs; if none qualifies, the lowest LPIPS; exact ties go to the smaller λ.
  - P6: if the selected λ is at an edge, widen with the next predefined value (λ_f: 0.001 then
    0.0005 below, 0.05 then 0.1 above; λ_fft: 0.001 then 0.0001 below, 10 then 100 above), at most
    2 extra runs per arm.
  - P7: D_f collapse (dual runs only) = ALL of: mean d_f/loss < 0.05 over the last 1,000 iterations;
    mean(real logit - fake logit) > 4 over the same iterations; val RSE_HF or val LPIPS worse at the
    final validation (4,000) than at the previous one (2,000). A separate recovery rerun of that λ_f
    uses optim.lr_df = 2.5e-5; while a needed rerun is missing, the dual selection is NOT FINAL.
- APPROVED by the owner on 2026-12-04 at 20:21 UTC:
  - P2, option 2: "spectral weights ramp from zero to their target over the first 2,000 iterations
    of every Stage-2 run".
  - The second widening values: λ_f 0.0005 and 0.1; λ_fft 0.0001 and 100.
  - P7 procedure: the separate recovery rerun with lr_df = 2.5e-5, "preserving the original collapsed
    run and recording recovery as a deviation".
  - Budget: 20 aggregate T4 GPU hours, the initial planning budget for the final training and
    evaluation runs.
- P2 as approved and as configured on this branch (rebuild stage 1, commit `1ea1ff6`;
  `pilot.stage2_iters` 4000, `loss.spectral_ramp_iters` 2000, `train.lr_milestones_frac` [0.5, 0.75],
  `train.lr_gamma` 0.5; "Stage 2: 4,000 iterations per run" is listed among the approved settings in
  the owner's rebuild task of 2026-12-05):
  - every pilot Stage-2 run is 4,000 iterations long;
  - the spectral weight (λ_f for dual, λ_fft for spectral_loss; always 0 for baseline) is
    min(1, i / 2000) x λ, where i is the Stage-2 iteration: it ramps linearly from 0 to its target
    over the first 2,000 Stage-2 iterations (Stage 1 is G + D_s only and has no spectral term);
  - the ramp restarts at Stage-2 iteration 0 in every Stage-2 run: normal, widening and recovery runs;
  - a resumed run continues its ramp from the Stage-2 iteration saved in its checkpoint (it does not
    restart);
  - the learning rate of every optimizer is halved at Stage-2 iteration 2,000 and halved again at
    3,000 (x0.5 from 2,000, x0.25 from 3,000).
- Smoke test (M8) settings: Stage 1 10 iterations; Stage 2 10 iterations, dual arm only; 200 DIV2K
  training images; 5 DIV2K val images; val_every 10, ckpt_every 5, log_every 5; λ_f = 0.005.
  Sources: 10 + 10 iterations, dual arm, 5 DIV2K val images (owner, 2026-12-04 20:21 UTC);
  val_every / ckpt_every / log_every from the M8 run list of `588e9b7` (`main`,
  `scripts/run_pilot.py`), not set by the owner then; all of these, the 200 images and the λ_f pin
  to 0.005 confirmed by the owner on 2026-12-06. The ramp is not shortened for the smoke test, so its
  spectral weight stays below 10/2000 of λ_f. M8 has not been run.
- Earlier test-set file reads. `main`'s D22 records, verbatim: "tests/test_real_data.py: BSD100/Urban100
  files are no longer opened by default (count/size/hash checks and the loader test now need
  DDGAN_CHECK_TEST_SET_FILES=1; the loader test uses DIV2K val). Before this change the quick suite read
  their headers, one BSD100 image and sampled hashes (data integrity only; no model output or metric)."
  That record is unchanged. On this branch `tests/test_real_data.py` is the `96d9e86` version without
  that opt-in guard: four tests open BSD100/Urban100 files
  (`test_counts_and_4x_sizes[bsd100-100]`, `test_counts_and_4x_sizes[urban100-100]`,
  `test_eval_dataset_loads`, `test_manifest_sample`). The rebuild-branch suite runs reported to the
  owner deselect these four on the command line (`--deselect`); from the Stage 4 final suite on they
  also run with an audit hook that logs any BSD100/Urban100 file access, and none was logged. No model
  output or metric has been computed on BSD100 or Urban100.
