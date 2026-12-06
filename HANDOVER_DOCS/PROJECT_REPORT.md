# DualDiscGAN_SR — Detailed Project Report

**Project:** Dual-Discriminator GAN with FFT-Based Spectral Supervision for 4× Single-Image Super-Resolution (course project CSE63)
**Report date:** 6 December 2026
**Code state described:** branch `phase5-rebuild`, commit `db92570`, plus the uncommitted Phase 5 work (Stage 4 and Stage 5 Groups 1–3), saved on GitHub as branch `handover-2026-12-06`.

> **Status in one sentence:** every building block (data, networks, losses, evaluation, statistics plan) is finished and verified. The pilot experiment's safety and selection code is mostly written but not finished or committed. **No GAN training has been run, so no research results exist yet.**

---

## Contents

1. [Summary of this chat (what was done in this session)](#1-summary-of-this-chat)
2. [Project report](#2-project-report)
3. [The project directory at a glance](#3-the-project-directory-at-a-glance)
4. [Every file explained](#4-every-file-explained)
5. [How the files work together](#5-how-the-files-work-together)
6. [What comes next](#6-what-comes-next)
7. [Glossary](#7-glossary)

---

## 1. Summary of this chat

This chat was a long development session for **Phase 5** (pilot preparation), followed by the **handover** of the project to a teammate.

### 1.1 Phase 5 development work done in this session

The project owner reviewed the work in stages and approved each one before the next began. Strict rules applied throughout: no GPU training, no pilot or smoke runs, no access to the BSD100/Urban100 test sets, no commits, no changes to the frozen analysis plan, and no weakening of tests.

| Step | What was built | Status |
|---|---|---|
| **Stage 4** | `train.py` now accepts **only** the approved pilot/smoke settings and refuses anything else before creating any file. It also checks the cached training images (`.npy`) against the original PNGs. | Done, uncommitted |
| **Stage 5, Group 1** | Documentation of the pilot design decisions (entry **D22** in `docs/deviations.md`), including the exact spectral-weight ramp (P2) and the smoke-test settings. | Done, approved |
| **Stage 5, Group 2** | **Evidence capture.** Training and validation logs are protected inside every checkpoint. After a crash, log lines the checkpoint can't vouch for are set aside, never deleted, and the validation is redone. Includes a correction for validations written after a checkpoint. | Done, approved |
| **Stage 5, Group 3** | **Pilot selection** (`pilot/selection.py`): picks λ by the approved rules, decides grid widening, detects D_f collapse, refuses everything on any doubtful evidence ("fail-closed"), and writes tamper-evident decision records. **Evidence anchor:** an append-only Git branch that stores copies of the run evidence. 45 new tests. | Done, **awaiting owner approval** |
| Groups 4–10 | Widening/recovery authorization, arm tests T1–T8, mutation tests M1–M10, documentation, full test audit, final report. | Not started |

The owner also made eleven written decisions on 6 Dec 2026 about how the pilot must behave. Examples: what counts as "worse", how recovery runs work, fail-closed selection, identical code for all pilot runs, and run naming. The decisions affecting the work so far are built in. The rest belong to Groups 4–10.

### 1.2 The handover

The owner asked for a beginner-friendly package so a teammate can take over without reading earlier chats. In this session:

1. **Inspected the repository.** It found 12 modified and 6 new uncommitted files, only two weight files (both pretrained downloads), and no trained checkpoints.
2. **Built `DualDiscGAN_SR_HANDOVER/`**, which holds:
   - the exact code, including uncommitted work (160 files, all checked byte-for-byte against the original);
   - a Git bundle with the full history, plus a patch of the uncommitted work;
   - setup and Colab guides;
   - the two weight files, with verified SHA-256;
   - all saved results and test reports;
   - training guides, pending tasks, known issues and warnings;
   - a stage-by-stage progress summary, checksums for every file, and a verification report.
3. **Ran the full CPU test suite** on the packaged code: **593 passed, 0 failed.**
   - 3 tests were skipped because no datasets are included.
   - 4 tests that read the test sets were deliberately excluded.
   - A first attempt was stopped by a full temporary disk, not by a code failure, and was rerun cleanly.
4. **Made a ZIP**, extracted it to a separate folder, and verified every checksum.
5. **Uploaded to GitHub** because the owner is on an iPad. The private repository **zodsrthak/DualDiscGAN_SR_HANDOVER** has 4 branches:

| Branch | Contents |
|---|---|
| `handover-package` | The complete handover folder, including the weight files |
| `handover-2026-12-06` | The code with the uncommitted Phase 5 work committed, plus `HANDOVER_DOCS/` |
| `phase5-rebuild` | The owner's Phase 5 branch, history unchanged |
| `main` | The older branch, unchanged |

**The original project folder was never modified:** no commits, resets, stashes or deletions.

---

## 2. Project report

### 2.1 The research question

Super-resolution (SR) turns a small, low-resolution (LR) image into a larger, high-resolution (HR) one. Here the scale is **4×**: a 64×64 test input becomes a 256×256 output, and training uses 32×32 → 128×128 crops.

GAN-based SR produces realistic texture, but the fine detail it invents often has the wrong **frequency content** (too smooth, too noisy, or with artificial patterns). The project asks two questions:

1. Does adding a **second discriminator that judges an image's FFT spectrum (D_f)** to a normal spatial GAN reduce frequency-domain error?
2. Does the **adversarial** form (a learned discriminator) matter, compared with a plain, fixed **spectral loss**?

**Any outcome is valid** (improvement, trade-off, no benefit, inconclusive), and results must be reported exactly as measured.

### 2.2 The three arms

| Arm | Networks | Generator loss |
|---|---|---|
| **baseline** | G + D_s | 0.01·L1 + 1.0·VGG + 0.005·adv_s |
| **spectral_loss** | G + D_s | baseline + **λ_fft · L_spec** |
| **dual** | G + D_s + **D_f** | baseline + **λ_f · adv_f** |

- **G (generator):** RRDBNet (ESRGAN-style), 23 blocks, 16,697,987 parameters. It starts from the official pretrained **RRDB_PSNR_x4.pth**, a pixel-accuracy model, not a GAN.
- **D_s (spatial discriminator):** a PatchGAN that gives a real/fake score for each patch of the RGB image.
- **D_f (spectral discriminator):** a small CNN that judges the **spectral map**: grey image → Hann window → FFT → log magnitude → fixed normalisation.
- **L_spec (spectral loss):** the mean absolute difference between the spectral maps of the generated and real images. The same transform as D_f, but with no learning.
- **Fair comparison:** the baseline never builds D_f or computes L_spec, and all arms share the same starting weights, data order and schedule.

### 2.3 Training design

- **Stage 1 (shared):** G + D_s from the pretrained weights, with a constant learning rate. Its final checkpoint is the single **snapshot** that every Stage 2 run starts from.
- **Stage 2 (one run per arm):**
  - every arm runs the same number of iterations from the same snapshot;
  - learning rate ×0.5 at 50% and again at 75% of Stage 2;
  - the spectral weight ramps linearly from 0 to its target over the first 2,000 iterations.
- **Each iteration:** the discriminators take one step on detached generator outputs, then G takes one step with the discriminators frozen. Gradients are clipped at 10. Mixed precision (fp16) is used, but the FFT always runs in fp32.
- **Optimiser:** Adam (0.9, 0.999). Learning rates: G 1e‑4, D_s 1e‑4, D_f 5e‑5. Effective batch 16.
- **Evaluation:** the **final** checkpoint of each arm, with no picking of a "best" checkpoint.

### 2.4 Data

| Dataset | Images | Use |
|---|---|---|
| DIV2K train | 800 | training (the pilot uses the first 200) |
| DIV2K validation | 100 | monitoring and choosing settings |
| BSD100, Urban100 | 100 each | **final test only.** Never used for any decision. |

### 2.5 Metrics and final judgement (frozen analysis plan)

- **Primary endpoint:** **RSE_HF**, the radial spectral error in the high-frequency band above the LR Nyquist frequency. Lower is better.
- **Also measured:** LPIPS (perceptual similarity), PSNR-Y and SSIM-Y.
- **Descriptive only:** RSE, RSE_bias_HF and the Haar HF energy error.
- **Comparisons:**
  - C1: dual vs baseline
  - C2: spectral_loss vs baseline
  - C3: dual vs spectral_loss

  Each comparison is made on both test sets, giving 6 tests in total.
- **Statistics:** paired bootstrap 95% confidence intervals plus Wilcoxon signed-rank tests, with Holm correction.
- **Non-inferiority margins:** LPIPS may not rise by more than 0.005, PSNR may not drop by more than 0.3 dB, and SSIM may not drop by more than 0.01.
- **Frozen:** the plan was fixed in commit `60e6dc3` before any test-set use. It must never be edited.

### 2.6 The pilot (Phase 5), approved design (decision D22)

| Item | Setting |
|---|---|
| Training images | the first 200 DIV2K train images; all 100 DIV2K validation images |
| Stage 1 | 2,000 iterations |
| Stage 2 | 7 runs × 4,000 iterations: baseline; dual with λ_f ∈ {0.002, 0.005, 0.02}; spectral_loss with λ_fft ∈ {0.01, 0.1, 1.0}. Validation at iterations 2,000 and 4,000. |
| Selection | A run "qualifies" if its LPIPS ≤ the baseline's LPIPS + 0.005. Pick the lowest RSE_HF among qualifying runs; if none qualifies, pick the lowest LPIPS. Exact ties go to the smaller λ. |
| Widening | If the chosen λ is at the edge of its grid, try the next value outward, with at most 2 extra runs per arm. λ_f: 0.001 then 0.0005 below; 0.05 then 0.1 above. λ_fft: 0.001 then 0.0001 below; 10 then 100 above. |
| D_f collapse | All three must hold: D_f loss < 0.05; real–fake logit gap > 4 over the last 1,000 iterations; validation RSE_HF or LPIPS worse at 4,000 than at 2,000. A collapsed run gets one **recovery** rerun with D_f learning rate 2.5e‑5. The original run is kept. |
| Smoke test (M8) | 10 + 10 iterations, dual arm only, λ_f 0.005, 5 validation images |
| Budget | 20 T4 GPU-hours (initial plan for the final runs) |

**Still PENDING:** λ_f, λ_fft, the main Stage 1 and Stage 2 lengths (the config holds placeholders of 30,000 and 20,000), and the re-estimated budget.

### 2.7 What has been achieved (verified evidence)

| Phase | Achievement |
|---|---|
| 1. Data | Exact 4× crop alignment. Same seed → identical batches. Kill and resume reproduces the batch stream byte for byte (2,500 batches). An interrupted save never corrupts the previous checkpoint. |
| 2. Generator | Output identical to the authors' code (max difference 0.0). Strict weight loading (702 tensors). RGB input confirmed better than BGR. Starting point on DIV2K val: **PSNR-Y 30.925, SSIM-Y 0.8486, LPIPS 0.2531, RSE_HF 1.902**, versus bicubic at 28.104 / 0.7744 / 0.4098 / 6.229. Audit: 9/9 PASS. |
| 3. Training step | Arms are isolated. λ = 0 gives gradients identical to the baseline. Resume is bit-identical. **T4 GPU validation: 19/19 PASS.** Speed ≈ 2.3 iterations/s with ≈ 2.8 GB peak memory at microbatch 16. |
| 4. Evaluation | PSNR/SSIM match BasicSR and scikit-image (differences ≤ 2.3e‑7 dB). LPIPS matches the lpips package. Haar metric validated. Analysis plan frozen. |
| 5. Pilot preparation | Run identity, protected resume, completed-run records, verified snapshot, enforced approved settings, protected logs, selection rules and evidence anchor. **593 CPU tests pass.** |

### 2.8 Important decisions log (`docs/deviations.md`)

| ID | Decision |
|---|---|
| D1–D2 | Development on CPU; PyTorch from PyPI |
| D3 | BSD100/Urban100 LR images generated with one fixed MATLAB-style bicubic (the downloaded LR couldn't be verified) |
| D4–D6 | DIV2K cached as `.npy`; exact data-order definition; HR alignment |
| D7–D9 | Starting weights = official RRDB_PSNR_x4 (verified); external ESRGAN for the evaluation row only; evaluation protocol details |
| D10–D15 | Spectral-norm iteration, zero-image gradient, discriminator details, seeds, AMP, Stage 2 schedule |
| D16–D18 | GPU validation automation; microbatch 16 from T4 profiling; Phase 2 full audit |
| D19–D21 | Evaluation tools; analysis plan frozen; Haar metric defined |
| D22 | Phase 5 pilot design (P1–P7), smoke settings, and the record of earlier test-set file reads |

---

## 3. The project directory at a glance

```
DualDiscGAN_SR/
├── train.py                 ← training program (Stage 1 / Stage 2, resume, records)
├── trainer.py               ← one training step for each arm
├── models.py                ← generator and both discriminators
├── losses.py                ← spectral map and all losses
├── data.py                  ← datasets, crops, deterministic order
├── metrics.py               ← PSNR, SSIM, LPIPS, RSE, Haar
├── evaluate.py              ← locked evaluation procedure
├── configs/                 ← all settings + frozen spectral statistics
├── pilot/                   ← Phase 5 protection, evidence and selection
├── utils/                   ← checkpointing, colour, seeding, resizing, weights, logs
├── scripts/                 ← stand-alone tools (data, weights, audits, profiling, GPU checks)
├── notebooks/               ← Colab GPU-validation notebook source
├── tests/                   ← ~600 automated tests
├── docs/                    ← plans, decisions, reports, figures, synopsis
├── results/                 ← saved results of finished checks
├── pretrained/              ← weight provenance record (.pth files added separately)
├── requirements.txt, pytest.ini, .gitignore, README.md
├── data/                    ← NOT in Git: datasets (created by download)
└── runs/                    ← NOT in Git: training output (currently empty)
```

---

## 4. Every file explained

**Legend:** 🆕 = new, uncommitted Phase 5 file · ✏️ = modified, uncommitted

### 4.1 Core program files (top level)

#### `train.py` ✏️ — the training program (658 lines)
The only program that trains networks. It is run from the command line.

**What it does, in order:**
1. **Reads options:**
   - `--mode` (smoke/pilot) and `--stage` (1/2);
   - `--arm` (baseline/spectral_loss/dual);
   - `--iters`, `--limit-images`, `--snapshot`, `--set key=value`;
   - `--resume`, `--run-dir`, `--run-id`, `--records-dir`;
   - `--recovery`, plus `--data-check` (the Phase 1 data-order test).
2. **Gatekeeper** (`check_run_request`): asks `pilot/config.py` whether the whole request is exactly an approved pilot or smoke run. If not, it lists every problem and stops **before creating anything**.
3. **Run identity:** builds the run's fingerprint with `pilot/identity.py`, covering code, data, config, software and model files.
4. **Cache check** (`verify_cache`): every cached `.npy` training image must equal its decoded PNG.
5. **Resume:**
   - finds the newest checkpoint and refuses if the identity changed;
   - checks the logs against the state stored in the checkpoint;
   - moves unverifiable log lines aside;
   - redoes a validation that the checkpoint doesn't cover.
6. **Stage 2 start:** loads the Stage 1 snapshot only through `pilot/snapshot.py`, which verifies it completely.
7. **Training loop:** calls `trainer.py` for each iteration.
   - Writes a log entry every `log_every` iterations, including the D_f values needed to detect collapse.
   - Saves an atomic checkpoint every `ckpt_every` iterations (stored with the log state).
   - Validates on DIV2K val every `val_every` iterations.
   - Checks mid-run that input files have not changed.
8. **Finish:**
   - writes `final.pt`, reads it back to verify it, and builds the run evidence from the logs;
   - writes a **completed-run record** (`pilot/records.py`) that can never be overwritten;
   - writes `final.json` last.

Main functions: `train`/`_train` (the run), `check_run_request` (gate), `validate` (DIV2K val), `verify_cache`, `verify_finished`, `check_inputs_unchanged`, `same_values`, `data_check`, `main`.

#### `trainer.py` — one training step (239 lines)
The `Trainer` class builds **only** the parts its arm needs: G, D_s, D_f for dual, and the spectral statistics for the spectral arms. Each iteration:

1. **D phase:** G makes SR images without gradients. D_s, and D_f in the dual arm, each take one hinge-loss step.
2. **G phase:** the discriminators are frozen. G's loss is computed (L1 + VGG + adversarial terms + the arm's spectral term), the gradient scaler is unscaled, gradients are clipped at 10, and G takes one step.

It handles microbatch accumulation, fp16 autocast with one GradScaler per optimiser, the spectral-weight ramp, and the Stage 2 learning-rate schedule. It runs exactly one spectral-norm power iteration per step (`sn_power_iteration`). All loss terms are logged raw and weighted.

#### `models.py` — the networks (198 lines)

| Item | Purpose |
|---|---|
| `ResidualDenseBlock5C`, `RRDB`, `RRDBNet` | The ESRGAN-style generator. Parameter names match the official code so the official weights load exactly. |
| `build_generator` | Builds G from the config |
| `PatchDiscriminator` / `build_disc_spatial` | D_s: 4×4 stride-2 convolutions 64→128→256→512, spectral norm, a 3×3 patch-logit convolution |
| `SpectralDiscriminator` / `build_disc_spectral` | D_f: spectral map → 5 × (conv, spectral norm, LeakyReLU) → global pooling → linear → one score |
| `load_verified_init`, `extract_state_dict`, `infer_rrdb_arch`, `InitCheckpointError` | Strict, hash-checked loading of the starting weights. Any mismatch is refused. |
| `count_params` | Parameter counting |

#### `losses.py` — the spectral map and all losses (116 lines)
- **`spectral_map(rgb)`** is the **one shared transform**, used identically for real and generated images by D_f and L_spec: full-range Y → ×255 → 2D Hann window → FFT in fp32 with autocast disabled → shift → magnitude → log(1+m) → (s − μ)/σ.
- **`load_spectral_stats`, `stats_hash`:** load and verify the frozen μ and σ.
- **Losses:**
  - `d_hinge_loss` and `g_hinge_loss` (GAN losses);
  - `l1_loss`;
  - `VGGLoss` (VGG-19 conv5_4 features before the ReLU, L1 distance);
  - `spectral_l1_loss` (L_spec).
- **Helpers:** `hann2d`, `log_magnitude`.

#### `data.py` — datasets (223 lines)
- **`TrainCropDataset`:** gives training sample *k* as a function of (seed, *k*) only. Everything about it is fixed by those two numbers: which image, the crop position, flips and rotation. So the data order is identical in every arm and after a resume.
- **`IterationBatchSampler`, `make_train_loader`, `build_train_dataset`, `train_pairs`:** build the training loader.
- **`align_hr_to_lr`, `mod_crop`, `augment_pair`:** exact 4× alignment and identical augmentation of the LR/HR pair.
- **`_ImageCache`:** reads and writes the memory-mapped `.npy` cache.
- **`PairedImageDataset`, `eval_dataset`:** whole-image datasets for evaluation.
- **`read_rgb`, `to_tensor`, `list_images`, `pair_paths`:** helpers.

#### `metrics.py` — evaluation metrics (178 lines)
All functions take uint8 RGB images (already clamped and rounded).

| Metric | Details |
|---|---|
| `psnr_y`, `ssim_y` | Studio-range Y channel, 4-pixel border shave (SSIM Gaussian 11×11, σ 1.5) |
| `LPIPSMetric` | AlexNet LPIPS on RGB |
| `rse` / `radial_log_power` | RSE, RSE_HF and RSE_bias_HF: 64 radial frequency bins over a Hann-windowed spectrum; HF = bins 16–63 (above the LR Nyquist) |
| `haar_hf` (+ `haar_step`, `haar_hf_energy`, `haar_hf_error_from_y`) | 2-level Haar high-frequency energy error and bias (D21) |
| `shave`, `check_pair`, `tensor_to_uint8` | Helpers |

FID is not implemented.

#### `evaluate.py` — the locked evaluation procedure (231 lines)
Runs a method (`--method bicubic` or `rrdb --ckpt ...`) on a dataset with the fixed protocol: fp32 inference → clamp → round to uint8 → all metrics. It writes per-image CSVs and a summary, can resume (`--resume`), and can save images or spectral profiles.

**Safety:** it refuses BSD100/Urban100 unless the analysis plan is committed **and** `--test-set-ok` is given. **Do not use `--test-set-ok` yet.**

### 4.2 `configs/`

| File | Purpose |
|---|---|
| `default.yaml` | **Every setting in one place:** seed, scale, paths, data (crops, batch 16, microbatch 16), generator, D_s, D_f, spectral map, loss weights, optimiser, training lengths, the approved pilot section, budget, evaluation and RSE settings. λ_f 0.005 and λ_fft 0.1 here are **placeholders, not selected values.** |
| `spectral_stats.json` | The frozen μ = 0.974338 and σ = 0.861529 of the log-spectrum, computed from 2,000 fixed-seed DIV2K training crops, with the seed and hashes. Verified on every load. |

### 4.3 `pilot/` — Phase 5 protection, evidence and selection

| File | Purpose |
|---|---|
| `__init__.py` | Marks the folder as a package |
| `config.py` ✏️ | **The approved settings, written in code.** `APPROVED` lists every approved value, so editing the YAML can't change what is allowed. `validate_config`, `validate_run_config` and `validate_run_request` check a whole run request (mode, stage, arm, iterations, images, λ, recovery, records folder) and list every problem. Widening values and recovery are refused unless explicitly authorized. |
| `identity.py` ✏️ | **The run fingerprint.** SHA-256 of everything that can change a result: run settings, parsed config, preprocessing, model files (starting weights, spectral stats, VGG/AlexNet/LPIPS weights), every data file and manifest row, every source file in `train.py`'s import graph (`code_files`), software versions, and the snapshot. `compare` lists any difference and blocks a resume. |
| `records.py` ✏️ | **Completed-run records.** One JSON file per finished run, stored outside the run folder (`results/phase5/run_records/` for pilot, `smoke_run_records/` for smoke). It holds hashes of `final.pt`, the identity and the evidence, plus the Git commit. It is created exclusively and never overwritten, and an unreadable record is refused, never replaced. |
| `snapshot.py` ✏️ | **Stage 1 snapshot verification** (`load_verified_snapshot`). Reads the file once and checks it in two phases: (1) the raw bytes against `final.json` and the record, before anything is unpickled; (2) a restricted load, then checks of completeness, iterations, provenance (same folder), identity and config compatibility. Copied, edited or incomplete snapshots are refused. |
| `evidence.py` 🆕 | **Run evidence and the evidence anchor.** Log windows carry iteration counts and sums. Every checkpoint stores the hashes of the logs. On resume the logs must match, otherwise the run is marked failed. `build_evidence` checks that the logs cover every iteration, the learning-rate schedule matches, and the right validations exist with finite values, and it computes the collapse measurements. `verify_completed_run` rebuilds the evidence from the logs. The **anchor** functions (`anchor_run`, `anchor_decision`, `verify_anchor_history`, `check_against_anchor`) copy evidence to the append-only orphan branch `phase5-pilot-evidence` through a separate worktree and refuse checkpoints, conflicts and rewritten history. |
| `selection.py` 🆕 | **Pilot λ selection** (P4–P7). `verify_inputs` checks every record, log, `final.pt`, identity, source commit and anchored copy. Any problem gives a **REFUSED** decision. `collapse` applies the 3-condition test. `select_arm` applies qualification, ties, the fallback, edge widening (counting collapsed runs) and the recovery rules, and returns FINAL or NOT FINAL. `decide` writes an immutable decision file named by its content hash in `results/phase5/pilot_decisions/`. |

### 4.4 `utils/` — helpers

| File | Purpose |
|---|---|
| `__init__.py` | Package marker |
| `checkpoint.py` | `atomic_save` (temp file → fsync → rename, so a crash never leaves a half-written file), `load_checkpoint` (restricted loading), `find_latest`, `ckpt_path` (`checkpoints/iter_XXXXXXX.pt`), `save_training_state`, `resolve_resume`, `sha256_file` |
| `color.py` | Colour adapters: `to_vgg` (ImageNet normalisation), `to_lpips` ([0,1]→[−1,1]), `rgb_to_y_studio` (for PSNR/SSIM), `rgb_to_y_full` (for the FFT, RSE and spectral loss) |
| `seed.py` | Counter-based randomness: `seed_everything`, `rng_for`, `sample_rng`, `epoch_permutation`, so sample *k* depends only on (seed, *k*) |
| `imresize.py` | MATLAB-compatible bicubic resizing in pure NumPy, used to generate and verify the test-set LR images |
| `pretrained.py` | Pinned, restricted loading of the VGG-19, AlexNet and LPIPS weights: SHA-256 checked, read once, never runs code from a file, verified downloads |
| `runinfo.py` | `load_config` (with `--set` overrides), `env_info` (versions and hardware), `write_run_info` |
| `runrecord.py` | `ResumableRun`: resumable, auditable per-image evaluation runs (`run.json`, dataset manifest, incremental rows, git state) |

### 4.5 `scripts/` — stand-alone tools

**Data and weights**

| File | Purpose |
|---|---|
| `stage_data.sh` | Downloads and unpacks DIV2K **and BSD100/Urban100**, normalises the test sets, writes the manifest, and protects the files. ⚠️ It also downloads the test sets; use the DIV2K-only commands in the installation guide instead. |
| `prepare_benchmarks.py` | Mod-4 crop of the test-set HR images and MATLAB-style bicubic LR generation (D3) |
| `make_manifest.py` | Writes `data/manifest.csv` (path, size, SHA-256 of every staged image) |
| `protect_data.py` | Makes the DIV2K files and the manifest read-only (`--unlock` to undo) |
| `fetch_pretrained.sh` | Downloads both ESRGAN weight files and checks their SHA-256 (Google Drive, then a Hugging Face mirror) |

**Phase 2 checks and audit**

| File | Purpose |
|---|---|
| `check_alignment.py` | Alignment figure and ±1-pixel shift test from the real loader |
| `verify_init.py` | Shift test and colour check of the starting weights on DIV2K val, plus a crops figure |
| `compare_official_arch.py` | Compares our RRDBNet with the authors' code on the same weights |
| `profile_generator.py` | Parameter count, speed and GPU memory of the generator at the training crop size |
| `write_init_record.py` | Builds `pretrained/INIT_RECORD.json` from files on disk (no hand-typed numbers) |
| `run_phase2_audit.sh` | Runs the full Phase 2 audit pipeline |
| `audit_init_full.py` | Alignment and colour audit on all 100 DIV2K val images |
| `compare_runs.py` | Paired per-image comparison of two evaluation runs (for example RGB vs BGR) |
| `labelled_contact_sheets.py` | Builds and verifies labelled visual-review sheets |
| `phase2_audit_report.py` | Writes `docs/phase2_audit.md` from the evidence files (PASS/FAIL/NOT RUN) |

**Phase 3 and 4 tools**

| File | Purpose |
|---|---|
| `compute_spectral_stats.py` | Computes the frozen μ/σ for the spectral map and the radial-profile figure |
| `profile_step.py` | Full-step speed and memory per arm; recommends the microbatch |
| `gpu_check.py` | Real CUDA checks: FFT stays fp32 under autocast, gradient flow, 200 fp16 steps per arm |
| `build_colab_bundle.py` | Builds the Colab ZIP and notebook from **committed** code only. ⚠️ Do not run now. |
| `check_metrics_reference.py` | Compares our PSNR/SSIM with BasicSR v1.4.2 and scikit-image |
| `validate_haar_div2k.py` | Validates the Haar metric on DIV2K val only |

**Phase 5 tools**

| File | Purpose |
|---|---|
| `benchmark_identity.py` | Times the run-fingerprint calculation on the real pilot inputs (DIV2K only) |
| `anchor_evidence.py` 🆕 | Command-line front end for the evidence anchor (`run`, `decision`, `verify`). ⚠️ Must not be run on the real repository before the pilot is authorized. |

### 4.6 `notebooks/`

| File | Purpose |
|---|---|
| `gpu_validation_colab.py` | Source of the Phase 2/3 Colab GPU-validation notebook. It checks for a T4, mounts Drive, installs packages, verifies weights, runs all GPU checks, and writes a PASS/FAIL report. It was used successfully on 3 Dec 2026. **No pilot notebook exists on this branch.** |

### 4.7 `tests/` — about 600 automated tests (CPU, synthetic data)

**Base**

| File | What it tests |
|---|---|
| `conftest.py` ✏️ | Shared fixtures (synthetic data, tiny configs). An automatic guard fails any test that touches the real records or decisions folders, or the repository's Git branches and worktrees. |
| `__init__.py` | Package marker |

**Phases 1–4**

| File | What it tests |
|---|---|
| `test_checkpoint.py` | Atomic save; killing a save mid-write keeps the previous file; finding the latest checkpoint and resuming |
| `test_color.py` | Colour adapter endpoints and ranges |
| `test_data.py` | Shapes, exact 4× alignment, reproducible order, resume, independence from workers/microbatch/cache, epoch coverage |
| `test_models.py` | Parameter count, 4× output, no output activation, no batch norm, strict loader |
| `test_metrics.py` | PSNR/SSIM identities, shave, uint8 enforcement, RSE signs, radial bins, LPIPS |
| `test_phase3.py` | Hinge values, FFT sinusoid peak, fp32 FFT under autocast, gradient flow through D_f and L_spec, arm isolation, λ = 0 equivalence, fp16 stability |
| `test_phase4_rse.py` | Plan tests for RSE: zero on identity, stripes raise RSE_HF, blur gives negative bias, scaling gives 2·ln a |
| `test_phase4_haar.py` | Haar metric: identity, orthonormality, frequency placement, blur/noise signs |
| `test_eval_resume.py` | Resumable evaluation: incremental rows, failures, no repeats, identity guard |
| `test_evaluate_guard.py` | The test sets are refused without the frozen plan |
| `test_real_data.py` | Checks on staged real data; skipped without data. ⚠️ 4 of its tests open BSD100/Urban100 files and must always be deselected. |

**Phase 5**

| File | What it tests |
|---|---|
| `test_p5_config.py` | Approved values match the owner's decisions; every key is enforced; λ grids; recovery |
| `test_p5_resume.py` ✏️ | Interrupted + resumed run equals an uninterrupted run; any changed input, config or code blocks a resume; the import-graph audit |
| `test_p5_snapshot.py` ✏️ | Snapshot creation and verification; copied, edited, symlinked or incomplete snapshots are refused |
| `test_p5_hardening.py` ✏️ | Restricted loading (malicious files never execute); mid-run data change detection |
| `test_p5_init.py`, `test_p5_init_single_read.py` | Starting weights are read once, hash-checked, and exactly those bytes are loaded |
| `test_p5_pretrained.py` | Pinned VGG/AlexNet/LPIPS weights; wrong hashes refused; no network used |
| `test_p5_enforcement.py` 🆕 | Every planned pilot/smoke run passes the gate; every unapproved request is refused before anything is created |
| `test_p5_evidence.py` 🆕 | Log evidence: 16 kinds of defective logs, tampering, resume refusals, validation rerun after a crash, exact collapse window |
| `test_p5_selection.py` 🆕 | Selection rules, fail-closed refusals, widening and recovery rules, exact thresholds, the anchor branch, immutable decisions |

### 4.8 `docs/`

| File | Purpose |
|---|---|
| `project_plan.md` | The **locked design** and phase plan. Do not change the design. |
| `synopsis_CSE63.pdf` | The original project synopsis |
| `analysis_plan.md` | The **FROZEN** statistics plan (commit `60e6dc3`). Never edit it. |
| `analysis_plan_DRAFT.md` | The approved draft (history) |
| `deviations.md` ✏️ | Every decision and deviation, D1–D22 |
| `phase5_run_protection.md` ✏️ | Detailed description of Phase 5 run protection (identity, records, snapshot, restricted loading, resume equivalence, enforced settings) |
| `phase2_audit.md` | Phase 2 audit report (9/9 PASS) |
| `phase3_status.md` | Phase 3 status and T4 validation (19/19 PASS) |
| `haar_hf_metric.md` | Definition and validation of the Haar metric |
| `env_phase1.json` | Software and hardware record of Phase 1 |
| `figures/alignment.png` | Crop-alignment figure |
| `figures/spectral_stats.png` | Radial spectrum figure for the frozen statistics |

### 4.9 `results/` — saved results of finished checks

| Folder | Contents |
|---|---|
| `phase2/` | Bicubic and starting-weight results on DIV2K val (`val_bicubic`, `val_init`), RGB/BGR test (`order_*`), full audit (`audit/`), alignment/colour check (`verify_init`), visual review sheets, generator profile, architecture comparison, weight provenance |
| `phase3/` | GPU check and full-step profiles |
| `phase4/` | Metric reference check; Haar validation on DIV2K val (plus a rerun) |
| `phase5/stage2_identity_benchmark/` | Timing of the run-fingerprint calculation (not a training result) |
| `gpu_validation_t4/20261203T180453Z/` | The Colab T4 validation report, status, logs and JUnit XML |

### 4.10 `pretrained/` and top-level configuration files

| File | Purpose |
|---|---|
| `pretrained/INIT_RECORD.json` | Provenance of the starting weights: source, SHA-256, strict-load report, unknowns, and DIV2K-val numbers for bicubic and the starting weights |
| `pretrained/init/RRDB_PSNR_x4.pth` | Starting weights (not in Git; provided in the handover package). SHA-256 `f372b59f…13da6cc`. |
| `pretrained/external/RRDB_ESRGAN_x4.pth` | GAN-trained ESRGAN for the external comparison row only (not in Git). SHA-256 `65fece06…f6372ce`. |
| `requirements.txt` | Pinned package versions (torch 2.6.0, torchvision 0.21.0, numpy 2.2.6, lpips 0.1.4, …) |
| `pytest.ini` | Test settings (test folder, the `slow` marker) |
| `.gitignore` | Keeps data, runs, weights, caches and generated images out of Git |
| `README.md` ✏️ | Technical summary of the project and every phase, with commands |

---

## 5. How the files work together

```
                    configs/default.yaml
                            │
python train.py ──► pilot/config.py      "Is this exactly an approved run?"   (no → stop, nothing created)
        │
        ├──► pilot/identity.py           fingerprint: code, data, config, software, models
        ├──► verify_cache                .npy cache == PNG images
        ├──► pilot/snapshot.py           (Stage 2) verified Stage-1 snapshot
        ├──► data.py + utils/seed.py     deterministic crops
        ├──► trainer.py ──► models.py + losses.py     one D step, one G step
        ├──► utils/checkpoint.py         atomic checkpoints (+ log state from pilot/evidence.py)
        ├──► validate (metrics.py)       DIV2K val at 2,000 and 4,000
        └──► final.pt → pilot/evidence.py (evidence) → pilot/records.py (record) → final.json

All pilot runs ──► scripts/anchor_evidence.py ──► branch phase5-pilot-evidence
               ──► pilot/selection.py ──► decision (λ chosen, widen?, recovery?) in results/phase5/pilot_decisions/

Final checkpoints ──► evaluate.py + metrics.py ──► statistics per docs/analysis_plan.md
```

---

## 6. What comes next

1. **Owner approves Group 3**, then **Groups 4–10** are built: widening and recovery authorization, standard run names, arm tests, mutation tests, documentation, full audit.
2. **Commit all Phase 5 code** as one frozen revision (required before the pilot).
3. Build the pilot Colab notebook from that commit.
4. **Smoke test (M8)**, only with explicit owner authorization.
5. **Pilot:** Stage 1, then 7 Stage 2 runs. Anchor the evidence, run the selection, and do widening or recovery runs as authorized, until both arms are FINAL.
6. **Freeze final settings:** λ_f, λ_fft, the run lengths and the budget, with a new deviations entry.
7. Implement the **main** training mode, then run main Stage 1 and the 3 Stage 2 arms.
8. **Final evaluation** on BSD100/Urban100 (first and only use) plus the external ESRGAN row.
9. **Statistics and the final report**, reported exactly as measured.

**Do not do yet:** any training, the smoke test, BSD100/Urban100 access, `evaluate.py --test-set-ok`, building a Colab bundle, `scripts/anchor_evidence.py` on the real repository, editing `docs/analysis_plan.md`, or changing approved settings.

---

## 7. Glossary

| Term | Meaning |
|---|---|
| SR / LR / HR | Super-resolved output / low-resolution input / high-resolution ground truth |
| GAN | Generator + discriminator trained against each other |
| FFT | Fast Fourier Transform: converts an image to its frequencies |
| Arm | One version of the method being compared |
| Pilot | Small, short experiment to choose settings |
| Smoke test | A 10-iteration run that only checks the pipeline works |
| Checkpoint | Saved network weights and training state |
| Snapshot | The final Stage 1 checkpoint shared by all Stage 2 runs |
| λ (lambda) | Weight of a loss term |
| LPIPS | Learned perceptual image similarity (lower = more similar) |
| RSE_HF | High-frequency radial spectral error (lower = better) |
| SHA-256 | A file fingerprint; any change gives a different value |
| Fail-closed | When in doubt, refuse, rather than accept |
| Evidence anchor | Append-only Git branch holding copies of run evidence, to detect tampering |
