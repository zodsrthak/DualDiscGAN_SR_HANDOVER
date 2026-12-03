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
