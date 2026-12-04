# Haar high-frequency energy error (Phase 4)

Status: implemented, unit-tested, validated on DIV2K val (0801-0900) only. BSD100 / Urban100 were
not used. The frozen analysis plan (`docs/analysis_plan.md`, commit `60e6dc3`, unchanged) lists this
metric as **descriptive only** (section 8): no tests, not in the Holm family, never in a decision rule.

## Definition (D21)

The project plan and the frozen analysis plan name the "Haar high-frequency energy error" but give no
formula. The definition below was chosen to match the RSE conventions and is logged in
`docs/deviations.md` D21. It needs the owner's approval before the final evaluation.

1. Input: uint8 RGB SR and HR (already clamped and rounded) -> full-range Y in [0, 1] (the same Y as
   RSE), 4-px border shave. Then crop at the bottom/right to a multiple of 4 (needed for 2 levels).
2. 2-level orthonormal 2D Haar transform. For each 2x2 block (a b / c d):
   LL = (a+b+c+d)/2, horizontal = (a+b-c-d)/2, vertical = (a-b+c-d)/2, diagonal = (a-b-c+d)/2.
   Level 2 is the same step applied to LL.
3. Levels 1 and 2 cover about 0.25-0.5 and 0.125-0.25 cycles/pixel: together the band above the LR
   Nyquist (0.125), the same band as RSE_HF (bins 16:64). Haar filters are not sharp, so the bands
   overlap their neighbours a little (a slow ramp still leaves a small, exactly known energy).
4. E = (sum of squared detail coefficients of levels 1 and 2) / (number of pixels after the crop).
5. Per image:
   - `haar_hf_bias = ln((E_SR + eps) / (E_HR + eps))`, eps = 1e-10.
     Negative = less HF energy than HR (blur); positive = more (noise, artifacts).
   - `haar_hf_err = |haar_hf_bias|`. 0 = same HF energy as HR; lower is better.
   Then the dataset mean and std, as for the other metrics.

Why a log ratio: it is symmetric (half or double the energy give the same error), it is in the same
units as RSE (ln power), and scaling the image by a gives exactly 2|ln a|, like RSE.

What it does NOT measure: where the energy is. Two images with the same HF energy but different
textures get error 0. It complements RSE_HF (which compares the radial spectrum bin by bin); read it
with LPIPS, spectra and crops.

## Implementation

- `metrics.py`: `haar_step`, `haar_hf_energy`, `haar_hf_error_from_y` (float Y input) and
  `haar_hf(sr, hr, border=4, levels=2, eps=1e-10, return_details=False)` (uint8 RGB input).
  Plain numpy, float64; no new dependency.
- `evaluate.py`: both `evaluate()` and `evaluate_resumable()` now add the columns `haar_hf_err` and
  `haar_hf_bias`. The run identity has a new `metric_set` field, so an older run directory (without
  the Haar columns) cannot be resumed into a new one by mistake.

## Unit tests (`tests/test_phase4_haar.py`, 10 tests)

| Test | Checks |
|---|---|
| identity | HR vs HR: error 0, bias 0 |
| orthonormal + reference | energy preserved (rel 1e-12); subbands equal an independent matrix-form Haar transform |
| constant image | no detail energy |
| frequency placement | 2-px checkerboard (0.5 c/px): level 1 only; period-4 stripes (0.25 c/px): level 2 only; ramp with slope s: exactly s^2/4 (level 1) and s^2 (level 2) |
| blur / noise | bicubic down+up: bias < 0 (same sign as RSE_bias_HF); added noise: bias > 0 |
| scaling | float image times a = 0.5, 1.3, 2: error = 2 ln a to 1e-7 (eps shifts it by about 3e-9) |
| odd size | cropped, not padded; pixels outside the crop do not matter |
| details / dtype | per-level energies returned; non-uint8 input refused |

## Validation on DIV2K val (`scripts/validate_haar_div2k.py`)

Data: the 100 DIV2K val pairs only (dataset fixed in the script). Inputs per image: HR itself, bicubic
(recomputed; pixel hash checked against the Phase 2 audit run) and the saved Phase 2 init outputs
(hash checked). Per-image results: `results/phase4/haar_div2k_val/per_image.csv`
(SHA-256 `920adeecbdea32c6db94e1bc64c17d6eacd9be63c96f6fc14c5c580539e5fb52`), with `run.json`, `dataset_manifest.csv`, `summary.json`.

Pass criteria fixed before the run, and results:

| Check | Result |
|---|---|
| V1 all values finite, no failed image (100/100 done, 0 failures) | PASS |
| V2 HR vs HR error = 0 on every image | PASS |
| V3 bicubic bias < 0 on every image | PASS |

Descriptive results (no pass/fail):

| | bicubic | init (RRDB_PSNR) |
|---|---|---|
| haar_hf_err mean (std) | 1.645 (0.459) | 0.566 (0.301) |
| haar_hf_err min / max | 0.748 / 2.763 | 0.060 / 1.293 |
| images with bias < 0 | 100/100 | 100/100 |
| mean E_SR / E_HR | 0.214 | 0.593 |
| sign agrees with RSE_bias_HF | 100/100 | 100/100 |
| Spearman(haar_hf_err, RSE_HF) | 0.873 | 0.750 |

Init has a lower Haar HF error than bicubic on 100/100 images (mean difference
-1.079). Both still have less HF energy than HR on every image, as expected
for a bicubic upscale and a PSNR-trained (L1) network. Because every bias is negative here, the error
equals minus the bias, and the two Spearman values are the same number. These are sanity results for
the metric, not results of the study.

```bash
python -m pytest -q tests/test_phase4_haar.py
```

```bash
python scripts/validate_haar_div2k.py
```
