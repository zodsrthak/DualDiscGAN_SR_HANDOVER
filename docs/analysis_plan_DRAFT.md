# Analysis plan: DRAFT (not frozen)

**Status: DRAFT.** This file is NOT the frozen analysis plan. The frozen plan must be committed as
`docs/analysis_plan.md` BEFORE any BSD100 / Urban100 evaluation; `evaluate.py` refuses the test
sets until that exact file is committed. Freezing needs the project owner's approval, in particular
of the non-inferiority margins (section 5), which the project plan calls judgment calls to adjust
before freezing.

Sections 1-7 restate the locked project plan (section 5, "Analysis plan"). Section 8 lists details
the project plan leaves open and the simplest choice proposed for each; these are proposals until
frozen.

## 1. Arms

- **baseline**: G + D_s.
- **spectral_loss**: G + D_s + L_spec.
- **dual**: G + D_s + D_f.

All three start Stage 2 from the same Stage-1 snapshot, with the same data order, LR schedule and
number of iterations. The FINAL checkpoint of each arm is evaluated (no checkpoint selection).

## 2. Test data

BSD100 and Urban100 only (mod-4 cropped HR, MATLAB-style bicubic x4 LR, see deviations D3). These
sets are never used for tuning, checkpoint choice or training decisions.

## 3. Primary endpoint

RSE_HF (lower is better), per image, computed exactly as in `metrics.rse` (full-range Y, 4-px
shave, symmetric Hann window, 64 radial bins over (0, 0.5], HF = bins 17-64).

## 4. Primary comparisons (per dataset, 6 tests in total)

| ID | Comparison | Question |
|---|---|---|
| C1 | dual vs baseline | Does adversarial spectral supervision help? |
| C2 | spectral_loss vs baseline | Does any spectral term help? |
| C3 | dual vs spectral_loss | Does the adversarial form matter? |

- Unit: the per-image paired difference of RSE_HF (first arm minus second arm).
- Inference:
  - paired bootstrap 95% CI of the mean difference (10,000 resamples of images, fixed seed);
  - paired Wilcoxon signed-rank test;
  - Holm correction across the 6 tests (3 comparisons x 2 test sets).
- Report the mean and median difference and the relative change (mean difference / mean of the
  reference arm).

## 5. Non-inferiority (margins: TO BE CONFIRMED before freezing)

Relative to the reference arm of each comparison (the second arm), on each test set:

| Metric | Condition | Margin (plan default) |
|---|---|---|
| LPIPS | upper 95% CI bound of the increase | <= 0.005 |
| PSNR | lower 95% CI bound of the change | >= -0.3 dB |
| SSIM | lower 95% CI bound of the change | >= -0.01 |

## 6. Win rule

An arm wins a comparison only if ALL of these hold:

1. its RSE_HF is lower with Holm-adjusted p < 0.05 AND a bootstrap CI excluding 0, on at least one
   test set;
2. there is no significantly opposite result on the other test set;
3. the non-inferiority checks hold.

Otherwise the result is reported as a trade-off, no measurable difference, or inconclusive.

## 7. Reading the results

| Outcome | Interpretation |
|---|---|
| dual wins C1 and C3 | Adversarial spectral supervision adds value beyond a plain spectral loss. |
| spectral_loss wins C2, and dual does not win C3 | Spectral supervision helps; the adversarial form is not needed. |
| spectral_loss wins C3 | A plain spectral loss beats the adversarial one. |
| dual wins C1 only (C2 and C3 not won) | The adversarial arm helps, but this cannot be separated from a plain spectral term. |
| neither spectral arm wins against the baseline | No measurable benefit. |

Caveats to state in the report:

- one run per arm, so the CIs describe image-level uncertainty, not training-run variability;
- C1 cannot separate spectral content from simply adding adversarial weight (no control for that);
- the spectral_loss arm optimizes a log-spectrum distance close to RSE_HF, so RSE_HF may favour it
  by construction; read RSE_HF together with LPIPS, 2D spectra and crops.

Secondary metrics (descriptive only, no tests): LPIPS, PSNR, SSIM, full RSE, RSE_bias_HF, Haar
high-frequency energy error. The external GAN-trained ESRGAN row (D8) is reported with the same
protocol and marked as externally trained.

## 8. Details the project plan leaves open (proposed; confirm before freezing)

| Item | Proposal |
|---|---|
| Bootstrap CI type | Percentile interval (2.5th and 97.5th percentiles) of the resampled mean difference. |
| Bootstrap seed | 20240 (any fixed value; recorded with the results). |
| Wilcoxon details | Two-sided; `scipy.stats.wilcoxon` defaults (zero differences dropped, "wilcox" method). |
| Holm family | The 6 primary RSE_HF tests only; non-inferiority checks use CIs and are not Holm-corrected. |
| "Significantly opposite" (win rule 2) | Holm-adjusted p < 0.05 with the CI excluding 0 in the opposite direction. |
| Non-inferiority CIs | Paired bootstrap 95% CI (same resamples and seed as above) of the per-image difference of each metric. |
| Relative change | mean(difference) / mean(reference arm RSE_HF), in percent. |

## 9. Freezing checklist

- [ ] Owner confirms or adjusts the margins in section 5 and the choices in section 8.
- [ ] File copied to `docs/analysis_plan.md` with the status changed to FROZEN, and committed.
- [ ] Commit hash recorded here and in `docs/deviations.md`.
- [ ] Only after that: any BSD100 / Urban100 evaluation.
