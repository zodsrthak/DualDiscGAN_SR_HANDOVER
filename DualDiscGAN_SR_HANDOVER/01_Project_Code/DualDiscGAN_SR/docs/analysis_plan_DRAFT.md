# Analysis plan: DRAFT v3 (SUPERSEDED by the frozen docs/analysis_plan.md)

**Status: DRAFT v3. NOT frozen.**
The frozen plan will be committed as `docs/analysis_plan.md`; `evaluate.py` refuses BSD100 /
Urban100 until that exact file is committed. This draft does not unlock the test sets.

Owner decisions already recorded (2026-12-04): non-inferiority margins KEPT (LPIPS +0.005,
PSNR -0.3 dB, SSIM -0.01); statistical methods APPROVED (paired percentile bootstrap, 10,000
resamples, fixed recorded seed, 95% CIs, two-sided paired Wilcoxon signed-rank test, Holm correction
across the six confirmatory RSE_HF comparisons). Draft v2 approved in full, including the
symmetric decision rules and the definition of "significantly opposite" (section 6). v3 adds only
the definition of the relative percentage change (section 5.1), as requested by the owner.

## 1. Arms and checkpoints

| Arm | Components |
|---|---|
| baseline | G + D_s |
| spectral_loss | G + D_s + L_spec |
| dual | G + D_s + D_f |

All arms continue from the same Stage-1 snapshot, with the same data order, LR schedule and number
of Stage-2 iterations. The FINAL checkpoint of each arm is evaluated; no checkpoint selection.

## 2. Test data

BSD100 (100 images) and Urban100 (100 images): mod-4 cropped HR, MATLAB-style bicubic x4 LR
(deviation D3). Never used for tuning, checkpoint choice or any training decision. Evaluation uses
the locked protocol: fp32 inference, clamp, round to uint8, then metrics.

## 3. Metrics and directions

| Metric | Better | Role |
|---|---|---|
| RSE_HF | lower | primary endpoint |
| LPIPS (AlexNet) | lower | non-inferiority + secondary |
| PSNR-Y (studio Y, 4-px shave) | higher | non-inferiority + secondary |
| SSIM-Y (Gaussian 11x11, sigma 1.5, 4-px shave) | higher | non-inferiority + secondary |
| RSE, RSE_bias_HF, Haar HF energy error | descriptive | secondary only (no tests) |

## 4. Confirmatory comparisons (6 tests)

| ID | Arm A | Arm B (reference) | Question |
|---|---|---|---|
| C1 | dual | baseline | Does adversarial spectral supervision help? |
| C2 | spectral_loss | baseline | Does any spectral term help? |
| C3 | dual | spectral_loss | Does the adversarial form matter? |

Each comparison is tested on BSD100 and on Urban100: 3 x 2 = 6 confirmatory tests.

For comparison A vs B on test set s, the per-image paired difference is

    d_i = RSE_HF(A, image i) - RSE_HF(B, image i)

so d_i < 0 means arm A has lower (better) RSE_HF on image i.

## 5. Statistical methods (approved)

**Bootstrap (paired percentile, 95%).**
- For each test set, draw ONE matrix of 10,000 x n image indices with replacement (n = images in the
  set), from `numpy.random.default_rng(seed)`, where seed = 20240 for BSD100 and 20241 for Urban100.
  The seeds are recorded with the results.
- The same index matrix is used for every comparison and every metric on that test set, so all CIs
  on a test set come from the same resamples.
- Each resample gives the mean of the per-image differences; the 95% CI is the 2.5th and 97.5th
  percentile of the 10,000 resampled means (`numpy.percentile`, default linear interpolation).

**Wilcoxon signed-rank test.** Two-sided, on the n paired differences d_i; `scipy.stats.wilcoxon`
(scipy 1.15.3) with its defaults: zero differences dropped (`zero_method="wilcox"`), `method="auto"`.

**Holm correction.** Over exactly the 6 confirmatory RSE_HF p-values. Sort ascending
p_(1) <= ... <= p_(6); adjusted p_(k) = max over j <= k of min(1, (6 - j + 1) * p_(j)).
A result is significant when its Holm-adjusted p < 0.05. Non-inferiority checks are CI-based and are
not part of the Holm family.

**Reported for every confirmatory test:** mean and median of d_i, the 95% bootstrap CI of the mean,
the raw and Holm-adjusted p, and the relative change (5.1).

### 5.1 Relative percentage change (clarified in v3)

For a comparison A vs B on one test set, with B the reference arm (section 4) and the means taken
over the same images:

    relative change (%) = 100 x (mean(A) - mean(B)) / mean(B)

Because both means are over the same paired images, this equals 100 x mean(d_i) / mean(B).
How to read the sign for each metric (A compared with B):

| Metric | Better | A improves on B when the relative change is |
|---|---|---|
| RSE_HF (primary) | lower | negative (e.g. -10% = A has 10% lower RSE_HF) |
| RSE | lower | negative |
| LPIPS | lower | negative |
| PSNR-Y | higher | positive |
| SSIM-Y | higher | positive |

RSE_bias_HF is signed (negative = less HF power than HR, positive = more; closer to 0 is better), and
its mean can be near 0 or negative, so no relative change is reported for it; only the means and the
absolute difference mean(A) - mean(B). Relative changes are descriptive and never enter a decision
rule; decisions use only section 6.

## 6. Decision rules

### 6.1 Direction of an RSE_HF result on one test set

For comparison A vs B on test set s, with Holm-adjusted p (from the Wilcoxon test on d_i) and the
95% bootstrap CI [L, U] of mean(d_i):

| Label | Condition | Meaning |
|---|---|---|
| **favours A** | Holm-adjusted p < 0.05 AND U < 0 | A has significantly lower RSE_HF |
| **favours B** | Holm-adjusted p < 0.05 AND L > 0 | B has significantly lower RSE_HF |
| **no measurable difference** | Holm-adjusted p >= 0.05 AND L <= 0 <= U | |
| **unclear** | any other case (the test and the CI disagree) | |

### 6.2 "Significantly opposite"

For an arm X claiming a win over the other arm Y in a comparison, a **significantly opposite result**
on a test set is a result labelled **favours Y** on that test set, i.e. ALL of:

- metric: RSE_HF (the primary endpoint only; other metrics never count as "opposite");
- comparison: the same comparison (C1, C2 or C3), on the other test set;
- direction: Y has the LOWER RSE_HF, i.e. mean(d) in the opposite direction from the claimed win;
- threshold: the **Holm-adjusted** Wilcoxon p < 0.05 (not the raw p) AND the 95% bootstrap CI
  excludes 0 on the opposite side (L > 0 when X = A; U < 0 when X = B).

A result on the other test set that is merely not significant, or "unclear", is NOT significantly
opposite.

### 6.3 Non-inferiority (margins kept)

For a claimed win of arm X over arm Y, on EACH test set, with per-image differences
Delta_i = metric(X, image i) - metric(Y, image i) and the 95% paired bootstrap CI [L, U] of
mean(Delta_i) (same resamples as 5.):

| Metric | Better | Non-inferior if | Margin |
|---|---|---|---|
| LPIPS | lower | U <= +0.005 (the worst plausible increase is at most 0.005) | +0.005 |
| PSNR | higher | L >= -0.3 dB (the worst plausible decrease is at most 0.3 dB) | -0.3 dB |
| SSIM | higher | L >= -0.01 (the worst plausible decrease is at most 0.01) | -0.01 |

- The bound used is always the one on the "worse" side of each metric: the upper bound for LPIPS
  (higher = worse) and the lower bound for PSNR and SSIM (lower = worse). These are bounds of the
  two-sided 95% CI (equivalently a one-sided 97.5% bound).
- A bound exactly equal to the margin passes.
- Non-inferiority must hold on BOTH test sets, for all three metrics.
- The reference for non-inferiority is always the OTHER arm of the comparison (Y), so the rule is the
  same whichever arm claims the win. (For C1/C2 claims by the spectral arm and C3 claims by dual,
  Y is the reference arm named in section 4; for a C3 claim by spectral_loss, Y = dual.)

### 6.4 Outcome of each comparison

Apply 6.1 to both test sets, then:

| Outcome | Rule |
|---|---|
| **X wins** | "favours X" on at least one test set, AND no "favours Y" on the other (6.2), AND non-inferiority (6.3) holds on both test sets |
| **Trade-off** | "favours X" on at least one test set but non-inferiority fails; OR "favours X" on one test set and "favours Y" on the other |
| **No measurable difference** | "no measurable difference" on both test sets |
| **Inconclusive** | anything else (e.g. "unclear" on a test set with no significant result elsewhere) |

The rule is applied with X = A and with X = B; at most one arm can win (a win needs "favours X" and
no "favours Y").

## 7. Reading the results

| Outcome | Interpretation |
|---|---|
| dual wins C1 and C3 | Adversarial spectral supervision adds value beyond a plain spectral loss. |
| spectral_loss wins C2, and dual does not win C3 | Spectral supervision helps; the adversarial form is not needed. |
| spectral_loss wins C3 | A plain spectral loss beats the adversarial one. |
| dual wins C1 only (C2 and C3 not won) | The adversarial arm helps, but this cannot be separated from a plain spectral term. |
| neither spectral arm wins against the baseline | No measurable benefit. |

Any other combination is reported as observed, using the outcome labels of 6.4.

## 8. Secondary analyses (descriptive only, no tests, no Holm)

Per arm and test set: mean and std of LPIPS, PSNR-Y, SSIM-Y, RSE, RSE_HF, RSE_bias_HF and the Haar
high-frequency energy error; mean radial profiles; 2D spectra and crops for a few fixed images.
The external GAN-trained ESRGAN row (D8) is reported with the same protocol and marked as
externally trained; it is not part of any confirmatory test.

Note: the Haar HF energy error is not implemented yet; it must be implemented and tested (on DIV2K
val only) before the final evaluation. It is descriptive and does not affect any decision.

## 9. Caveats (state in the report)

- One run per arm: the CIs describe image-level uncertainty, not training-run variability.
- C1 cannot separate spectral content from simply adding adversarial weight (no control for that).
- The spectral_loss arm optimizes a log-spectrum distance close to RSE_HF, so RSE_HF may favour it by
  construction; read RSE_HF together with LPIPS, 2D spectra and crops.

## 10. Freezing checklist

- [x] Margins confirmed (kept).
- [x] Statistical methods approved.
- [x] Owner approves section 6 (decision rules, incl. "significantly opposite").
- [x] Relative percentage change defined (5.1).
- [ ] File copied to `docs/analysis_plan.md` with the status changed to FROZEN, and committed.
- [ ] Commit hash recorded in this file's successor and in `docs/deviations.md`.
- [ ] Only after that: any BSD100 / Urban100 evaluation.
