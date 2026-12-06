

PROJECT

Dual-Domain GAN for 4x single-image super-resolution: 64x64 LR -> 256x256 SR.

Question: does adversarial spectral supervision (an FFT-based discriminator added to a spatial PatchGAN) reduce frequency-domain error, and does the adversarial form matter compared with a plain non-adversarial spectral loss? Primary metrics: LPIPS and RSE_HF.

Any outcome is valid (improved / trade-off / no benefit / inconclusive). Never invent results, checkpoint sources, hashes, metrics or citations. Never claim improvement before evaluation.



OPERATING RULES

- One T4-class GPU (16 GB). Sessions may disconnect: save checkpoints atomically every 1,000 iterations and support --resume. Stage datasets on LOCAL disk; use mounted drives only for checkpoints and logs.

- Priorities: finish > fair comparison > reproducibility > simplicity. Few clear modules, one config file, pinned package versions, a docs/deviations.md log.

- The design below is LOCKED. Do not reopen it. If something is unspecified, choose the simplest sound option and log it. Ask only if a genuine technical blocker prevents progress.

- Profile real memory and speed; never assume batch 16 fits (use microbatches + accumulation).

- Record versions, commands, configs, seeds, checkpoint hashes and hardware.



DATA

- Train: DIV2K train (800). Validation and tuning: DIV2K val (100). Final test ONLY: BSD100, Urban100. Test sets are never used for tuning, checkpoint choice or training decisions.

- LR: the provided bicubic X4 LR for DIV2K. For BSD100/Urban100 use the standard benchmark bicubic X4 LR if available, otherwise one fixed MATLAB-style bicubic (antialiasing on) for all of them; document the library and version. If H or W is not divisible by 4, crop HR bottom/right first.

- Training crops: HR 128x128 / LR 32x32, aligned (HR origin = 4 x LR origin); random flips and 90-degree rotations applied identically to both. Each sample's randomness comes from (seed, sample index), so the data order is identical in every arm and after a resume. Effective batch 16.



IMAGE CONVENTIONS

- float32 RGB in [0,1]; no generator output activation; clamp and round to uint8 only at evaluation.

- Adapters: to_vgg (ImageNet mean/std); to_lpips ([0,1] -> [-1,1]); rgb_to_y_studio (BT.601 studio range, for PSNR/SSIM); rgb_to_y_full (0.299R + 0.587G + 0.114B, for FFT, RSE and the spectral loss).

- Evaluation: clamp, round to uint8, then metrics. PSNR/SSIM on studio Y with a 4-px border shave; LPIPS (AlexNet) on RGB; RSE on full-range Y. All reported numbers use fp32 inference.



GENERATOR

- RRDBNet: nb=23, nf=64, gc=32, residual scaling 0.2, no batch norm, LeakyReLU(0.2), two x2 steps of nearest-neighbour interpolation + conv.

- Init: a reconstruction-only (PSNR) RRDB x4 checkpoint whose architecture, input range, channel order and source are verified (test RGB vs BGR input on DIV2K val; keep the better). Record what data it was trained on (public ones reportedly use DIV2K + Flickr2K + OST; verify) and say what is unknown. Never initialize from a GAN-trained ESRGAN.

- Fallback after 2 working days without a verifiable checkpoint: train the same network with L1 on DIV2K train (30k iterations, extend if time allows). Log it as a deviation.

- Every arm starts from the same frozen checkpoint.



DISCRIMINATORS AND SPECTRAL MAP

- Spatial D_s: RGB PatchGAN on 128x128 crops: 4x4 stride-2 convs 3->64->128->256->512, then a 3x3 stride-1 patch-logit conv; spectral norm, LeakyReLU(0.2), no batch norm.

- ONE shared function spectral_map(rgb): rgb_to_y_full -> x255 -> symmetric 2D Hann window -> torch.fft.fft2 (full complex, norm='ortho', float32, autocast DISABLED) -> fftshift -> m = sqrt(re^2 + im^2 + 1e-12) -> s = log(1 + m) -> (s - mu) / max(sigma, 1e-6). mu and sigma are frozen global scalars computed once from 2,000 fixed-seed 128x128 HR TRAIN crops, saved with the seed and a hash. No per-image normalization. Real HR and generated SR always use the identical function.

- Spectral D_f: spectral_map -> 4-5 x [conv k3 stride 2, spectral norm, LeakyReLU 0.2] -> global average pool -> linear -> one logit per image. (The CNN may use autocast; the FFT never does.)



LOSSES

- Hinge GAN for both discriminators. D_s: mean(relu(1 - D_s(HR))) + mean(relu(1 + D_s(SR.detach()))), mean over batch and patches. D_f: same with the scalar logit, mean over batch. G adversarial: -mean(D(SR)) per active branch.

- Pixel L1 and VGG-19 conv5_4 (before ReLU) with an L1 feature distance.

- Spectral loss (non-adversarial arm): L_spec = mean |spectral_map(SR) - spectral_map(HR)| over batch and all frequency bins. Same transform and normalization as D_f; only the supervision differs (a fixed L1 distance instead of a learned discriminator). Focal frequency loss is a possible alternative but is NOT used here.

- L_G = 0.01\*L1 + 1.0\*L_VGG + lambda_s\*adv_s + [dual arm only] lambda_f\*adv_f + [spectral-loss arm only] lambda_fft\*L_spec. Fixed: lambda_s = 0.005. lambda_f and lambda_fft are tuned in the pilot. Each arm builds only its own terms; the baseline never instantiates D_f or computes L_spec. Log raw and weighted terms separately.



ARMS AND TRAINING

- Stage 1 (shared): G + D_s only, from the frozen init, about 30k iterations, constant LR. Save a snapshot (G, D_s, optimizers, scalers, config).

- Stage 2: three arms, all continued from the SAME snapshot for the same number of iterations T2 (at least 20k; set from the pilot), with the same data order and the same LR schedule (x0.5 at 50% and 75% of Stage 2 for every optimizer): baseline: G + D_s. spectral-loss: G + D_s + L_spec. dual: G + D_s + D_f. The spectral term (lambda_f or lambda_fft) ramps linearly from 0 to its target over the first 2k iterations in both spectral arms. D_f trains from Stage 2 iteration 0.

- Update order per iteration: (1) D phase: SR = G(LR) with no grad; one step for D_s (and D_f in the dual arm) using SR.detach(). (2) G phase: recompute SR with grad, freeze D parameters, compute L_G, scaler.unscale\_, clip grad norm to 10, one G step. Microbatches accumulate before each step.

- Adam (0.9, 0.999); lr G 1e-4, D_s 1e-4, D_f 5e-5; fp16 AMP with one GradScaler per optimizer; EMA off.

- Evaluate the FINAL checkpoint of each arm (no checkpoint cherry-picking). Validate on DIV2K val every 2,000 iterations for monitoring only.

- A second set of runs (new Stage 2 seed) is optional. Runs from one snapshot measure Stage 2 variability only, not end-to-end seed variability.



PILOT (about 200 DIV2K train images, 3-5k iterations, judged on DIV2K val)

- Measure iterations/s and peak VRAM for all three arms; set Stage 1 and T2 from the measured speed.

- Sweep lambda_f in {0.002, 0.005, 0.02} and lambda_fft in {0.01, 0.1, 1.0} (widen a grid if the best value sits at its edge). Both use the same rule: pick the value with the lowest val RSE_HF whose val LPIPS is within 0.005 of the pilot baseline; if none qualifies, take the lowest val LPIPS.

- If D_f collapses early (loss near 0, logits saturated, val RSE_HF or LPIPS worsening), lower lambda_f or the D_f learning rate and rerun. Freeze all settings before the final runs.



RSE (primary frequency metric)

- Input: uint8 -> rgb_to_y_full in [0,1], same 4-px shave for SR and HR. y_w = y \* outer(hann(H), hann(W)); P = |fft2(y_w)|^2 / sum(w^2) (default norm, float64).

- r = sqrt(fx^2 + fy^2) in cycles/pixel (fftfreq). 64 equal bins over (0, 0.5] (edges = linspace(0, 0.5, 65)); exclude DC and r > 0.5; ignore empty bins consistently.

- L(k) = ln(mean P in bin k + 1e-10). RSE = mean_k |L_SR(k) - L_HR(k)|. RSE_HF = same over bins 17-64 (Python 16:64; lower edge >= 0.125 cycles/pixel = the LR Nyquist). RSE_bias_HF = mean_k (L_SR - L_HR) over the same bins (>0 excess HF power, <0 reduced HF power).

- Per image first, then dataset mean and std. Raw (unnormalized) power. Limitation: radial averaging omits corner frequencies, so always inspect 2D spectra too.

- Caution: the spectral-loss arm optimizes a log-spectrum distance close to this metric, so RSE_HF may favour it by construction. Read RSE_HF together with LPIPS, the Haar diagnostic, 2D spectra and crops.



EXTERNAL BASELINE

- Required evaluation row: pretrained GAN-trained ESRGAN x4, inference only, same protocol. Mark it as externally trained (possibly different data and degradation). If unobtainable, document that.



5. ANALYSIS PLAN (write in Phase 4, freeze before any test-set evaluation)

docs/analysis_plan.md: commit it BEFORE any BSD100/Urban100 evaluation and record the commit hash.

ARMS: baseline (G + D_s), spectral-loss (G + D_s + L_spec), dual (G + D_s + D_f). Final checkpoint of each.

PRIMARY ENDPOINT: RSE_HF (lower is better) on BSD100 and Urban100.

PRIMARY COMPARISONS (per dataset, so 6 tests):

- C1 dual vs baseline: does adversarial spectral supervision help?

- C2 spectral-loss vs baseline: does any spectral term help?

- C3 dual vs spectral-loss: does the adversarial form matter?

Unit: per-image paired difference of RSE_HF. Inference: paired bootstrap 95% CI (10,000 image resamples, fixed seed) AND paired Wilcoxon signed-rank test, Holm-corrected across the 6 tests. Report mean and median difference and relative change.

NON-INFERIORITY (judgment calls; adjust BEFORE freezing): relative to the reference arm of each comparison, on each test set: LPIPS increase <= 0.005 (upper 95% CI bound), PSNR decrease <= 0.3 dB and SSIM decrease <= 0.01 (lower 95% CI bounds).

WIN RULE: an arm wins a comparison only if its RSE_HF is lower with Holm-adjusted p < 0.05 AND a CI excluding 0 on at least one test set, with no significantly opposite result on the other, AND the non-inferiority checks hold. Otherwise report a trade-off, no measurable difference, or inconclusive.

READING THE RESULTS:

- dual wins C1 and C3: adversarial spectral supervision adds value beyond a plain spectral loss.

- spectral-loss wins C2 and dual does not win C3: spectral supervision helps; the adversarial form is not needed.

- spectral-loss wins C3: a plain spectral loss beats the adversarial one.

- dual wins C1 only (C2 and C3 not won): the adversarial arm helps, but it cannot be separated from a plain spectral term; report it as such.

- neither spectral arm wins against the baseline: no measurable benefit.

CAVEATS (state in the report): one run per arm, so CIs describe image-level uncertainty, not training-run variability; C1 cannot separate spectral content from simply adding adversarial weight (no control for that); the spectral-loss arm may favour RSE_HF by construction.

SECONDARY (descriptive only): LPIPS, PSNR, SSIM, full RSE, RSE_bias_HF, Haar high-frequency energy error.



6. PHASE PROMPTS

Paste the Shared Context (Section 4) first, then the phase prompt. Phases 1 and 2 can run together, as can Phases 3 and 4.



PHASE 1: SETUP AND DATA (weeks 1-2)

1. Create the repo: configs/default.yaml (every hyperparameter), data.py, models.py, losses.py, metrics.py, train.py, evaluate.py, utils/{color,checkpoint,seed}.py, tests/, docs/deviations.md, requirements.txt (pinned versions), README.md.

2. Stage DIV2K (HR + provided bicubic X4 LR, train and val), BSD100 and Urban100 on local disk with scripts/stage_data.sh. Write a manifest (path, size, SHA-256).

3. Test-set LR: use the standard benchmark bicubic X4 LR if you have it; otherwise generate it with one fixed MATLAB-style bicubic (antialiasing on). Apply the mod-4 crop to HR first. Document the library and version.

4. Build the paired crop loader: a random LR 32x32 crop with the HR 128x128 crop at 4x the coordinates, flips and 90-degree rotations applied to both. Randomness for sample k comes from (seed, k), so the data order is the same in every run and after a resume.

5. utils/color.py: to_vgg, to_lpips, rgb_to_y_studio, rgb_to_y_full.

6. utils/checkpoint.py: atomic save (temp file, flush, rename) and --resume support.

7. Tests: LR/HR shapes (B,3,32,32) and (B,3,128,128); values in [0,1]; exact 4x crop alignment; the same seed gives the same batches; color endpoints (studio Y: white 235/255, black 16/255; full-range Y: white 1, black 0); killing a save mid-write leaves the previous checkpoint loadable.

8. Save an alignment image (upsampled LR beside the HR crop) and look at it.

CHECK: batches have the right shapes and ranges, and the data order is identical on every run.
