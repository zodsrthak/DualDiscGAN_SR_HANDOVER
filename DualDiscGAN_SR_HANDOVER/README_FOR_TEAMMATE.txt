=====================================================================
  README FOR TEAMMATE - the complete project explained
  Project: Dual-Discriminator GAN with FFT-Based Spectral Supervision
           for 4x Single-Image Super-Resolution (course project CSE63)
=====================================================================

Original sources inside the code folder (01_Project_Code/DualDiscGAN_SR):
  README.md                 technical summary of every phase
  docs/project_plan.md      the locked design (the "rule book")
  docs/synopsis_CSE63.pdf   the project synopsis
  docs/analysis_plan.md     how final results will be judged (FROZEN)
  docs/deviations.md        every decision / change, numbered D1-D22
  docs/phase5_run_protection.md  how Phase 5 protects training runs


---------------------------------------------------------------------
1. OBJECTIVE
---------------------------------------------------------------------

Question: Does adding an FFT-based discriminator (a network that judges
the frequency content of an image) to a normal GAN reduce errors in the
frequency domain of 4x super-resolved images? And is the "adversarial"
(learned discriminator) form better than a plain spectral loss?

Any answer is acceptable: improvement, trade-off, no benefit, or
inconclusive. Results must be reported exactly as measured. Never invent
or "improve" numbers.

Key words:
  LR image   = low-resolution input (small image)
  HR image   = high-resolution ground truth (the real big photo)
  SR image   = super-resolved output of our generator
  FFT        = Fast Fourier Transform. Turns an image into its
               frequencies. Low frequencies = smooth areas, high
               frequencies = fine detail, edges, texture.
  Checkpoint = a saved file with the network weights (and optimizer
               state) at some point of training.


---------------------------------------------------------------------
2. DATA
---------------------------------------------------------------------

  DIV2K train (800 images)   -> training
  DIV2K validation (100)     -> monitoring and choosing settings
  BSD100, Urban100 (100 each)-> FINAL TEST ONLY. Never used for tuning,
                                choosing checkpoints or any decision.

Training uses matching crops: 32x32 LR and 128x128 HR, with random
flips/rotations applied identically to both. The random choices depend
only on (seed, sample number), so every arm sees exactly the same data
in the same order, even after a crash and resume.


---------------------------------------------------------------------
3. THE NETWORKS
---------------------------------------------------------------------

GENERATOR G (models.py, "RRDBNet", the ESRGAN-style network)
  - 23 "RRDB" blocks (residual-in-residual dense blocks), 64 channels,
    no batch normalisation, ~16.7 million parameters.
  - Two x2 upsampling steps -> 4x total.
  - Starts from fixed pretrained weights RRDB_PSNR_x4.pth (trained by the
    ESRGAN authors for pixel accuracy only, NOT a GAN). Every arm starts
    from exactly this file (SHA-256 f372b59f...).

SPATIAL DISCRIMINATOR D_s (models.py, "PatchGAN")
  - Looks at the RGB image (128x128 crop) and gives a real/fake score
    for each small patch (8x8 grid of scores).
  - Used in ALL three arms.

SPECTRAL DISCRIMINATOR D_f (models.py) - used ONLY in the "dual" arm
  - First converts the image to a "spectral map" (losses.spectral_map):
    grey-level (Y) image -> window -> FFT -> magnitude -> log ->
    normalised with fixed numbers (mu, sigma in configs/spectral_stats.json).
  - Then a small CNN gives one real/fake score per image.
  - The FFT always runs in 32-bit float (for numerical safety).

SPECTRAL LOSS L_spec - used ONLY in the "spectral_loss" arm
  - Same spectral map, but simply the average absolute difference between
    the spectral maps of SR and HR. No learning, no discriminator.


---------------------------------------------------------------------
4. THE LOSS (what the generator tries to minimise)
---------------------------------------------------------------------

  L_G = 0.01 * L1 (pixel difference)
      + 1.0  * VGG perceptual loss (VGG-19 conv5_4 features)
      + lambda_s * adversarial loss from D_s         (lambda_s = 0.005, fixed)
      + lambda_f * adversarial loss from D_f         (dual arm only)
      + lambda_fft * L_spec                          (spectral_loss arm only)

  Discriminators use the "hinge" GAN loss.

  lambda_f   : PENDING - will be chosen by the pilot from {0.002, 0.005, 0.02}
  lambda_fft : PENDING - will be chosen by the pilot from {0.01, 0.1, 1.0}
  (configs/default.yaml shows 0.005 and 0.1 only as placeholders.
   They are NOT the selected values.)


---------------------------------------------------------------------
5. OVERALL WORKFLOW
---------------------------------------------------------------------

  Phase 1  Data setup                        DONE
  Phase 2  Generator + starting weights      DONE
  Phase 3  Discriminators, losses, GPU check DONE
  Phase 4  Evaluation tools, analysis plan   DONE
  Phase 5  Pilot (small experiment to choose settings)
             - protection/selection code     IN PROGRESS (not committed)
             - smoke test on GPU             NOT RUN
             - pilot training                NOT RUN
  Phase 6+ Main training (Stage 1 + three Stage 2 arms)   NOT STARTED
           Final evaluation on BSD100/Urban100            NOT STARTED
           Statistics + report                            NOT STARTED

Training happens in two stages (details: 05_Training_Guide/HOW_TRAINING_WORKS.txt):
  Stage 1: generator + D_s only, starting from the pretrained weights.
           One shared result ("snapshot").
  Stage 2: three arms (baseline, spectral_loss, dual), all continuing from
           the SAME Stage-1 snapshot, with the same data and schedule.
  The FINAL checkpoint of each arm is evaluated (no picking the "best").

Final judgement (docs/analysis_plan.md, frozen):
  Primary endpoint RSE_HF on BSD100 and Urban100.
  Comparisons: C1 dual vs baseline, C2 spectral_loss vs baseline,
  C3 dual vs spectral_loss. Paired bootstrap + Wilcoxon tests with Holm
  correction. LPIPS/PSNR/SSIM must not get noticeably worse.


---------------------------------------------------------------------
6. VERIFIED NUMBERS SO FAR (starting model only, NOT GAN results)
---------------------------------------------------------------------

DIV2K validation, 100 images (from README.md / results/phase2):
  Method                PSNR-Y   SSIM-Y   LPIPS    RSE_HF
  Bicubic               28.104   0.7744   0.4098   6.229
  Starting RRDB (RGB)   30.925   0.8486   0.2531   1.902

T4 GPU validation (Colab, 2026-12-03): 19/19 checks PASS.
  Full training step speed at microbatch 16: baseline 2.36, spectral_loss
  2.41, dual 2.26 iterations/second; peak memory about 2.8 GB.
  (04_Results/Test_Reports/gpu_validation_t4/)


---------------------------------------------------------------------
7. TWO GIT BRANCHES - which one is current?
---------------------------------------------------------------------

  phase5-rebuild  <- CURRENT work. The code folder is on this branch,
                     plus uncommitted changes (Stage 4 + Stage 5 work).
  main            <- older. Its last commit 588e9b7 contains a FIRST
                     Phase 5 attempt that was replaced by the rebuild.
                     Kept only as history. Do not merge it.
