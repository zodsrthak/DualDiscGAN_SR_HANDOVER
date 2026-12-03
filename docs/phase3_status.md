# Phase 3 status: NOT COMPLETE (pending T4 GPU profiling)

Verified on 2026-12-03 on the CPU container (no GPU), at commit `3c0d5f7`.

## Done (CPU-verifiable)

| Item | Evidence |
|---|---|
| Phase 3 tests | **19/19 pass**: 16 fast + 3 slow (200 emulated-fp16 steps per arm) |
| spectral_map as specified | fp32 FFT with autocast disabled; eps inside the sqrt; one shared function |
| Spectral stats computed and saved | `configs/spectral_stats.json`, tracked in git; content hash verified on load |
| Spectral stats reproducible | recomputed from scratch: mu, sigma, crop-list hash and content hash all identical |
| Spectral stats sane | finite; normalised mean 0 and std 1; HF across-crop std >= 0.31 (pixel), >= 0.48 (bin) |
| D_s, D_f, all losses | implemented; covered by the tests |
| Three arms (audit of a real train.py run, full-size G, Stage 1 -> Stage 2) | see below |
| Kill + `--resume` | bit-identical to an uninterrupted run (CPU) |

Arm audit (Stage 2, 4 iterations each from the SAME Stage-1 snapshot `85a51126…`; spectral ramp shortened to 2 iterations for the test; LR milestones at 50% / 75%):

| Arm | D_f built | spectral stats loaded | G loss terms | D losses | spectral weight per iter | LR factor per iter | global data iters |
|---|---|---|---|---|---|---|---|
| baseline | no | no | l1, vgg, adv_s | d_s | 0, 0, 0, 0 | 1, 1, .5, .25 | 3-6 |
| spectral_loss | no | yes | l1, vgg, adv_s, spec | d_s | 0, .05, .1, .1 | 1, 1, .5, .25 | 3-6 |
| dual | yes | yes | l1, vgg, adv_s, adv_f | d_s, d_f | 0, .0025, .005, .005 | 1, 1, .5, .25 | 3-6 |

## Pending: requires a T4 (Phase 3 stays open until these are done)

1. `scripts/profile_step.py`: full-step speed and peak VRAM per arm for microbatch 16/8/4/2, then
   choose `data.microbatch` (plan Phase 3 step 6).
2. `scripts/gpu_check.py --microbatch <chosen>`: on real CUDA fp16, check that the FFT stays fp32
   under autocast, that gradients flow through D_f and L_spec, and run 200 fp16 steps per arm at
   full size. The CPU tests only emulate fp16.
3. `scripts/profile_generator.py`: peak VRAM of G alone at the training crop (left open from
   Phase 2, step 6).
4. Set `data.microbatch` in `configs/default.yaml` from the T4 result, log it in
   `docs/deviations.md`, and commit.

## How the pending items are run (automated)

One Colab notebook runs items 1-3 plus the Phase 2 VRAM profile end to end and writes a
PASS / FAIL / NOT RUN report:

```bash
python scripts/build_colab_bundle.py
```

This writes `dist/DualDiscGAN_SR_code.zip` (git archive of HEAD, commit id in the zip comment) and
`dist/DualDiscGAN_SR_gpu_validation.ipynb` (source: `notebooks/gpu_validation_colab.py`, with the
expected commit embedded). Upload the ZIP to `MyDrive/DualDiscGAN_SR/`, open the notebook in Colab,
select a T4 GPU and choose Run all. Results go to `MyDrive/DualDiscGAN_SR/gpu_validation/<UTC time>/`.
Item 4 is done here after the report comes back; Phase 3 is marked complete only if every check is
PASS.
