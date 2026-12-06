=====================================================================
  RESULTS - what is here
=====================================================================

IMPORTANT: These are results of COMPLETED CHECKS of tools and of the
STARTING model. There are NO GAN training results, NO pilot results and
NO test-set (BSD100/Urban100) results. The pilot and the main training
have NOT been run.

All files are exact copies of the committed files in the code folder's
results/ (plus two phase reports from docs/).

Completed_Experiments/
  phase2/  Starting weights (RRDB_PSNR_x4) and bicubic on the 100 DIV2K
           validation images:
             val_bicubic/, val_init/      summary.json + per-image CSV
             order_RGB/, order_BGR/       RGB vs BGR input-order test (RGB kept)
             audit/                       full Phase 2 completion audit
                                          (per-image results, comparisons,
                                          contact sheets, visual inspection)
             verify_init/                 alignment + colour check, crops.png
             visual_review/               labelled contact sheets
             profile_generator*.json      parameters, speed, GPU memory (T4)
             official_arch_compare.json   our RRDBNet vs official architecture
             provenance_evidence.md       where the weights came from
           Key numbers (DIV2K val, 100 images):
             Bicubic : PSNR-Y 28.104, SSIM-Y 0.7744, LPIPS 0.4098, RSE_HF 6.229
             Init    : PSNR-Y 30.925, SSIM-Y 0.8486, LPIPS 0.2531, RSE_HF 1.902
  phase3/  gpu_check.json, profile_step.json (T4 full-step speed and memory
           per arm), profile_step_cpu_smoke.json (CPU plumbing check)
  phase4/  metric_reference_check.json (our PSNR/SSIM vs BasicSR and
           scikit-image), haar_div2k_val/ and its rerun (Haar HF metric on
           DIV2K val)
  phase5/  stage2_identity_benchmark/ (how long computing the run
           fingerprint takes; not a training result)

Test_Reports/
  gpu_validation_t4/20261203T180453Z/  Colab Tesla T4 validation,
           2026-12-03: REPORT.md (19/19 PASS), status.json, JUnit XML, logs
  phase2_audit.md     Phase 2 completion audit report
  phase3_status.md    Phase 3 status report
  metric_reference_check.json   metric reference check (copy)
  HANDOVER_TEST_RUN.txt  CPU test suite run on this exact package during
                         the handover: 593 passed, 3 skipped (no data),
                         4 deselected (test-set tests), 0 failed
  handover_pytest_full_output.log  the raw pytest output of that run
