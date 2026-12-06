#!/usr/bin/env bash
# Phase 2 audit on all 100 DIV2K val images (CPU or GPU; inference only, no training, no test sets).
# Safe to re-run after an interruption: every step resumes and skips finished images.
set -euo pipefail
cd "$(dirname "$0")/.."
O=results/phase2/audit
INIT=pretrained/init/RRDB_PSNR_x4.pth
python evaluate.py --method bicubic --dataset div2k_valid --save-images --out $O/bicubic --resume
python evaluate.py --method rrdb --ckpt $INIT --input-order RGB --dataset div2k_valid --save-images --out $O/init_RGB --resume
python evaluate.py --method rrdb --ckpt $INIT --input-order BGR --dataset div2k_valid --out $O/init_BGR --resume
python scripts/compare_runs.py --a $O/init_RGB --b $O/init_BGR --label-a RGB --label-b BGR --out $O/compare_RGB_vs_BGR
python scripts/compare_runs.py --a $O/init_RGB --b $O/bicubic --label-a init --label-b bicubic --out $O/compare_init_vs_bicubic
python scripts/audit_init_full.py --resume
echo "PHASE 2 AUDIT RUNS COMPLETE"
