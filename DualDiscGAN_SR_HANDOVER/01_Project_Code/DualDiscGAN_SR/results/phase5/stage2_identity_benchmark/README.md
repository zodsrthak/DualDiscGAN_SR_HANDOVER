# Run-identity benchmark (Phase 5 rebuild, Stage 2)

All measurements: development container (4 vCPU Intel Xeon @ 2.10 GHz, 16.5 GB RAM, ext4 on
`/dev/vda`, CPU only, no GPU). Inputs: DIV2K train 0001-0200 (+ npy cache), DIV2K valid 0801-0900,
weights and code. No BSD100 / Urban100 file was opened. Nothing here was measured on Colab.

| File | Code measured | How it was produced |
|---|---|---|
| `earlier_2cc1877_measurements.json` | **commit 2cc1877, clean tree** | `earlier_2cc1877_bench_identity_script.py` (the exact scratch script used), run during the Stage 2 final verification; the script only printed, so the values were copied verbatim from its console output |
| `earlier_2cc1877_bench_identity_script.py` | - | the script above, unchanged |
| `after-guest-cache-drop_stage1.json`, `warm_stage1.json`, `warm_stage2.json` | **uncommitted follow-up working tree on top of 2cc1877** | `python scripts/benchmark_identity.py --stage N --label L --out results/phase5/stage2_identity_benchmark`; the files say `git_commit` 2cc1877 and `git_tracked_files_modified: true`; their `code_identity_sha256` (79292ed59e19...) identifies the code measured |

Earlier intermediate measurements of the follow-up (code identities `5b69b7688868...` and one before
it) measured code that was changed again before the commit; they are not kept here.

`scripts/benchmark_identity.py` only reads: it refuses to run if any npy cache file is missing (so
it never builds the cache), and it writes only its own result file to `--out`. Verified with an
audit of all filesystem-modifying calls and a before/after snapshot of the data, cache, manifest,
weights, `runs/`, `results/` and `configs/` (no change).
