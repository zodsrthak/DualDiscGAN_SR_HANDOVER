# Phase 5: run protection (checkpoint, resume and completed-run integrity)

Status: Phase 5 rebuild, Stage 2 and its follow-up (owner-approved). Code: `pilot/identity.py`,
`pilot/records.py`, `train.py`. Tests: `tests/test_p5_resume.py` (CPU only, synthetic data).

## 1. Run identity (stored in every checkpoint and in final.pt)

Content SHA-256 hashes, never names, sizes or dates:

| Component | Contents | Compared on resume |
|---|---|---|
| `run` | stage, arm, iterations, number of training images, validation on/off | yes |
| `config_sha256` | the full parsed config without paths and loader worker count | yes |
| `preprocessing_sha256` | scale, seed, `data` section | yes |
| `model` | architecture settings; init checkpoint file (Stage 1); spectral-statistics file; VGG-19 weights; AlexNet and LPIPS weights (if validation is on) | yes |
| `data` | every training HR/LR image, every npy cache file, every validation HR/LR image (each also checked against `data/manifest.csv`), the manifest rows | yes |
| `code` | every repository source file in `train.py`'s import graph (section 2) | yes |
| `software` | Python, PyTorch, torchvision, NumPy, Pillow, LPIPS, OpenCV versions; CUDA and cuDNN versions PyTorch was built with | yes |
| `snapshot_sha256` | the Stage-1 snapshot file (Stage 2) | yes |
| `report` | device and GPU model | **no** (recorded for reporting only; not part of `identity_sha256`) |

A resume with any compared difference is refused and lists the differing paths. A resume on a
different GPU model is allowed (the new model is recorded in the resumed checkpoint's `report`).

## 2. Code identity: dependency-graph audit

`pilot.identity.code_files()` follows every `import` statement (module level and inside functions,
including parent packages) from `train.py` through the repository. At this commit the graph is
17 files, all hashed, none excluded:

`data.py, evaluate.py, losses.py, metrics.py, models.py, pilot/__init__.py, pilot/identity.py,
pilot/records.py, train.py, trainer.py, utils/__init__.py, utils/checkpoint.py, utils/color.py,
utils/imresize.py, utils/runinfo.py, utils/runrecord.py, utils/seed.py`

- `utils/imresize.py` (bicubic upscaler; not used by training validation) and `utils/runinfo.py`
  (config parsing, run records) are included as requested. `utils/runrecord.py` and
  `pilot/records.py` are bookkeeping only; they are included anyway, because the graph is hashed
  as a whole (a bookkeeping edit during a run therefore also blocks a resume, deliberately).
- `tests/test_p5_resume.py::test_code_identity_is_the_complete_import_graph` pins this list; a new
  import changes the graph and fails that test, so the audit is repeated whenever the graph changes.

Deliberately NOT in the code identity (outside the import graph):

| File(s) | Reason |
|---|---|
| `tests/`, `notebooks/`, `scripts/` | never executed by a training run |
| `pilot/config.py` | validates a config before a run (Stage 1); the config values it checks are hashed in `config_sha256` |
| `configs/*.yaml` | the parsed config is hashed, not the file text (a comment-only edit does not block a resume) |
| `scripts/stage_data.sh` | produces the data; the data files themselves are hashed |
| third-party packages | covered by the `software` versions, not by file hashes |

## 3. Completed-run records (outside the run folder)

When a run finishes, `train.py` writes `final.pt`, then a record
`<records-dir>/<run-id>.json` (default `results/phase5/run_records/`, `--records-dir`, `--run-id`
= run-folder name by default), then `final.json`. The record holds run ID, run folder, stage, arm,
iterations, status `complete`, final.pt SHA-256, run-identity SHA-256, git commit, whether tracked
files were modified, and the completion time.

- The records folder may not be inside the run folder, nor the run folder inside it.
- A record is created with an exclusive create; an existing record is never overwritten. A
  different record for the same run ID is refused (and `final.json` is then not written); a fresh
  run whose run ID already has a record is refused before it starts.
- If the process dies after the record but before `final.json`, `--resume` keeps the recorded
  `final.pt` only if its hash matches the record and every value in it equals the resumed state.
- If it dies while the record is being created, there is either no record (the record is linked
  into place only once fully written; `--resume` then finishes the run and writes it) or the
  complete record; a stray `<run-id>.json.<pid>.tmp` from a killed process is ignored.
- An unreadable record (damaged or hand-edited) is refused with a clear message and never treated
  as missing, so it can never be replaced.
- Resuming a finished run changes nothing and requires: final.pt hash = final.json = record;
  the identity stored in final.pt hashes to the record's identity hash; the stored identity equals
  the identity of the current inputs (section 1).

**Limits.** This detects accidental damage, partial writes and edits to a run folder alone.
Someone able to edit both the run folder and the record can make them agree again. Once the record
is committed to git, such a later edit is visible in the history (`git log -p` on the record), but it
is not prevented: anyone able to rewrite the git history (and any remote copy) can remove that trace
too. The record shows which bytes were verified at completion; how they were produced is covered by
the run identity, the logs and the code at the recorded commit.

Note: `final.pt` files of an uninterrupted and of a resumed run hold identical values but not
identical bytes (pickle shares repeated strings such as the optimizers' `'lr'` keys only within
one save; a state loaded from a checkpoint is serialised without that sharing). Resume
equivalence is therefore tested on values (`train.same_values`), and integrity on the bytes of the
one recorded file.

## 4. Resume equivalence (tests)

`test_interrupted_and_resumed_run_equals_uninterrupted_run`, for Stage 1 baseline and Stage 2
baseline / spectral_loss / dual: 4 iterations straight vs. killed inside iteration 3 and resumed from
the iteration-2 checkpoint after scrambling the global torch / NumPy / Python RNGs; CPU fp16 autocast
on (GradScalers enabled), 2 loader workers, real validation at iterations 2 and 4, Stage 2 crossing an
LR milestone right after the resume point. Compared: complete trainer state (G, D_s, D_f, all
optimizer states and learning rates, all GradScaler states), the exact input-batch bytes and
learning rates of every step, the training log except `it_per_s` (wall-clock speed), and the
validation log. Learning rates and data order need no saved state: the LR is computed from the
iteration (`Trainer.set_lr`) and every sample is a function of (seed, sample index).
GradScaler behaviour on a GPU (fp16 overflow / scale back-off) is not exercised on CPU.

## 5. Cost of the identity calculation (benchmark)

Raw results and provenance: `results/phase5/stage2_identity_benchmark/` (see its `README.md`).
Script: `scripts/benchmark_identity.py`. Inputs: DIV2K train 0001-0200 (925.9 MB PNG + 1775.1 MB npy
cache), DIV2K valid 0801-0900 (481.0 MB), init + statistics 66.9 MB, VGG-19 + AlexNet 819.1 MB.
No BSD100 / Urban100 file was opened (audit hook: `test_set_paths_opened: []` in every result).

**Measured in the development container** (4 vCPU Intel Xeon @ 2.10 GHz, 16.5 GB RAM, ext4 on
virtual disk `/dev/vda`, CPU only). Two code versions were measured; they are kept apart:

| Code measured | Condition | Data component | Model component | Whole process |
|---|---|---|---|---|
| **A: commit 2cc1877, clean tree** (Stage 2) | first touch of the files in that session | 128.52 s | 3.52 s | 206.4 s |
| A | after a guest page-cache drop (host cache probably warm) | 5.87 s | 2.64 s | 13.76 s |
| A | warm | 2.95 s | 2.15 s | 9.94 s |
| **B: uncommitted follow-up working tree on top of 2cc1877** (code identity `79292ed59e19...`) | after a guest page-cache drop | 4.93 s | 2.59 s | 13.56 s |
| B | warm, Stage 1 | 3.71 s | 2.11 s | 10.61 s |
| B | warm, Stage 2 | 2.98 s | 2.06 s | 9.58 s |

B was measured before the follow-up commit existed, so its JSON files show `git_commit` 2cc1877 with
`git_tracked_files_modified: true`; the `code_identity_sha256` stored in them identifies the code
and equals the code identity of the follow-up commit (checked after committing; see the README).
A true cold read was only observed once (row 1, code A); it is not reproducible on demand here.
Stored identity: about 85 KB of JSON per checkpoint.

**Colab: not measured.** Estimate only, from the input volume (about 4.1 GB read per start) and
the in-memory SHA-256 throughput measured here (about 1.3 GB/s): with the data on the Colab VM's
local disk (rebuild Stage 8), expect seconds to tens of seconds per start, and up to a few minutes on
the first read after staging; reading the data from a Google Drive mount would be substantially
slower. To be replaced by a measurement in the approved GPU smoke test.
