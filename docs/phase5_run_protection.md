# Phase 5: run protection (checkpoint, resume and completed-run integrity)

Status: Phase 5 rebuild, Stage 2 and its follow-up, Stage 3 (snapshot) and its follow-up
(restricted loading, mid-run data checks; owner-approved), pinned pretrained weights, Stage 4
(pilot / smoke settings enforced by `train.py`, section 8; cache content check). Code:
`pilot/config.py`, `pilot/identity.py`, `pilot/records.py`, `pilot/snapshot.py`, `train.py`,
`utils/checkpoint.py`, `utils/pretrained.py`, `evaluate.py`, `losses.py`, `metrics.py`,
`scripts/protect_data.py`. Tests: `tests/test_p5_resume.py`, `tests/test_p5_snapshot.py`,
`tests/test_p5_hardening.py`, `tests/test_p5_pretrained.py`, `tests/test_p5_enforcement.py`
(CPU only, synthetic data, no network).

## 1. Run identity (stored in every checkpoint and in final.pt)

Content SHA-256 hashes, never names, sizes or dates:

| Component | Contents | Compared on resume |
|---|---|---|
| `run` | mode (smoke / pilot / test), stage, arm, recovery rerun or not, iterations, number of training images, validation on/off (identity version 3) | yes |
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
including parent packages) from `train.py` through the repository. The graph is 20 files (17 at the Stage 2 follow-up; Stage 3
added `pilot/snapshot.py`, the pinned-weights change `utils/pretrained.py`, Stage 4 `pilot/config.py`),
all hashed, none excluded:

`data.py, evaluate.py, losses.py, metrics.py, models.py, pilot/__init__.py, pilot/config.py, pilot/identity.py,
pilot/records.py, pilot/snapshot.py, train.py, trainer.py, utils/__init__.py, utils/checkpoint.py,
utils/color.py, utils/imresize.py, utils/pretrained.py, utils/runinfo.py, utils/runrecord.py,
utils/seed.py`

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

## 4. Stage-1 snapshot (Stage 3; `pilot/snapshot.py`)

Every Stage-2 run (fresh start and every resume) uses the Stage-1 snapshot only after
`load_verified_snapshot()` accepts it. The file is read once; hashing, all checks and the state that
is loaded come from the same bytes. A fresh Stage 2 checks before creating its run folder.

The check has two phases. Phase 1 uses only the raw bytes, `final.json` and the completed-run record;
nothing is unpickled. Only bytes whose hash matches both `final.json` and the record reach phase 2,
which loads them with `torch.load(weights_only=True)` (plain tensors and containers; a pickled object
that would run code is refused). All value comparisons are type-strict (`True`, `1` and `1.0` are
different values).

| Check | Rejected when |
|---|---|
| completion | not `<run>/final.pt` (e.g. an `iter_*.pt`), or `final.pt` / `final.json` missing (interrupted run, or died before `final.json`) |
| integrity | SHA-256 of the bytes differs from `final.json`, the completed-run record, or the hash in the Stage-2 run identity (file changed during the check); file cannot be loaded |
| record | no completed-run record for the Stage-1 run ID, or its run ID / stage / arm / iterations / status / final.pt hash / identity hash differ |
| provenance | the record's run folder (absolute path, symlinks resolved) is not the folder the snapshot is read from: a copied or moved Stage-1 run is refused, even with identical bytes; restore it to the recorded folder. Stage 2 records the resolved folder (`stage1_run_dir`) |
| identity | identity stored in the snapshot does not hash to the value in `final.json` and the record; config in the trainer state does not match the stored config hash; Stage 1 did not start from the pinned init checkpoint |
| iterations | checkpoint, stored identity, `final.json` or record do not all say Stage 1, baseline, offset 0 and exactly `--stage1-iters` (default `train.stage1_iters`) iterations |
| content | trainer state is not a Stage-1 state (G, D_s, their optimizers and scalers; no D_f) |
| compatibility | Stage-2 config differs from the Stage-1 config other than `loss.lambda_f`, `loss.lambda_fft`, `optim.lr_df`; Stage-2 identity differs from the Stage-1 identity other than run stage / arm / iterations, config hash, init and snapshot hash (i.e. data, cache, manifest, validation set, architecture, weights, statistics, code and software must be the same; the GPU model may differ) |

All problems are reported together; the snapshot, its run folder and the records are never changed.
Creation: `final.pt` (of every run) is read back after writing and must load, with the same
restricted loader (`weights_only=True`), to exactly the saved values before its completed-run record
and `final.json` are written. Order: `final.pt` -> read-back -> record -> `final.json`; a crash at any
point leaves at least `final.json` missing, which the completion check refuses.

**Limits.** Which `lambda_f` / `lambda_fft` / `lr_df` values a Stage-2 run may use is checked by
`pilot/config.py` (to be wired into the training entry point in a later rebuild stage), not here.

## 5. Restricted loading and mid-run data checks (Stage 3 follow-up)

**Restricted loading.** Every checkpoint load uses `torch.load(weights_only=True)`: only tensors and
plain containers / values are unpickled, so a checkpoint can never run code when it is loaded.

| Load | Where |
|---|---|
| `--resume` checkpoints, data-check checkpoints, keep-final check | `utils/checkpoint.load_checkpoint` (raises `CheckpointLoadError`; `train.py` turns it into a refusal) |
| finished-run check | same, and `final.pt` is only loaded once its hash matches `final.json` AND the record |
| evaluation (`evaluate.Upscaler`) | `utils/checkpoint.load_checkpoint` |
| Stage-1 snapshot, `final.pt` read-back | `pilot/snapshot.py`, `train.verify_written` (section 4) |
| init checkpoint | `models.load_verified_init`: the file is read once; those bytes must hash to the init hash in the run identity (= the pinned `generator.init_sha256`) before they are deserialised, and exactly those bytes are loaded, so a file replaced after the identity was computed cannot reach the model (the run stops) |
| VGG-19, LPIPS AlexNet backbone, LPIPS linear weights | `utils/pretrained.py` (below) |

Tests use a checkpoint whose unpickling would create a marker file (shown to work with an
unrestricted load) in each path; the marker is never created.

**Pinned pretrained weights (`utils/pretrained.py`).** torchvision and lpips would load these with
`torch.hub.load_state_dict_from_url` (default `weights_only=False`); they are now loaded by
`utils/pretrained.py` instead, without changing any installed package:

| File | Used by | SHA-256 (size) |
|---|---|---|
| `vgg19-dcbb9e9d.pth` (torch hub cache, `download.pytorch.org/models/`) | `losses.VGGLoss` | `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44` (574,673,361) |
| `alexnet-owt-7be5be79.pth` (same) | `metrics.LPIPSMetric` backbone | `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02` (244,408,911) |
| `lpips/weights/v0.1/alex.pth` (lpips 0.1.4 package) | `metrics.LPIPSMetric` linear layers | `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0` (6,009) |

Each file is read once; those bytes must match the pinned SHA-256 and size before anything is
deserialised, then `torch.load(weights_only=True)`; there is no unrestricted fallback. Every key,
shape and dtype is checked explicitly against the expected layout (the torchvision VGG-19 model, a
fixed AlexNet layout, the lpips slices, the five LPIPS linear layers) before values are copied; another
lpips version is refused. A missing hub file is downloaded to a temporary file, verified, and only
then moved into the cache; a wrong or failed download leaves nothing. A cached file with the wrong
hash is refused and left as it is. The models are built with the same constructors as torchvision /
lpips use: parameters, outputs, LPIPS values and the global RNG state afterwards are bit-identical to
the previous loading (tests), and peak CPU memory is unchanged for VGG-19 (+13 MB for LPIPS).

**Provenance of the pinned hashes** (checked 2026-12-05 / 2026-12-06):

| File | Official source | Package / version | Full SHA-256 | How the digest was established | Remaining trust limitation |
|---|---|---|---|---|---|
| `vgg19-dcbb9e9d.pth` | `https://download.pytorch.org/models/vgg19-dcbb9e9d.pth` (torchvision `VGG19_Weights.IMAGENET1K_V1`) | torchvision 0.21.0 (weights URL as listed by that version) | `dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44` | **Calculated** from a fresh download from the official URL (identical to the cached file). No full checksum is published; torchvision publishes only the 8-hex prefix `dcbb9e9d` in the file name, which matches | The full digest rests on download.pytorch.org at the time of download (and the TLS connection to it); the published prefix covers only 32 bits |
| `alexnet-owt-7be5be79.pth` | `https://download.pytorch.org/models/alexnet-owt-7be5be79.pth` (torchvision `AlexNet_Weights.IMAGENET1K_V1`, LPIPS backbone) | torchvision 0.21.0; used by lpips 0.1.4 | `7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02` | **Calculated** from a fresh download from the official URL (identical to the cached file); only the 8-hex prefix `7be5be79` is published, which matches | as for VGG-19 |
| `lpips/weights/v0.1/alex.pth` | wheel `lpips-0.1.4-py3-none-any.whl` on PyPI (`files.pythonhosted.org`, uploaded 2021-08-25) | lpips 0.1.4 | `df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0` | **Verified against published checksums:** the wheel's SHA-256 published by PyPI (`fd537af5828b69d2e6ffc0a397bd506dbc28ca183543617690844c08e102ec5e`) matches a fresh download; the wheel's `RECORD` lists this file with exactly this digest (base64 `33MoXjWy...`), as does the installed package's `RECORD` | Rests on PyPI's published digest and the package author's upload; the weights themselves are as published by the LPIPS authors |

**Mid-run data checks.** The data component of the run identity (every training / validation image,
the npy cache, the manifest rows) is hashed again:

1. before every checkpoint is written,
2. after every validation, before its result is logged,
3. before `final.pt` and its completed-run record are written.

Any difference stops the run (`InputsChangedError`): that checkpoint, validation entry or
`final.pt` / record / `final.json` is not written; earlier checkpoints are kept. `--resume` then
refuses until the original data are restored (start-of-run identity check), and continues normally
once they are. Measured cost of one check: about 3-4 s warm for the 200-image pilot inputs (section 7,
data component).

**Read-only data.** Once a run has hashed its inputs, `train.py` removes the write permission of
every file in its data component (training and validation images, npy cache files,
`manifest.csv`). `scripts/protect_data.py` does the same for all staged DIV2K files and the
manifest (called at the end of `scripts/stage_data.sh`, undone at its start; `benchmark/` is never
touched). Tests attempt real writes as an unprivileged owner of each file (and check that the same
attempt succeeds on a writable control file); the writes are refused. This only stops ordinary
processes: a root process (as in this container and on Colab) can still write. Detection is the
actual control.

**Test isolation.** `tests/conftest.py` points the default completed-run records folder at a pytest
temporary folder for every test (with its own MonkeyPatch, so a test's `monkeypatch.undo()` cannot
remove it) and fails any test that changes `results/phase5/run_records/` in the repository.

**Limits.** A change made and undone between two checks is not detected (a test documents this), so
a batch drawn in between may have used changed data. Files read only at start-up (init checkpoint,
spectral statistics, VGG / LPIPS weights, code) are not re-hashed during the run; they are held in
memory and not read again.

## 6. Resume equivalence (tests)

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

## 7. Cost of the identity calculation (benchmark)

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

## 8. Approved pilot / smoke settings enforced by the entry point (Stage 4)

Every training run names its mode (`--mode smoke` or `--mode pilot`; the command line offers no
other). Before anything is created (no run folder, npy cache file, read-only change, checkpoint,
model, optimizer or record), `train.check_run_request` checks the whole request with
`pilot.config.validate_run_request` and lists every problem at once:

| Checked | Pilot | Smoke |
|---|---|---|
| stage / arm | Stage 1 = baseline; Stage 2 = baseline, dual or spectral_loss | Stage 1 = baseline; Stage 2 = `pilot.smoke.arm` (dual) only |
| `--iters` | exactly `pilot.stage1_iters` / `pilot.stage2_iters` (2,000 / 4,000) | exactly `pilot.smoke.stage1_iters` / `stage2_iters` (10 / 10) |
| `--limit-images` | exactly `pilot.num_images` (200) | the same |
| `--stage1-iters` (Stage 2) | `pilot.stage1_iters` | `pilot.smoke.stage1_iters` |
| config keys | every key known (APPROVED or OTHER_KEYS); unknown or missing keys refused | the same |
| approved values | all unchanged (learning rates, lambda_s, ramp, LR schedule, validation, batch, seed, pilot section, ...) | the same, except `train.val_every` = 10, `ckpt_every` = 5, `log_every` = 5 (integers; `pilot.config.SMOKE_BOOKKEEPING`, the run list of the authorized M8 commit 588e9b7) and `train.val_limit` = 5 |
| main-run lengths (`train.stage1_iters`, `stage2_iters`, `fallback_l1_iters`) | unchanged repository values (not used by these runs) | the same |
| the arm's lambda | a grid value, or a widening value **authorized** by the selection procedure (P6) | grid values only |
| the other arm's lambda | a grid value (unused) | the same |
| `--recovery` (lr_df = 2.5e-5) | Stage-2 dual only, and only **authorized** by the selection procedure (P7) | never |
| records folder | not the official smoke folder | not the official pilot folder |
| operational keys (paths, loader workers) | type only | type only |

**Authorizations are fail-closed.** `validate_run_request` accepts a widening value only if the
caller passes it in `widening=` and a recovery rerun only with `recovery_authorized=True`. These
authorizations must come from the frozen selection procedure (P4-P7) applied to verified run
evidence; that procedure is not implemented on this branch yet, so `train.py` passes none: every
widening value and every recovery rerun is refused today (a test pins this).

**Smoke and pilot cannot be mixed.** The mode and the recovery flag are part of the run identity
(`run.mode`, `run.recovery`) and of the completed-run record (`mode` is a key field):
- `--resume` with another mode is refused (identity difference);
- a Stage-1 snapshot of another mode, or of a recovery run, is refused (`pilot/snapshot.py`: the
  record must name the same mode; `run.mode` is not among the identity parts that may differ);
- smoke records go to `results/phase5/smoke_run_records/`, pilot records to
  `results/phase5/run_records/`; a run may not write to the other mode's official folder or to any
  folder inside it;
- the Stage-2 snapshot check also requires the Stage-2 identity to name a valid mode.

**Test mode.** The test suite calls `train.train()` directly with tiny synthetic configs that are
not approved pilot configs; those calls use mode `test` (Python API only). A test run is never
validated against the approved settings, but it may not use either official records folder and its
identity says `test`, so it can never start, resume or stand in for a smoke or pilot run.
`tests/conftest.py` redirects both default records folders and asserts both repository folders are
unchanged after every test.

**Not a mode yet.** The main (final) training runs: their lengths and selected lambdas are not
fixed until the pilot is evaluated. `--data-check` (Phase 1 loader check; no model, no record) is
unchanged; it refuses `--mode` and `--recovery`, which are training options.

**npy cache content.** The training loop reads the npy cache, not the PNG files. After the run
identity has verified the PNG files against `data/manifest.csv`, and before anything is created
(run folder, read-only change, model, checkpoint), every cache file used by the run is compared with
the decoded image it must hold (`train.verify_cache`: dtype, shape and every value). A stale or
edited cache file stops the run (`CacheMismatchError`), whether the run is fresh or resumed; a
changed PNG is still reported by the manifest check first. A cache file that is not a readable plain
npy array (truncated, not an npy file, or a pickled object array, which is never loaded) is refused
the same way, before the loader opens it. Remedy: delete the listed cache files (they are rebuilt
from the verified PNGs).
