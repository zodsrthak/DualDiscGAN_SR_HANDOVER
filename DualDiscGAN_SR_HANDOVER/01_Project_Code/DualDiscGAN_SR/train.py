"""Training entry point.

Every training run names its mode, and its whole request is checked against the approved Phase 5
settings (pilot/config.validate_run_request) BEFORE anything is created: no run folder, cache file,
checkpoint, optimizer or record exists for a refused run.
Pilot Stage 1 (shared, G + D_s, constant LR, from the frozen init; 200 images, 2,000 iterations):
    python train.py --mode pilot --stage 1 --iters 2000 --limit-images 200 --run-dir runs/pilot/s1
Pilot Stage 2 (one arm, from the Stage-1 snapshot, LR x0.5 at 50% and 75%):
    python train.py --mode pilot --stage 2 --arm dual --iters 4000 --limit-images 200 --stage1-iters 2000 \
        --snapshot runs/pilot/s1/final.pt --run-dir runs/pilot/s2_dual_lf0.005 --set loss.lambda_f=0.005
Smoke (GPU dry run): --mode smoke with pilot.smoke.* (10 + 10 iterations, dual, 5 validation images).
Resume after a disconnect (same command plus --resume).
A widening lambda (P6) and a D_f-collapse recovery rerun (--recovery, P7) are refused until the pilot
selection procedure can authorize them; the main (final) runs are not a mode yet.
Data-pipeline check (Phase 1; no training, no record):
    python train.py --run-dir runs/datacheck --data-check 50 [--resume]

Run protection (Phase 5, D22; pilot/identity.py):
- Every checkpoint stores the full run identity: content SHA-256 of all training / validation images,
  npy cache files, manifest rows, init checkpoint, spectral statistics, VGG / LPIPS weights, the
  result-relevant config, every repository source file in train.py's import graph, the software
  versions (Python, PyTorch, torchvision, NumPy, Pillow, LPIPS, OpenCV, CUDA, cuDNN) and the Stage-1
  snapshot. --resume refuses ANY difference. The GPU model is recorded but never compared.
- Mode (smoke / pilot) and recovery are part of the run identity and of the record: a smoke Stage-1
  snapshot can never start a pilot Stage 2, and smoke records go to their own folder
  (results/phase5/smoke_run_records/), never to the pilot records.
- A fresh run refuses a --run-dir that holds any file, and a --run-id that already has a completed-run
  record; --resume without a checkpoint refuses too (an interrupted run is never overwritten).
- A finished run writes a completed-run record OUTSIDE the run folder (pilot/records.py; default
  results/phase5/run_records/<run-id>.json), never overwriting an existing one. Resuming a finished
  run changes nothing: it verifies final.pt against final.json and the record, and the stored run
  identity against the record and the current inputs. See pilot/records.py for the limits.
- A validation that was due at the resume checkpoint is always run again on the verified checkpoint
  weights: an entry written after the checkpoint is not covered by its log hash, so it is archived
  (side file, byte for byte) and never used as an official result.
- Evidence (Stage 5, pilot/evidence.py): every checkpoint stores the byte length and SHA-256 of both
  logs (fsynced first); --resume refuses logs whose checkpointed part changed and marks the run failed
  (failed.json; a failed run is never resumed: restart under a new run ID). Log lines written after
  the checkpoint (validations included) are moved to a side file, never deleted. Train-log entries hold n_iters and the exact
  P7 window sums. At the finish the evidence (log hashes, all validations, P7 measurements over the
  last window, λ, learning rates, config / identity / snapshot hashes) is stored in final.pt, final.json
  and the record. An unrecorded final.pt from an interrupted finish is set aside, never overwritten.
- Stage 2 only starts (or resumes) from a verified Stage-1 snapshot (pilot/snapshot.py): the
  final.pt of a finished Stage-1 run with its completed-run record, the expected number of Stage-1
  iterations (--stage1-iters, default train.stage1_iters) and a config / identity compatible with
  this Stage-2 run. The file is read once; the checks and the loaded state use the same bytes.
- final.pt is read back after writing and must load to exactly the saved values; the hash in the
  record and in final.json is the hash of those read-back bytes.
- Every checkpoint is loaded with torch.load(weights_only=True) (utils/checkpoint.load_checkpoint):
  a checkpoint can never run code when loaded. A finished run's final.pt is only loaded once its
  hash matches final.json and the record.
- The training and validation data (data component of the run identity) are hashed again before
  every checkpoint, after every validation (before its log entry) and before final.pt and its
  record are written; any change stops the run (InputsChangedError) without writing that state.
  A change that is made and undone between two checks is not detected. Once hashed, the run's data
  files (images, npy cache, manifest) are made read-only (no effect on a root process).

Data order: the loader index is the GLOBAL iteration (Stage-1 iterations + Stage-2 iteration), so
every arm sees exactly the same batches, and a resume continues the identical stream.
Outputs in --run-dir: config.yaml, run_info.jsonl, train_log.jsonl, val_log.jsonl,
checkpoints/iter_XXXXXXX.pt (atomic, every train.ckpt_every), final.pt + final.json (SHA-256).
"""
import argparse
import hashlib
import io
import json
import math
import os
import time

import numpy as np
import torch

from data import align_hr_to_lr, build_train_dataset, eval_dataset, make_train_loader, read_rgb
from pilot import evidence, records
from pilot.config import PilotConfigError, validate_run_request
from pilot.identity import IdentityError, build_identity, compare, data_component, identity_sha256
from pilot.snapshot import SnapshotError, check_finished, load_verified_snapshot
from utils.checkpoint import (CheckpointLoadError, atomic_save, load_checkpoint, resolve_resume,
                              save_training_state, sha256_file)
from utils.runinfo import load_config, write_run_info
from utils.seed import seed_everything


# ----------------------------------------------------------------------------- data check (Phase 1)
def batch_hash(batch) -> str:
    h = hashlib.sha256()
    for key in ("lr", "hr"):
        h.update(batch[key].numpy().tobytes())
    return h.hexdigest()[:16]


def data_check(cfg, run_dir, total_iters, resume, limit):
    start = 0
    ck = resolve_resume(run_dir, resume)
    if ck:
        state = load_checkpoint(ck)
        start = state["iteration"]
        print(f"resumed from {ck} at iteration {start}")
        log_lines = open(os.path.join(run_dir, "batches.log")).read().splitlines()[:start]
        with open(os.path.join(run_dir, "batches.log"), "w") as f:  # drop lines past the checkpoint
            f.write("".join(line + "\n" for line in log_lines))
    elif os.path.exists(os.path.join(run_dir, "batches.log")):
        os.remove(os.path.join(run_dir, "batches.log"))
    write_run_info(run_dir, cfg, {"mode": "data_check", "start_iter": start, "resume_ckpt": ck})

    ds = build_train_dataset(cfg, limit)
    loader = make_train_loader(cfg, start, total_iters - start, dataset=ds)
    t0 = time.time()
    with open(os.path.join(run_dir, "batches.log"), "a") as log:
        for it, batch in enumerate(loader, start=start):
            assert batch["lr"].shape[1:] == (3, cfg["data"]["lr_crop"], cfg["data"]["lr_crop"])
            assert batch["hr"].shape[1:] == (3, cfg["data"]["hr_crop"], cfg["data"]["hr_crop"])
            log.write(f"{it} {batch_hash(batch)} {batch['k'][0].item()}\n")
            log.flush()
            done = it + 1
            if done % cfg["train"]["ckpt_every"] == 0 or done == total_iters:
                save_training_state(run_dir, done, {"config": cfg})
    dt = time.time() - t0
    n = total_iters - start
    print(f"data check: {n} iterations in {dt:.1f}s ({n / max(dt, 1e-9):.1f} it/s, "
          f"{n * cfg['data']['effective_batch'] / max(dt, 1e-9):.0f} samples/s)")


# ----------------------------------------------------------------------------- validation
class _ModuleUpscaler:
    """LR uint8 -> SR uint8 with the live generator, fp32, no autocast (locked protocol)."""

    def __init__(self, G, device):
        self.G, self.device = G, device

    @torch.no_grad()
    def __call__(self, lr_u8):
        from metrics import tensor_to_uint8
        x = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        return tensor_to_uint8(self.G(x))


def validate(trainer, cfg, lpips_fn, limit):
    from evaluate import evaluate
    trainer.G.eval()
    try:
        _, summary = evaluate(_ModuleUpscaler(trainer.G, trainer.device), eval_dataset(cfg, "div2k_valid"),
                              None, limit, lpips_fn, log=lambda *_: None)
    finally:
        trainer.G.train()
    return {k: v["mean"] for k, v in summary.items() if isinstance(v, dict)} | {"num_images": summary["num_images"]}


# ----------------------------------------------------------------------------- run protection
def read_jsonl(path):
    """Entries of a JSON-lines log. A half-written LAST line (crash during a write) is dropped;
    a damaged line anywhere else is an error."""
    if not os.path.exists(path):
        return []
    lines = [ln for ln in open(path).read().split("\n") if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"dropping a half-written last line of {path}")
                break
            raise RuntimeError(f"{path}: damaged line {i + 1}")
    return out


def write_jsonl(path, entries):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in entries)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def expected_val_images(cfg):
    n = len(eval_dataset(cfg, "div2k_valid"))
    lim = cfg["train"].get("val_limit")
    return min(n, lim) if lim else n


class CacheMismatchError(IdentityError):
    """An npy cache file does not hold the decoded image it stands for."""


def verify_cache(ds, cache_files):
    """Training reads the npy cache, not the PNG files: every cache file must hold exactly the array
    decoded from its PNG pair (the PNGs are checked against data/manifest.csv by the run identity).
    A stale or edited cache file is refused, never trained on."""
    bad = []
    for name, hp, lp in ds.pairs:
        lr = read_rgb(lp)
        want = {"lr": lr, "hr": align_hr_to_lr(read_rgb(hp), lr, ds.scale)}
        for path in cache_files[name]:
            kind = os.path.basename(path)[len(name) + 1:-len(".npy")]
            got, why = _load_cache_array(path)
            ok = got is not None and got.dtype == want[kind].dtype and got.shape == want[kind].shape \
                and np.array_equal(got, want[kind])
            if not ok:
                bad.append(f"data.train_cache.{name}.{name}_{kind}.npy ({path}{': ' + why if why else ''})")
    _refuse_cache(bad)


def _load_cache_array(path):
    """(array, None), or (None, reason) for a file that is not a plain readable npy array (pickled
    objects are never loaded). A damaged cache file is a refusal, never a crash."""
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False), None
    except (ValueError, OSError, EOFError) as e:
        return None, f"unreadable, {type(e).__name__}"


def _refuse_cache(bad):
    if bad:
        raise CacheMismatchError(
            f"{len(bad)} npy cache file(s) do not hold the decoded training image: " + ", ".join(bad[:20])
            + ". No run folder, checkpoint, model or record was created. Delete these cache files (they are "
            "rebuilt from the verified PNGs) and start again.")


def training_inputs(cfg, limit_images):
    """The training dataset, the exact files it reads (pairs and npy cache) and the validation pairs.
    (train() then checks every cache file against its decoded PNG pair: verify_cache.)"""
    ds = build_train_dataset(cfg, limit_images)
    cache_files = None
    if ds.store.cache_dir:
        # existing cache files must be readable plain arrays before the loader opens them (ensure_all);
        # their CONTENT is checked against the PNGs after the identity (verify_cache)
        _refuse_cache([f"data.train_cache.{n}.{n}_{k}.npy ({p}: {why})"
                       for n, _, _ in ds.pairs for k in ("hr", "lr")
                       for p in [os.path.join(ds.store.cache_dir, f"{n}_{k}.npy")]
                       if os.path.exists(p) for why in [_load_cache_array(p)[1]] if why])
        ds.store.ensure_all()  # build missing cache files now, so their contents can be hashed
        cache_files = {n: [os.path.join(ds.store.cache_dir, f"{n}_{k}.npy") for k in ("hr", "lr")]
                       for n, _, _ in ds.pairs}
    val_pairs = eval_dataset(cfg, "div2k_valid").pairs if cfg["train"]["val_every"] else []
    return ds, cache_files, val_pairs


def same_values(a, b):
    """True if two (nested) checkpoint objects hold identical values: tensors bit-equal with the same
    dtype and shape, everything else ==. (Byte-identical files are NOT expected: pickle shares repeated
    strings only within one save, so a state loaded from a checkpoint serialises to different bytes.)"""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(same_values(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same_values(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a) or torch.is_tensor(b):
        return (torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.cpu(), b.cpu()))
    return type(a) is type(b) and a == b


def verify_written(path, state):
    """Read a just-written checkpoint back: it must load to exactly `state` with the restricted loader
    (weights_only=True, as the Stage-1 snapshot check uses), so every final.pt is known to be loadable
    that way before it is recorded. Returns the SHA-256 of the bytes that were read back."""
    with open(path, "rb") as f:
        data = f.read()
    loaded = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not same_values(loaded, state):
        raise RuntimeError(f"{path} does not read back to the saved values; it is kept for inspection")
    return hashlib.sha256(data).hexdigest()


def verify_finished(run_dir, run_id, records_dir, expected, identity, identity_sha):
    """A finished run: final.pt must match final.json AND the completed-run record outside the run
    folder; the identity stored in final.pt must match the record and the current inputs.
    Returns the list of problems (empty = verified). Reads only; changes nothing."""
    problems = []
    with open(os.path.join(run_dir, "final.json")) as f:
        fj = json.load(f)
    final_pt = os.path.join(run_dir, "final.pt")
    final_sha = sha256_file(final_pt) if os.path.exists(final_pt) else None
    if final_sha != fj.get("sha256"):
        problems.append(f"final.pt SHA-256 {final_sha} != final.json {fj.get('sha256')}")
    rec = records.read_record(records_dir, run_id)
    if rec is None:
        problems.append(f"no completed-run record {records.record_path(records_dir, run_id)}")
    else:
        problems += records.verify_record(rec, dict(expected, final_pt_sha256=final_sha))
    if final_sha is not None and final_sha == fj.get("sha256") and rec is not None \
            and final_sha == rec.get("final_pt_sha256"):   # load only the recorded bytes (restricted)
        try:
            stored = load_checkpoint(final_pt).get("run_identity") or {}
        except CheckpointLoadError as e:
            problems.append(str(e))
            stored = None
    else:
        stored = None
        if final_sha is not None:
            problems.append("final.pt was not loaded: there is no matching record, or its hash does not "
                            "match final.json and the record")
    if stored is not None:
        stored_sha = identity_sha256(stored)
        if rec is not None and stored_sha != rec.get("run_identity_sha256"):
            problems.append(f"identity stored in final.pt ({stored_sha[:12]}...) != record "
                            f"({str(rec.get('run_identity_sha256'))[:12]}...)")
        diffs = compare(stored, identity)
        if diffs:
            problems.append(f"current inputs differ from the finished run in {len(diffs)} place(s): "
                            + ", ".join(diffs[:20]))
    if identity_sha != fj.get("run_identity_sha256"):
        problems.append(f"current identity {identity_sha[:12]}... != final.json "
                        f"{str(fj.get('run_identity_sha256'))[:12]}...")
    if rec is not None and not problems:      # the evidence: logs, validations, P7 window, hashes
        problems += [f"evidence: {p}" for p in evidence.verify_completed_run(rec)[0]]
    return problems


# ----------------------------------------------------------------------------- training
def run_input_files(cfg, train_pairs, val_pairs, cache_files):
    """Every data file of the run identity's data component (images, npy cache, manifest)."""
    files = [p for _, hp, lp in list(train_pairs) + list(val_pairs) for p in (hp, lp)]
    files += [p for paths in (cache_files or {}).values() for p in paths]
    return files + [os.path.join(cfg["paths"]["data_root"], "manifest.csv")]


def make_read_only(paths):
    """Remove all write permission bits (no effect on a process running as root, e.g. on Colab;
    the mid-run data check is the actual control). Symlinks are not followed."""
    for p in paths:
        st = os.lstat(p)
        if not os.path.islink(p) and st.st_mode & 0o222:
            os.chmod(p, st.st_mode & ~0o222)


class InputsChangedError(RuntimeError):
    """Training / validation data changed while the run was in progress."""


def check_inputs_unchanged(identity, cfg, train_pairs, val_pairs, cache_files, when):
    """Hash the data component again and compare it with the run identity (mid-run check)."""
    try:
        current = data_component(cfg["paths"]["data_root"], train_pairs, val_pairs, cache_files)
        diffs = compare(identity["data"], current, "data")
    except (IdentityError, OSError) as e:
        diffs = [str(e)]
    if diffs:
        raise InputsChangedError(
            f"training inputs changed during the run ({when}): {len(diffs)} difference(s): "
            + ", ".join(diffs[:20]) + ". Nothing was saved at this point; earlier checkpoints are kept. "
            "Restore the original data, then --resume (the data are verified again at the start).")


def check_run_request(args, cfg):
    """The gate in front of every training run; creates and changes nothing.
    smoke / pilot: the full request must be approved (pilot/config.validate_run_request).
    test (Python API only; the command line offers smoke and pilot): any config, but never an official
    records folder, and its identity says "test", so it can never start or stand in for a smoke /
    pilot run. Returns (mode, recovery, records_dir)."""
    mode = getattr(args, "mode", None)
    recovery = getattr(args, "recovery", False)
    if mode not in records.MODES:
        raise SystemExit(f"a training run needs --mode smoke or --mode pilot (got {mode!r}); nothing was created")
    if mode != "test":
        try:   # no authorization source exists yet: widening values and recovery reruns are refused
            validate_run_request(cfg, mode=mode, stage=args.stage, arm=args.arm, total_iters=args.iters,
                                 limit_images=args.limit_images, stage1_iters=getattr(args, "stage1_iters", None),
                                 recovery=recovery, widening=(), recovery_authorized=False)
        except PilotConfigError as e:
            raise SystemExit(str(e))
    elif recovery is not False:
        raise SystemExit("a recovery rerun is a pilot-mode run; nothing was created")
    records_dir = getattr(args, "records_dir", None) or records.default_dir(mode)
    try:
        records.check_mode_location(records_dir, mode)
    except records.RecordError as e:
        raise SystemExit(f"{e}; nothing was created")
    return mode, recovery, records_dir


def train(args, cfg):
    mode, recovery, records_dir = check_run_request(args, cfg)   # before anything is created
    try:
        return _train(args, cfg, mode, recovery, records_dir)
    except (records.RecordError, SnapshotError, CheckpointLoadError, InputsChangedError, CacheMismatchError,
            evidence.EvidenceError) as e:
        raise SystemExit(str(e))                         # a clear refusal / stop, never a silent change


def _train(args, cfg, mode, recovery, records_dir):
    from models import InitCheckpointError, load_verified_init
    from trainer import Trainer

    arm = "baseline" if args.stage == 1 else args.arm
    t_cfg = cfg["train"]
    total = args.iters or (t_cfg["stage1_iters"] if args.stage == 1 else t_cfg["stage2_iters"])
    run_dir = args.run_dir
    stage1_iters = getattr(args, "stage1_iters", None) or t_cfg["stage1_iters"]
    run_id = getattr(args, "run_id", None) or os.path.basename(os.path.normpath(os.path.abspath(run_dir)))
    try:
        records.check_location(records_dir, run_dir, run_id)
    except records.RecordError as e:
        raise SystemExit(str(e))
    if args.stage == 2 and not args.snapshot:
        raise SystemExit("Stage 2 needs --snapshot (the Stage-1 final.pt)")
    if args.stage == 2:
        check_finished(args.snapshot)   # fails fast; the full verification follows below

    # never overwrite: a finished run stays as it is; an unfinished one is only resumed
    final_json = os.path.join(run_dir, "final.json")
    finished = bool(args.resume) and os.path.exists(final_json)
    ck = None
    if not finished:
        ck = resolve_resume(run_dir, args.resume)
        if not ck:
            if args.resume:
                raise SystemExit(f"--resume: no checkpoint in {run_dir}. The folder is kept as it is; "
                                 "start the run again in a NEW --run-dir.")
            if os.path.isdir(run_dir) and os.listdir(run_dir):
                raise SystemExit(f"{run_dir} already holds files: use --resume, or choose a new --run-dir")
            if records.read_record(records_dir, run_id) is not None:
                raise SystemExit(f"run id {run_id!r} already has a completed-run record in {records_dir}: "
                                 "choose another --run-id / --run-dir")

    ds, cache_files, val_pairs = training_inputs(cfg, args.limit_images)
    identity = build_identity(cfg, args.stage, arm, total, args.limit_images, ds.pairs, val_pairs, cache_files,
                              snapshot_path=args.snapshot if args.stage == 2 else None,
                              with_validation=bool(t_cfg["val_every"]), mode=mode, recovery=recovery)
    identity_sha = identity_sha256(identity)
    if cache_files is not None:   # after the PNGs were checked against the manifest (identity); before anything
        verify_cache(ds, cache_files)
    make_read_only(run_input_files(cfg, ds.pairs, val_pairs, cache_files))   # once hashed

    def check_inputs(when):
        check_inputs_unchanged(identity, cfg, ds.pairs, val_pairs, cache_files, when)
    expected = {"run_id": run_id, "mode": mode, "stage": args.stage, "arm": arm, "total_iters": total,
                "status": "complete",
                "run_identity_sha256": identity_sha}
    if finished:
        problems = verify_finished(run_dir, run_id, records_dir, expected, identity, identity_sha)
        if problems:
            raise SystemExit(f"finished run {run_dir} failed verification; nothing was changed:\n  "
                             + "\n  ".join(problems))
        print(f"{run_dir} is already finished (final.pt, completed-run record and run identity verified); "
              "nothing to do")
        return
    snap = snap_info = None
    if args.stage == 2 and not ck:   # fresh Stage 2: verify the snapshot before anything is created
        snap, snap_info = load_verified_snapshot(args.snapshot, cfg, identity, records_dir, stage1_iters)

    os.makedirs(run_dir, exist_ok=True)
    trainer = Trainer(cfg, arm, args.stage)
    dev = trainer.device
    extra = {"mode": mode, "recovery": recovery, "stage": args.stage, "arm": arm, "total_iters": total,
             "limit_images": args.limit_images,
             "run_id": run_id, "records_dir": os.path.abspath(records_dir),
             "run_identity_sha256": identity_sha, "software": identity["software"], "report": identity["report"]}

    lpips_fn = None
    if t_cfg["val_every"]:
        from metrics import LPIPSMetric
        lpips_fn = LPIPSMetric(cfg["eval"]["lpips_net"], dev)

    pending_val = False
    log_path, val_path = os.path.join(run_dir, "train_log.jsonl"), os.path.join(run_dir, "val_log.jsonl")
    if ck:
        marker = evidence.failed_marker(run_dir)
        if marker is not None:
            raise SystemExit(f"{run_dir} is marked failed ({marker.get('reason')}); it is never resumed. "
                             "Start the run again under a NEW --run-id / --run-dir.")
        state = load_checkpoint(ck, map_location=dev)
        diffs = compare(state.get("run_identity") or {}, identity)
        if diffs:
            raise SystemExit(f"refusing to resume {ck}: the run identity differs in {len(diffs)} place(s): "
                             + ", ".join(diffs[:20]))
        if args.stage == 2:   # the snapshot this run started from must still verify
            load_verified_snapshot(args.snapshot, cfg, identity, records_dir, stage1_iters)
        start, offset = state["stage_iter"], state["global_offset"]
        # the logs must still hold exactly what they held at this checkpoint; if not, the run cannot be
        # resumed safely: it is marked failed (never resumed) and kept as it is
        bad = evidence.check_logs_against_checkpoint(run_dir, state.get("logs"))
        if bad:
            evidence.mark_failed(run_dir, run_id, "logs changed after checkpoint: " + "; ".join(bad), ck)
            raise SystemExit(f"refusing to resume {ck}: " + "; ".join(bad) + f". {run_dir} is marked failed "
                             "and kept as it is; start the run again under a NEW --run-id / --run-dir.")
        trainer.load_state_dict(state["trainer"], strict_arm=True)
        extra.update(resumed_from=ck, resumed_sha256=sha256_file(ck))
        # only log bytes covered by this checkpoint are trusted; everything later (including a validation
        # of this iteration, which always runs after the checkpoint is saved) is archived in a side file,
        # and a validation due at this iteration is run again on the verified checkpoint weights
        sides = evidence.restore_logs_to_checkpoint(run_dir, state["logs"], start)
        pending_val = bool(t_cfg["val_every"]) and start > 0 and (start % t_cfg["val_every"] == 0 or start == total)
        print(f"resumed {ck} at stage iteration {start}" + (" (its validation is run again)" if pending_val else "")
              + (f"; later log lines moved to {', '.join(os.path.basename(x) for x in sides)}" if sides else ""))
    elif args.stage == 1:
        init = cfg["generator"]["init_checkpoint"]
        sha = identity["model"]["init_checkpoint_sha256"]    # hashed with the run identity
        if cfg["generator"].get("init_sha256") and sha != cfg["generator"]["init_sha256"]:
            raise RuntimeError(f"init checkpoint hash {sha} != pinned {cfg['generator']['init_sha256']}")
        # one read: these bytes must still hash to the identity value, and exactly they are loaded
        try:
            load_verified_init(trainer.G, init, expected_sha256=sha)
        except InitCheckpointError as e:
            raise SystemExit(f"{e} (the file changed after the run identity was computed, or is not a "
                             "plain RRDB checkpoint)")
        trainer.G.to(dev)
        start, offset = 0, 0
        extra.update(init_checkpoint=init, init_sha256=sha)
    else:
        trainer.load_state_dict(snap["trainer"], strict_arm=False)
        start, offset = 0, snap["stage_iter"]  # data continues after the Stage-1 samples
        extra.update(snap_info)
        del snap
    write_run_info(run_dir, cfg, extra)
    n_val_expected = expected_val_images(cfg) if t_cfg["val_every"] else 0

    def run_validation(stage_iter, **flags):
        v = validate(trainer, cfg, lpips_fn, t_cfg.get("val_limit"))
        check_inputs(f"after the validation at stage iteration {stage_iter}; its result was not logged")
        v.update(stage_iter=stage_iter, global_iter=offset + stage_iter, expected_images=n_val_expected,
                 complete=v["num_images"] == n_val_expected, **flags)
        with open(val_path, "a") as f:
            f.write(json.dumps(v) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if not v["complete"]:
            raise RuntimeError(f"validation at {stage_iter} used {v['num_images']} of {n_val_expected} images")
        return v

    loader = make_train_loader(cfg, offset + start, total - start, dataset=ds)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if pending_val:
        run_validation(start, redone_after_resume=True)

    agg, n_agg, t0 = {}, 0, time.time()
    for i, batch in enumerate(loader, start=start):
        lr_factor = trainer.set_lr(i, total)
        log = trainer.train_step(batch["lr"], batch["hr"], stage2_iter=i if args.stage == 2 else 0)
        if log.pop("nonfinite"):
            atomic_save({"stage_iter": i, "trainer": trainer.state_dict(), "log": log},
                        os.path.join(run_dir, "nonfinite_dump.pt"))
            raise FloatingPointError(f"non-finite loss at stage iteration {i}: {log}")
        for k, v in log.items():
            if math.isfinite(v):
                agg[k] = agg.get(k, 0.0) + v
        agg["g/step_skipped_count"] = agg.get("g/step_skipped_count", 0.0) + log["g/step_skipped"]
        n_agg += 1
        done = i + 1
        if done % t_cfg["log_every"] == 0 or done == total:
            dt = time.time() - t0
            rec = {k: v / n_agg for k, v in agg.items() if k != "g/step_skipped_count"}
            rec.update(stage_iter=done, n_iters=n_agg, sums={k: agg[k] for k in evidence.P7_KEYS if k in agg},
                       global_iter=offset + done, lr_factor=lr_factor,
                       it_per_s=n_agg / dt, skipped_g_steps=agg.get("g/step_skipped_count", 0.0))
            if dev == "cuda":
                rec["peak_vram_GB"] = torch.cuda.max_memory_allocated() / 1e9
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{arm} s{args.stage}] it {done}/{total} " + " ".join(
                f"{k}={rec[k]:.4g}" for k in ("g/total", "g/vgg_raw", "g/adv_s_raw", "d_s/loss", "d_f/loss",
                                             "g/spec_raw", "it_per_s") if k in rec))
            agg, n_agg, t0 = {}, 0, time.time()
        if done % t_cfg["ckpt_every"] == 0 or done == total:
            check_inputs(f"before the checkpoint at stage iteration {done}")
            evidence.sync_logs(run_dir)
            save_training_state(run_dir, done, {"stage_iter": done, "global_offset": offset,
                                                "run_identity": identity, "logs": evidence.log_state(run_dir),
                                                "trainer": trainer.state_dict()})
        if t_cfg["val_every"] and (done % t_cfg["val_every"] == 0 or done == total):
            v = run_validation(done)
            print(f"[val] it {done}: " + " ".join(f"{k}={v[k]:.4f}" for k in ("psnr_y", "lpips", "rse_hf")))

    evidence.sync_logs(run_dir)
    ev = evidence.build_evidence(run_dir, evidence.evidence_meta(cfg, identity, identity_sha, run_id, n_val_expected))
    final_state = {"stage_iter": total, "global_offset": offset, "run_identity": identity,
                   "evidence": ev, "trainer": trainer.state_dict()}
    final = os.path.join(run_dir, "final.pt")
    check_inputs("before final.pt and its completed-run record are written")
    old_rec = records.read_record(records_dir, run_id)
    if (old_rec is not None and os.path.exists(final) and sha256_file(final) == old_rec.get("final_pt_sha256")
            and not records.verify_record(old_rec, dict(expected, final_pt_sha256=old_rec["final_pt_sha256"]))
            and same_values(load_checkpoint(final), final_state)):
        # died after the record but before final.json: keep the recorded final.pt (same values;
        # a new save would hold the same values in different bytes and no longer match the record)
        print(f"keeping {final}: it matches the completed-run record and the resumed state")
    else:
        if os.path.exists(final):   # an unrecorded final.pt (interrupted finish): set aside, never overwritten
            k = 0
            while True:
                try:
                    os.link(final, os.path.join(run_dir, f"final.unrecorded.{k}.pt"))
                    break
                except FileExistsError:
                    k += 1
            os.remove(final)
        atomic_save(final_state, final)
    final_sha = verify_written(final, final_state)
    try:  # the independent record first: final.json only exists once the record does
        record_file = records.write_record(records_dir, records.make_record(
            run_id, run_dir, mode, args.stage, arm, total, final_sha, identity_sha,
            final_bytes=os.path.getsize(final), evidence=ev))
    except records.RecordError as e:
        raise SystemExit(f"{e}\nfinal.json was NOT written; {run_dir} is kept as it is")
    rec = {"final": final, "sha256": final_sha, "mode": mode, "stage": args.stage, "arm": arm,
           "stage_iters": total, "global_iters_end": offset + total, "run_id": run_id,
           "run_identity_sha256": identity_sha, "evidence_sha256": evidence.evidence_sha256(ev),
           "completed_run_record": os.path.abspath(record_file)}
    write_json_atomic(final_json, rec)
    print("final checkpoint:", rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=["smoke", "pilot"], help="training runs: smoke or pilot (required)")
    ap.add_argument("--recovery", action="store_true",
                    help="pilot D_f-collapse recovery rerun (P7); refused until the selection procedure authorizes it")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--arm", choices=["baseline", "spectral_loss", "dual"], default="baseline")
    ap.add_argument("--snapshot", help="Stage-1 final.pt (Stage 2 only)")
    ap.add_argument("--iters", type=int, help="override train.stage{1,2}_iters (pilot)")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="resume from latest checkpoint in --run-dir, or from the given path")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--data-check", type=int, default=0, metavar="ITERS")
    ap.add_argument("--limit-images", type=int, default=None, help="first N DIV2K train images (pilot)")
    ap.add_argument("--stage1-iters", type=int, default=None,
                    help="Stage 2: iterations the Stage-1 snapshot must hold (default train.stage1_iters)")
    ap.add_argument("--run-id", default=None, help="name of the completed-run record (default: run folder name)")
    ap.add_argument("--records-dir", default=None,
                    help="completed-run records, outside every run folder (default results/phase5/run_records "
                         "for pilot runs, results/phase5/smoke_run_records for smoke runs)")
    args = ap.parse_args()

    if args.data_check and (args.mode or args.recovery):
        raise SystemExit("--mode / --recovery are training options; --data-check is the Phase 1 loader check "
                         "(no training, no record)")
    cfg = load_config(args.config, args.set)
    seed_everything(cfg["seed"])
    if args.data_check:
        data_check(cfg, args.run_dir, args.data_check, args.resume, args.limit_images)
        return
    if args.stage is None:
        raise SystemExit("--stage is required for training")
    if args.stage == 1 and args.arm != "baseline":
        raise SystemExit("Stage 1 is shared (G + D_s): do not pass --arm")
    if args.mode is None:
        raise SystemExit("--mode smoke or --mode pilot is required for training")
    train(args, cfg)


if __name__ == "__main__":
    main()
