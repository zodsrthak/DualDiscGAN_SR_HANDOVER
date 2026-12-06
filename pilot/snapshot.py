"""Phase 5: the Stage-1 snapshot that every Stage-2 run starts from.

The snapshot is the final.pt of a FINISHED Stage-1 run. Before a Stage-2 run uses it (fresh start or
resume), load_verified_snapshot() reads the file ONCE into memory, hashes those bytes and loads the
checkpoint from the same bytes (so the file cannot change between check and use). It works in two
phases: (1) on the raw bytes, before anything is unpickled: completion, integrity, final.json and the
independent record; only bytes that match final.json AND the record are loaded, and only with
torch.load(weights_only=True) (no arbitrary code). (2) on the loaded content: everything else.
It refuses the snapshot unless every check below holds:

  completion   the file is <run>/final.pt (never an iter_*.pt checkpoint), <run>/final.json exists,
               and an independent completed-run record exists (pilot/records.py)
  provenance   the record's run folder is the folder the snapshot is read from (symlinks resolved):
               a copied or moved Stage-1 run is refused (restore it to the recorded folder)
  integrity    SHA-256 of the bytes = final.json = the record = the snapshot hash in the Stage-2
               run identity
  identity     the run identity stored in the snapshot hashes to the value in final.json and in the
               record; its config hash matches the config stored in the trainer state; its init
               checkpoint hash is the pinned one
  iterations   Stage 1, arm baseline, global offset 0, and exactly the expected number of Stage-1
               iterations in the checkpoint, its identity, final.json and the record
  mode         the Stage-1 run was made in the same mode (smoke / pilot / test) as this Stage-2 run
               (record and stored identity) and was not a recovery run
  content      a Stage-1 trainer state (G + D_s and their optimizers / scalers, no D_f)
  evidence     (Stage 5) the evidence in the snapshot equals the record's, and the Stage-1 run verifies
               end to end (pilot/evidence.verify_completed_run: logs rebuilt and compared, validations,
               final.json, identity, config; not marked failed)
  compatible   the Stage-1 config equals the Stage-2 config except for the keys only Stage 2 uses
               (STAGE2_MAY_DIFFER), and the Stage-1 identity equals the Stage-2 identity except for
               the parts that necessarily differ (IDENTITY_MAY_DIFFER): same data, cache, manifest,
               validation set, architecture, weights, statistics, code and software versions

All problems are reported together (SnapshotError). The snapshot is never modified.
"""
import hashlib
import io
import json
import os

import torch

from pilot import evidence, records
from pilot.identity import compare, identity_sha256, result_config, sha256_json

FINAL_NAME = "final.pt"
# config keys a Stage-2 run may set differently from the Stage-1 run whose snapshot it uses:
# the arm's spectral weight (lambda_f / lambda_fft) and the D_f learning rate (recovery rerun);
# none of them is used in Stage 1 (G + D_s only).
STAGE2_MAY_DIFFER = ("loss.lambda_f", "loss.lambda_fft", "optim.lr_df")
# identity parts that differ between Stage 1 and Stage 2 by construction
IDENTITY_MAY_DIFFER = ("run.stage", "run.arm", "run.recovery", "run.total_iters", "config_sha256",
                       "model.init_checkpoint_sha256", "snapshot_sha256")
STAGE1_TRAINER_KEYS = {"arm", "stage", "config", "G", "D_s", "opt_g", "opt_ds", "scaler_g", "scaler_ds"}


class SnapshotError(RuntimeError):
    pass


def _same(a, b):
    """Equal values of the same type (Python's == treats True == 1 == 1.0)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _read_json_object(path, what):
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise SnapshotError(f"Stage-1 snapshot rejected: {what} {path} is unreadable ({e})")
    if not isinstance(d, dict):
        raise SnapshotError(f"Stage-1 snapshot rejected: {what} {path} is not a JSON object")
    return d


def _flat(x, prefix=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: x}


def config_differences(stage1_cfg, stage2_cfg):
    """Result-relevant config keys that differ, other than STAGE2_MAY_DIFFER."""
    a, b = _flat(result_config(stage1_cfg)), _flat(result_config(stage2_cfg))
    return sorted(k for k in set(a) | set(b)
                  if k not in STAGE2_MAY_DIFFER and (k not in a or k not in b or not _same(a[k], b[k])))


def check_finished(path):
    """Cheap completion check (before anything is hashed): <run>/final.pt and <run>/final.json exist.
    Returns (absolute path, path of final.json)."""
    path = os.path.abspath(path)
    if os.path.basename(path) != FINAL_NAME:
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: it must be the {FINAL_NAME} of a finished "
                            "Stage-1 run, not an intermediate checkpoint")
    run_dir = os.path.dirname(os.path.realpath(path))
    fj_path = os.path.join(run_dir, "final.json")
    if not os.path.isfile(path) or not os.path.isfile(fj_path):
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: the Stage-1 run is not finished "
                            f"({'final.json' if os.path.isfile(path) else FINAL_NAME} missing in {run_dir})")
    return path, fj_path


def load_verified_snapshot(path, cfg, stage2_identity, records_dir, stage1_iters):
    """Returns (checkpoint dict, info). Raises SnapshotError listing every problem of the phase that
    failed (phase 1: bytes, final.json, record; phase 2: content and compatibility)."""
    path, fj_path = check_finished(path)
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    fj = _read_json_object(fj_path, "final.json")
    problems = []

    def want(ok, msg):
        if not ok:
            problems.append(msg)

    def fail(phase):
        if problems:
            raise SnapshotError(f"Stage-1 snapshot {path} rejected{phase}; nothing was changed:\n  "
                                + "\n  ".join(problems))

    # ---- phase 1: the raw bytes, final.json and the independent record (nothing unpickled yet)
    want(fj.get("sha256") == sha, f"SHA-256 {sha[:12]}... != final.json {str(fj.get('sha256'))[:12]}...")
    want(stage2_identity.get("snapshot_sha256") == sha,
         "the file changed after the Stage-2 run identity was computed")
    want(_same(fj.get("stage"), 1) and _same(fj.get("stage_iters"), stage1_iters),
         f"final.json says stage {fj.get('stage')!r} with {fj.get('stage_iters')!r} iterations")
    run_id = fj.get("run_id")
    s2_run = stage2_identity.get("run") if isinstance(stage2_identity.get("run"), dict) else {}
    mode = s2_run.get("mode")
    want(mode in records.MODES, f"the Stage-2 run identity names no valid mode ({mode!r})")
    rec = None
    if not (isinstance(run_id, str) and records.RUN_ID.match(run_id)):
        problems.append(f"final.json run id {run_id!r} is not a valid run id")
    else:
        rec = records.read_record(records_dir, run_id)      # an unreadable record raises RecordError
        if rec is None:
            problems.append(f"no completed-run record for run id {run_id!r} in {records_dir}")
        else:
            problems += records.verify_record(rec, {
                "run_id": run_id, "mode": mode, "stage": 1, "arm": "baseline", "total_iters": stage1_iters,
                "status": "complete", "final_pt_sha256": sha})
            rec_dir = rec.get("run_dir")
            if not (isinstance(rec_dir, str) and os.path.isabs(rec_dir)
                    and os.path.realpath(rec_dir) == os.path.dirname(fj_path)):
                problems.append(f"record run folder {rec_dir!r} is not the folder the snapshot is read from "
                                f"({os.path.dirname(fj_path)}); a copied or moved Stage-1 run is not accepted")
    fail(" before its contents were loaded")

    # ---- phase 2: content (these bytes match final.json and the record)
    try:
        snap = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except Exception as e:   # damaged bytes, or objects a plain checkpoint never contains
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: cannot be loaded as a plain checkpoint ({e})")
    if not isinstance(snap, dict) or not isinstance(snap.get("trainer"), dict):
        raise SnapshotError(f"Stage-1 snapshot {path} rejected: not a training checkpoint")
    tr = snap["trainer"]
    ident = snap.get("run_identity") if isinstance(snap.get("run_identity"), dict) else {}
    ident_sha = identity_sha256(ident) if ident else None
    run = ident.get("run") if isinstance(ident.get("run"), dict) else {}
    want(bool(ident), "no run identity stored in the snapshot")
    want(_same(tr.get("stage"), 1) and tr.get("arm") == "baseline",
         f"trainer state is stage {tr.get('stage')!r} arm {tr.get('arm')!r}, not Stage 1 baseline")
    want(set(tr) == STAGE1_TRAINER_KEYS,
         f"trainer state keys {sorted(set(tr) ^ STAGE1_TRAINER_KEYS)} differ from a Stage-1 state")
    want(isinstance(tr.get("config"), dict), "no config in the trainer state")
    # iterations
    want(_same(snap.get("stage_iter"), stage1_iters),
         f"checkpoint holds {snap.get('stage_iter')!r} Stage-1 iterations, expected {stage1_iters}")
    want(_same(snap.get("global_offset"), 0), f"global offset {snap.get('global_offset')!r} != 0")
    want(_same(run.get("stage"), 1) and run.get("arm") == "baseline" and _same(run.get("total_iters"), stage1_iters),
         f"stored identity run {run} is not Stage 1 baseline with {stage1_iters} iterations")
    want(run.get("mode") == mode and run.get("recovery") is False,
         f"stored identity run mode {run.get('mode')!r} / recovery {run.get('recovery')!r}: a {mode!r} Stage 2 "
         f"needs a non-recovery Stage 1 of mode {mode!r}")
    # identity
    want(fj.get("run_identity_sha256") == ident_sha,
         f"identity stored in the snapshot ({str(ident_sha)[:12]}...) != final.json "
         f"({str(fj.get('run_identity_sha256'))[:12]}...)")
    want(rec.get("run_identity_sha256") == ident_sha,
         f"identity stored in the snapshot ({str(ident_sha)[:12]}...) != record "
         f"({str(rec.get('run_identity_sha256'))[:12]}...)")
    if isinstance(tr.get("config"), dict):
        want(ident.get("config_sha256") == sha256_json(result_config(tr["config"])),
             "config in the trainer state does not match the config hash in the stored identity")
    want((ident.get("model") or {}).get("init_checkpoint_sha256") == cfg["generator"]["init_sha256"],
         "Stage 1 did not start from the pinned init checkpoint")
    # compatibility with this Stage-2 run
    if isinstance(tr.get("config"), dict):
        diff = config_differences(tr["config"], cfg)
        want(not diff, "Stage-2 config differs from the Stage-1 config in: " + ", ".join(diff[:20]))
    if ident:
        diff = [d for d in compare(ident, stage2_identity) if d not in IDENTITY_MAY_DIFFER]
        want(not diff, "Stage-2 run identity differs from the Stage-1 identity in: " + ", ".join(diff[:20]))
    # the Stage-1 run's evidence: logs, validations and hashes, rebuilt and compared
    want(snap.get("evidence") is not None and snap.get("evidence") == rec.get("evidence"),
         "evidence in the snapshot is missing or != the record evidence")
    if not problems:
        problems += [f"Stage-1 evidence: {p}" for p in evidence.verify_completed_run(rec)[0]]
    fail("")
    return snap, {"snapshot": path, "snapshot_sha256": sha, "stage1_run_id": run_id,
                  "stage1_run_dir": os.path.dirname(fj_path),
                  "stage1_record": records.record_path(records_dir, run_id), "stage1_iters": stage1_iters}
