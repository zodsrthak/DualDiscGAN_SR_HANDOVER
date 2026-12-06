"""Phase 5: completed-run records, kept OUTSIDE the run directories.

When a run finishes, train.py writes one JSON record per run ID to the records folder of its mode
(meant to be committed to git):

    pilot  results/phase5/run_records/          (OFFICIAL_DIRS["pilot"]; DEFAULT_DIR)
    smoke  results/phase5/smoke_run_records/    (OFFICIAL_DIRS["smoke"]; SMOKE_DEFAULT_DIR)

A run may not write to the other mode's official folder, and a "test" run (Python API only, never
the command line) to neither, so smoke and test results can never appear among the pilot records.

    run_id, run_dir, mode, stage, arm, total_iters, status "complete",
    final_pt_sha256, final_pt_bytes, run_identity_sha256, evidence_sha256, evidence,
    git_commit, git_tracked_files_modified, completed_utc

`evidence` (Stage 5, pilot/evidence.py) holds the log hashes, the validations, the exact P7 window
measurements, λ values, learning rates and the config / identity / snapshot hashes of the run;
`evidence_sha256` is its canonical hash (a KEY_FIELD). pilot/evidence.verify_completed_run checks a
record against final.pt, final.json and the current logs.

A record is created with an exclusive create (link of a fully written temp file), so an existing
record is never overwritten: writing a DIFFERENT record for the same run ID is refused, writing an
identical one (a resume after a crash between the record and final.json) is accepted. A crash while
the record is being written leaves either no record (the run is then finished again on --resume) or
the complete record; never a partial one. A stray <run-id>.json.<pid>.tmp left by a killed process
is ignored. An unreadable record is an error, never treated as missing.

Resuming a finished run checks final.pt against final.json AND against this record, and the run
identity stored in final.pt against the record and against the current inputs.

Limits of this protection
-------------------------
- It detects accidental damage, partial writes and changes made to a run folder alone.
- Someone who can edit BOTH the run folder and the record can make them agree again. Committing the
  record to git makes such a later edit visible in the history (a changed or replaced record shows
  up in `git log -p` / a diff against the commit that added it); it does not make it impossible:
  anyone who can rewrite the git history (and the remote, if any) can remove that trace as well.
- The record proves which bytes were checked at completion time; it says nothing about how those
  bytes were produced. The run identity, the logs and the code at the recorded commit cover that.
"""
import json
import os
import re
import subprocess
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The official folders (fixed; never redirected). DEFAULT_DIR / SMOKE_DEFAULT_DIR are the defaults
# train.py uses and may be redirected (the test suite points them at temporary folders).
OFFICIAL_DIRS = {"pilot": os.path.join(REPO, "results", "phase5", "run_records"),
                 "smoke": os.path.join(REPO, "results", "phase5", "smoke_run_records")}
DEFAULT_DIR = OFFICIAL_DIRS["pilot"]
SMOKE_DEFAULT_DIR = OFFICIAL_DIRS["smoke"]
MODES = ("smoke", "pilot", "test")      # "test": Python API only (train.train), never an official folder
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# fields that must agree between an existing record and a new one for the same run ID
KEY_FIELDS = ("run_id", "mode", "stage", "arm", "total_iters", "status", "final_pt_sha256",
              "run_identity_sha256", "evidence_sha256")


class RecordError(RuntimeError):
    pass


def _inside(child, parent):
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return os.path.commonpath([child, parent]) == parent


def check_location(records_dir, run_dir, run_id):
    if not RUN_ID.match(run_id or ""):
        raise RecordError(f"run id {run_id!r}: use letters, digits, '.', '_' or '-' (max 128)")
    if _inside(records_dir, run_dir):
        raise RecordError(f"records folder {records_dir} must not be inside the run folder {run_dir}")
    if _inside(run_dir, records_dir):
        raise RecordError(f"run folder {run_dir} must not be inside the records folder {records_dir}")


def default_dir(mode):
    """The records folder a run of this mode uses when --records-dir is not given."""
    return SMOKE_DEFAULT_DIR if mode == "smoke" else DEFAULT_DIR


def check_mode_location(records_dir, mode):
    """A run writes only to its own mode's records: never to the other mode's official folder, and a
    test run to no official folder at all."""
    if mode not in MODES:
        raise RecordError(f"unknown run mode {mode!r}")
    for other, d in OFFICIAL_DIRS.items():
        if other != mode and _inside(records_dir, d):          # the folder itself or any folder inside it
            raise RecordError(f"a {mode} run may not write completed-run records to the official {other} "
                              f"records folder {d}")


def record_path(records_dir, run_id):
    return os.path.join(records_dir, f"{run_id}.json")


def read_record(records_dir, run_id):
    """The record, or None if there is none. An unreadable record is an error (never treated as
    missing, so it can never be replaced)."""
    p = record_path(records_dir, run_id)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            rec = json.load(f)
    except (OSError, ValueError) as e:
        raise RecordError(f"completed-run record {p} is unreadable ({e}); it was NOT changed: inspect it")
    if not isinstance(rec, dict):
        raise RecordError(f"completed-run record {p} is not a JSON object; it was NOT changed: inspect it")
    return rec


def git_state():
    """Commit of the repository the code runs from, and whether tracked files differ from it."""
    def git(*a):
        return subprocess.check_output(["git", *a], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_tracked_files_modified": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except Exception:
        return {"git_commit": None, "git_tracked_files_modified": None}


def make_record(run_id, run_dir, mode, stage, arm, total_iters, final_sha, identity_sha,
                final_bytes=None, evidence=None):
    from pilot.evidence import evidence_sha256
    return {"run_id": run_id, "run_dir": os.path.abspath(run_dir), "mode": mode, "stage": stage, "arm": arm,
            "total_iters": total_iters, "status": "complete", "final_pt_sha256": final_sha,
            "final_pt_bytes": final_bytes, "run_identity_sha256": identity_sha,
            "evidence_sha256": evidence_sha256(evidence) if evidence is not None else None,
            "evidence": evidence, **git_state(),
            "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def verify_record(rec, expected):
    """Problems (empty list = fine) where a record differs from the expected KEY_FIELDS values."""
    return [f"record {k}: {rec.get(k)!r} != expected {expected[k]!r}" for k in KEY_FIELDS
            if k in expected and rec.get(k) != expected[k]]


def write_record(records_dir, rec):
    """Create the record; never overwrite. Returns its path."""
    os.makedirs(records_dir, exist_ok=True)
    path = record_path(records_dir, rec["run_id"])
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)            # atomic, and fails if the record already exists
    except FileExistsError:
        old = read_record(records_dir, rec["run_id"])
        problems = verify_record(old, rec)
        if problems:
            raise RecordError(f"a different completed-run record already exists at {path}; it was NOT "
                              "overwritten:\n  " + "\n  ".join(problems))
    finally:
        os.remove(tmp)
    fd = os.open(records_dir, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return path
