"""Phase 5: run evidence - what a pilot decision may rely on, captured and verified.

Every training run keeps two logs in its run folder:

    train_log.jsonl   one entry per log window: means over the window, plus (Stage 5)
                      n_iters  the iterations the window covers: (stage_iter - n_iters, stage_iter]
                      sums     exact sums of the P7 quantities over the window (dual arm only)
    val_log.jsonl     one entry per validation (metric means, stage_iter, expected_images, complete)

Protection while the run is in progress
---------------------------------------
- Before every periodic checkpoint both logs are fsynced and their byte length and SHA-256 are stored
  IN the checkpoint (`log_state`). On --resume the logs must still start with exactly those bytes
  (`check_logs_against_checkpoint`); otherwise the run cannot be resumed safely and is marked failed
  (`mark_failed`, an exclusive failed.json that is never removed or overwritten). A restart then uses
  a new run ID.
- Only bytes covered by the checkpoint's stored length and SHA-256 are trusted. Every line written
  after it (training windows AND validation entries, complete or not, intact, edited or truncated)
  is moved byte for byte to a uniquely named side file `<log>.after_iter_<N>.<k>.jsonl` (exclusive
  create; never deleted or overwritten) before training continues; side files are never read as
  results. A validation that is due at the checkpoint iteration and is not covered by the checkpoint
  (it always runs after the checkpoint is saved) is therefore run again on the verified checkpoint
  weights, and that new entry is the official one. Each resume archives what is unprotected again, so
  the official log never holds two entries for one validation iteration.

Evidence at completion
----------------------
`build_evidence(run_dir, meta)` is a pure function of the two log files and the run's metadata:

    logs         byte length, SHA-256 and entry count of each log
    train        the train-log windows tile iterations 1..total exactly once, in order; each entry's
                 lr_factor equals the approved schedule (x lr_gamma at each milestone) at its last iteration
    validations  every expected validation (each multiple of val_every, and the last iteration) exactly
                 once in the official val_log.jsonl, complete, with the expected number of images
                 (pilot: 2,000 and 4,000, 100 images); side files are never read
    p7           (dual) the exact means over the last window_iters iterations (pilot: 1,000) of d_f/loss,
                 d_f/real_logit, d_f/fake_logit and the logit gap, from the window sums; the iterations
                 they cover. Measurements only: the P7 thresholds are applied by the selection.
    meta         run ID, mode, stage, arm, iterations, λ_f / λ_fft, base learning rates (G, D_s, D_f),
                 LR schedule, ramp length, config / identity / Stage-1 snapshot hashes, recovery

It is stored in final.pt, in final.json (its hash) and in the completed-run record (the object and its
hash, `evidence_sha256`, a record KEY_FIELD). `verify_completed_run` checks a finished run end to end
and REBUILDS the evidence from the current log files: any edited, truncated or extended log, a missing
validation, a config / identity / checkpoint mismatch or a missing final.pt is reported.

Limits: as for the records (pilot/records.py): this detects accidental damage, partial writes and
inconsistent edits; someone who rewrites the logs, final.pt and the record consistently is detected
only by the independent anchor (the append-only evidence branch, below).

Evidence anchor (Stage 5 group 3)
---------------------------------
Pilot evidence is also committed to a separate ORPHAN branch, EVIDENCE_BRANCH ("phase5-pilot-evidence"),
through its own git worktree (scripts/anchor_evidence.py is the command-line interface). The branch
holds no source files and never a checkpoint (*.pt is refused); checkpoints stay in their run folders,
covered by the SHA-256 and size in the records and the manifests. Layout:

    runs/<run-id>/record.json        the completed-run record (byte copy)
    runs/<run-id>/final.json         byte copy
    runs/<run-id>/train_log.jsonl    byte copy
    runs/<run-id>/val_log.jsonl      byte copy
    runs/<run-id>/ANCHOR.json        manifest: run ID, source commit, SHA-256 + size of every file
                                     above, evidence / final.pt / identity hashes
    decisions/<sha256>.json          a selection decision (content-hash named)

It is append-only: a commit may only ADD files (`verify_anchor_history` checks every commit of the
branch: one root, linear, only additions, no *.pt); anchoring a file that already exists with other
bytes is refused (conflict), with the same bytes it is a no-op. Every commit message names the source
commit, the run ID or decision hash and the SHA-256 of every added file. The selection
(pilot/selection.py) requires every input file to be byte-identical to its copy at the branch tip and
records that tip. The owner keeps each reported commit hash outside the repository, so a rewritten
branch is visible as a changed hash.
"""
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone

EVIDENCE_VERSION = 1
LOGS = {"train_log": "train_log.jsonl", "val_log": "val_log.jsonl"}
P7_KEYS = ("d_f/loss", "d_f/real_logit", "d_f/fake_logit")
FAILED_MARKER = "failed.json"


class EvidenceError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- hashing
def canonical(obj) -> bytes:
    """One byte representation per JSON value (sorted keys, no spaces; NaN / inf refused)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def evidence_sha256(ev) -> str:
    try:
        return hashlib.sha256(canonical(ev)).hexdigest()
    except (TypeError, ValueError) as e:
        raise EvidenceError(f"evidence is not plain finite JSON ({e})")


def _read(path):
    if not os.path.exists(path):
        return b""
    with open(path, "rb") as f:
        return f.read()


def _state(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def log_state(run_dir):
    """Byte length and SHA-256 of both logs as they are now (a missing log = 0 bytes)."""
    return {name: _state(_read(os.path.join(run_dir, f))) for name, f in LOGS.items()}


def sync_logs(run_dir):
    """fsync both logs, so the state stored in a checkpoint is on disk before the checkpoint is."""
    for f in LOGS.values():
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            fd = os.open(p, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def parse_jsonl(data, name):
    """Entries of a complete log: every line a JSON object, the file ending with a newline."""
    if not data:
        return []
    if not data.endswith(b"\n"):
        raise EvidenceError(f"{name}: the last line is incomplete")
    out = []
    for i, ln in enumerate(data.split(b"\n")[:-1], 1):
        try:
            e = json.loads(ln)
        except ValueError:
            raise EvidenceError(f"{name}: line {i} is not valid JSON")
        if not isinstance(e, dict):
            raise EvidenceError(f"{name}: line {i} is not a JSON object")
        out.append(e)
    return out


# ----------------------------------------------------------------------------- failed runs
def failed_marker(run_dir):
    p = os.path.join(run_dir, FAILED_MARKER)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"reason": "failed.json is unreadable"}


def mark_failed(run_dir, run_id, reason, checkpoint=None):
    """Mark a run that cannot be resumed safely. Exclusive create: an existing marker is kept as it is.
    A failed run is never resumed, finished, selected or authorized; a restart uses a new run ID."""
    p = os.path.join(run_dir, FAILED_MARKER)
    body = json.dumps({"run_id": run_id, "status": "failed", "reason": reason, "checkpoint": checkpoint,
                       "marked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=2)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return p
    with os.fdopen(fd, "w") as f:
        f.write(body + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


# ----------------------------------------------------------------------------- resume
def _exclusive_write(path_base, data):
    """Write data to <path_base>.<k>.jsonl for the first free k; never overwrites. Returns the path."""
    k = 0
    while True:
        p = f"{path_base}.{k}.jsonl"
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            k += 1
            continue
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        return p


def _replace_bytes(path, data):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def check_logs_against_checkpoint(run_dir, stored):
    """Problems (empty = fine): the logs must start with exactly the bytes recorded in the checkpoint."""
    if not isinstance(stored, dict) or set(stored) != set(LOGS):
        return ["the checkpoint holds no log state (it was not written by this version of train.py)"]
    problems = []
    for name, f in LOGS.items():
        data, want = _read(os.path.join(run_dir, f)), stored[name]
        if len(data) < want["bytes"]:
            problems.append(f"{f} is shorter ({len(data)} bytes) than at the checkpoint ({want['bytes']} bytes)")
        elif _state(data[:want["bytes"]]) != want:
            problems.append(f"{f}: the part written before the checkpoint was modified")
    return problems


def restore_logs_to_checkpoint(run_dir, stored, start):
    """After check_logs_against_checkpoint: cut both logs back to exactly the bytes the checkpoint
    covers, moving every later byte to a new side file first (nothing is deleted, nothing is kept
    unprotected). Returns the side files written."""
    sides = []
    for name, f in LOGS.items():
        p = os.path.join(run_dir, f)
        data = _read(p)
        head, tail = data[:stored[name]["bytes"]], data[stored[name]["bytes"]:]
        if tail:
            sides.append(_exclusive_write(os.path.join(run_dir, f"{f[:-len('.jsonl')]}.after_iter_{start}"), tail))
            _replace_bytes(p, head)
    return sides


# ----------------------------------------------------------------------------- evidence
def lr_factor_at(it, total, milestones_frac, gamma):
    """The Stage-2 LR factor applied at (0-based) iteration `it` (trainer.set_lr)."""
    f = 1.0
    for frac in milestones_frac:
        if it >= int(round(frac * total)):
            f *= gamma
    return f


def evidence_meta(cfg, identity, identity_sha, run_id, expected_val_images):
    """The metadata part of the evidence, from the run's config and identity (also rebuilt this way
    from final.pt when a finished run is verified)."""
    run = identity["run"]
    t, o, L = cfg["train"], cfg["optim"], cfg["loss"]
    return {"run_id": run_id, "mode": run["mode"], "stage": run["stage"], "arm": run["arm"],
            "recovery": run["recovery"], "total_iters": run["total_iters"],
            "limit_images": run["limit_images"],
            "lambda_f": L["lambda_f"], "lambda_fft": L["lambda_fft"],
            "spectral_ramp_iters": L["spectral_ramp_iters"],
            "lr": {"g": o["lr_g"], "ds": o["lr_ds"], "df": o["lr_df"]},
            "lr_milestones_frac": list(t["lr_milestones_frac"]), "lr_gamma": t["lr_gamma"],
            "log_every": t["log_every"], "val_every": t["val_every"],
            "expected_val_images": expected_val_images,
            "p7_window_iters": cfg.get("pilot", {}).get("collapse", {}).get("window_iters"),
            "run_identity_sha256": identity_sha, "config_sha256": identity["config_sha256"],
            "snapshot_sha256": identity["snapshot_sha256"]}


def expected_validations(total, val_every):
    if not val_every:
        return []
    return sorted({k * val_every for k in range(1, total // val_every + 1)} | {total})


def _check_train(entries, meta):
    total = meta["total_iters"]
    pos = 0
    for i, e in enumerate(entries, 1):
        n, s = e.get("n_iters"), e.get("stage_iter")
        if not isinstance(n, int) or not isinstance(s, int) or n < 1:
            raise EvidenceError(f"train_log line {i}: no valid n_iters / stage_iter")
        if s - n != pos:
            raise EvidenceError(f"train_log line {i}: covers iterations {s - n + 1}..{s}, expected to start "
                                f"at {pos + 1} (a gap, an overlap or a duplicate)")
        if meta["stage"] == 2:
            want = lr_factor_at(s - 1, total, meta["lr_milestones_frac"], meta["lr_gamma"])
            if e.get("lr_factor") != want:
                raise EvidenceError(f"train_log line {i}: lr_factor {e.get('lr_factor')!r} != schedule {want!r}")
        pos = s
    if pos != total:
        raise EvidenceError(f"train_log covers iterations 1..{pos}, not 1..{total}")


def _check_val(entries, meta):
    want = expected_validations(meta["total_iters"], meta["val_every"])
    got = [e.get("stage_iter") for e in entries]
    if got != want:
        raise EvidenceError(f"val_log holds validations at {got}, expected exactly {want}")
    for e in entries:
        if not (e.get("complete") is True and e.get("num_images") == meta["expected_val_images"]
                and e.get("expected_images") == meta["expected_val_images"]):
            raise EvidenceError(f"validation at {e.get('stage_iter')} is not complete with "
                                f"{meta['expected_val_images']} images")
        for k in ("lpips", "rse_hf"):
            if not isinstance(e.get(k), (int, float)) or not math.isfinite(e[k]):
                raise EvidenceError(f"validation at {e.get('stage_iter')}: {k} missing or not finite")
    return {str(e["stage_iter"]): e for e in entries}


def p7_measurements(entries, meta):
    """Exact means over the last window_iters iterations (dual arm), from the window sums."""
    total, window = meta["total_iters"], meta["p7_window_iters"]
    if meta["arm"] != "dual":
        return None
    n_win = min(window or total, total)
    first = total - n_win            # iterations first+1 .. total
    win = [e for e in entries if e["stage_iter"] > first]
    out = {"window_iters": window, "first_iter": first + 1, "last_iter": total}
    if not win or win[0]["stage_iter"] - win[0]["n_iters"] != first:
        return {**out, "complete": False, "reason": f"no log window starts at iteration {first + 1}"}
    n = sum(e["n_iters"] for e in win)
    sums = {}
    for k in P7_KEYS:
        parts = [e.get("sums", {}).get(k) for e in win]
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in parts):
            raise EvidenceError(f"train_log: {k} window sums missing or not finite in the P7 window")
        sums[k] = math.fsum(parts)
    real, fake = sums["d_f/real_logit"] / n, sums["d_f/fake_logit"] / n
    return {**out, "complete": n == window, "n_iters": n, "d_f_loss_mean": sums["d_f/loss"] / n,
            "real_logit_mean": real, "fake_logit_mean": fake, "logit_gap_mean": real - fake}


def build_evidence(run_dir, meta):
    """The evidence of a finished run, from its two log files (raises EvidenceError on any defect)."""
    logs, parsed = {}, {}
    for name, f in LOGS.items():
        data = _read(os.path.join(run_dir, f))
        parsed[name] = parse_jsonl(data, f)
        logs[name] = {**_state(data), "entries": len(parsed[name])}
    _check_train(parsed["train_log"], meta)
    validations = _check_val(parsed["val_log"], meta)
    return {"evidence_version": EVIDENCE_VERSION, **meta, "logs": logs,
            "validations": validations, "p7": p7_measurements(parsed["train_log"], meta)}


# ----------------------------------------------------------------------------- finished runs
def verify_completed_run(rec):
    """End-to-end check of a finished run from its completed-run record. Reads only.
    Returns (problems, info): problems empty = verified; info holds the loaded evidence."""
    from pilot.identity import identity_sha256, result_config, sha256_file, sha256_json
    from pilot.records import KEY_FIELDS
    from utils.checkpoint import CheckpointLoadError, load_checkpoint

    problems = [f"record has no {k}" for k in KEY_FIELDS + ("run_dir", "evidence", "final_pt_bytes")
                if k not in rec]
    if problems:
        return problems, {}
    run_dir, ev = rec["run_dir"], rec["evidence"]
    try:
        if evidence_sha256(ev) != rec["evidence_sha256"]:
            problems.append("record evidence does not hash to its evidence_sha256")
    except EvidenceError as e:
        problems.append(f"record evidence: {e}")
    if failed_marker(run_dir) is not None:
        problems.append(f"{run_dir} is marked failed: {failed_marker(run_dir).get('reason')}")
    final_pt, fj_path = os.path.join(run_dir, "final.pt"), os.path.join(run_dir, "final.json")
    if not os.path.isfile(final_pt):
        return problems + [f"{final_pt} is not available"], {}
    size, sha = os.path.getsize(final_pt), sha256_file(final_pt)
    if (size, sha) != (rec["final_pt_bytes"], rec["final_pt_sha256"]):
        return problems + [f"final.pt ({size} bytes, {sha[:12]}...) != record ({rec['final_pt_bytes']} "
                           f"bytes, {str(rec['final_pt_sha256'])[:12]}...)"], {}
    try:
        with open(fj_path) as f:
            fj = json.load(f)
    except (OSError, ValueError) as e:
        fj = {}
        problems.append(f"final.json unreadable ({e})")
    for k_fj, k_rec in (("sha256", "final_pt_sha256"), ("run_id", "run_id"),
                        ("run_identity_sha256", "run_identity_sha256"), ("evidence_sha256", "evidence_sha256")):
        if fj.get(k_fj) != rec[k_rec]:
            problems.append(f"final.json {k_fj} != record {k_rec}")
    try:
        state = load_checkpoint(final_pt)
    except CheckpointLoadError as e:
        return problems + [str(e)], {}
    ident, cfg = state.get("run_identity") or {}, (state.get("trainer") or {}).get("config") or {}
    if state.get("evidence") != ev:
        problems.append("evidence in final.pt != record evidence")
    if state.get("stage_iter") != rec["total_iters"]:
        problems.append(f"final.pt stage_iter {state.get('stage_iter')} != total_iters {rec['total_iters']}")
    try:
        if identity_sha256(ident) != rec["run_identity_sha256"]:
            problems.append("identity in final.pt != record run_identity_sha256")
        if sha256_json(result_config(cfg)) != ident.get("config_sha256"):
            problems.append("config in final.pt does not hash to the identity's config_sha256")
        run = ident["run"]
        for k in ("mode", "stage", "arm", "total_iters"):
            if run.get(k) != rec[k]:
                problems.append(f"identity run.{k} {run.get(k)!r} != record {rec[k]!r}")
        n_val = len(ident["data"]["val_files"])
        lim = cfg["train"].get("val_limit")
        meta = evidence_meta(cfg, ident, rec["run_identity_sha256"], rec["run_id"], min(n_val, lim) if lim else n_val)
    except (KeyError, TypeError) as e:
        return problems + [f"final.pt identity / config incomplete ({e!r})"], {}
    try:
        rebuilt = build_evidence(run_dir, meta)
    except EvidenceError as e:
        return problems + [f"logs: {e}"], {}
    if rebuilt != ev:
        diff = sorted(k for k in set(rebuilt) | set(ev) if rebuilt.get(k) != ev.get(k))
        problems.append(f"evidence rebuilt from the current logs and final.pt differs in: {', '.join(diff)}")
    return problems, {"evidence": ev, "identity": ident, "config": cfg}


# ----------------------------------------------------------------------------- evidence anchor (git)
EVIDENCE_BRANCH = "phase5-pilot-evidence"
RUN_FILES = ("final.json", "train_log.jsonl", "val_log.jsonl")


class AnchorError(RuntimeError):
    pass


def _git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if check and r.returncode != 0:
        raise AnchorError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()}")
    return r


def anchor_tip(repo, branch=EVIDENCE_BRANCH):
    """Commit of the evidence branch, or None if it does not exist."""
    r = _git(repo, "rev-parse", "--verify", "-q", f"refs/heads/{branch}^{{commit}}", check=False)
    return r.stdout.decode().strip() if r.returncode == 0 else None


def anchored_bytes(repo, tip, path):
    """Bytes of `path` in commit `tip` of the evidence branch, or None if it is not there."""
    r = _git(repo, "cat-file", "blob", f"{tip}:{path}", check=False)
    return r.stdout if r.returncode == 0 else None


def verify_anchor_history(repo, branch=EVIDENCE_BRANCH):
    """Problems (empty = fine): the branch has one root, is linear, every commit only ADDS files, and
    no checkpoint (*.pt) was ever added."""
    tip = anchor_tip(repo, branch)
    if tip is None:
        return [f"evidence branch {branch!r} does not exist"]
    problems, roots = [], 0
    for line in _git(repo, "rev-list", "--parents", tip).stdout.decode().split("\n"):
        if not line.strip():
            continue
        commit, *parents = line.split()
        if len(parents) > 1:
            problems.append(f"{commit[:12]} is a merge commit")
            continue
        if not parents:
            roots += 1
            out = _git(repo, "ls-tree", "-r", "--name-only", commit).stdout.decode().split("\n")
            changes = [("A", p) for p in out if p]
        else:
            out = _git(repo, "diff-tree", "-r", "--no-renames", "--name-status", parents[0], commit).stdout.decode()
            changes = [tuple(ln.split("\t", 1)) for ln in out.split("\n") if ln.strip()]
        for status, path in changes:
            if status != "A":
                problems.append(f"{commit[:12]} changes an anchored file ({status} {path}): not append-only")
            if path.endswith(".pt"):
                problems.append(f"{commit[:12]} adds a checkpoint ({path}); checkpoints are never anchored")
    if roots != 1:
        problems.append(f"evidence branch has {roots} root commits (expected exactly 1)")
    return problems


def check_against_anchor(repo, tip, files):
    """Problems (empty = fine): every {branch path: local path} is byte-identical to its anchored copy."""
    problems = []
    for bpath, local in sorted(files.items()):
        want = anchored_bytes(repo, tip, bpath)
        if want is None:
            problems.append(f"{bpath} is not anchored at {tip[:12]}")
        elif _read(local) != want or not os.path.exists(local):
            problems.append(f"{local} differs from its anchored copy {bpath} at {tip[:12]}")
    return problems


def run_anchor_files(rec, records_dir):
    """{branch path: local path} of the evidence of one completed run."""
    from pilot.records import record_path
    rid = rec["run_id"]
    files = {f"runs/{rid}/record.json": record_path(records_dir, rid)}
    files.update({f"runs/{rid}/{f}": os.path.join(rec["run_dir"], f) for f in RUN_FILES})
    return files


def run_manifest(rec, files):
    return {"kind": "run", "run_id": rec["run_id"], "source_commit": rec.get("git_commit"),
            "files": {b: _state(_read(p)) for b, p in sorted(files.items())},
            "evidence_sha256": rec.get("evidence_sha256"), "final_pt_sha256": rec.get("final_pt_sha256"),
            "final_pt_bytes": rec.get("final_pt_bytes"), "run_identity_sha256": rec.get("run_identity_sha256")}


def _ensure_worktree(repo, worktree, branch, tip):
    """The evidence branch checked out (clean, at its tip) in its own worktree, outside the repository."""
    worktree = os.path.abspath(worktree)
    top = _git(repo, "rev-parse", "--show-toplevel").stdout.decode().strip()
    if os.path.commonpath([os.path.realpath(worktree), os.path.realpath(top)]) == os.path.realpath(top):
        raise AnchorError(f"the evidence worktree {worktree} must be outside the repository {top}")
    if not os.path.exists(worktree):
        if tip is None:
            _git(repo, "worktree", "add", "-q", "--orphan", "-b", branch, worktree)
        else:
            _git(repo, "worktree", "add", "-q", worktree, branch)
    head = _git(worktree, "symbolic-ref", "-q", "HEAD", check=False).stdout.decode().strip()
    if head != f"refs/heads/{branch}":
        raise AnchorError(f"{worktree} is not a worktree of {branch!r} (HEAD {head or 'detached'})")
    if _git(worktree, "status", "--porcelain").stdout.strip():
        raise AnchorError(f"the evidence worktree {worktree} has uncommitted changes; nothing was anchored")
    wt_tip = anchor_tip(worktree, branch)
    if wt_tip != tip:
        raise AnchorError(f"the evidence worktree is at {wt_tip}, the branch at {tip}")
    return worktree


def anchor_files(repo, worktree, files, message, branch=EVIDENCE_BRANCH):
    """Append {branch path: bytes} to the evidence branch in one commit. Files already anchored with the
    same bytes are skipped; with other bytes the whole call is refused (nothing is written).
    Returns (commit, added paths); commit is the unchanged tip when nothing was new."""
    tip = anchor_tip(repo, branch)
    if tip is not None:
        bad = verify_anchor_history(repo, branch)
        if bad:
            raise AnchorError("the evidence branch is not append-only; nothing was anchored:\n  " + "\n  ".join(bad))
    new, conflicts = {}, []
    for bpath, data in sorted(files.items()):
        if bpath.endswith(".pt") or bpath.startswith("/") or ".." in bpath.split("/"):
            raise AnchorError(f"{bpath}: not an evidence path (checkpoints are never anchored)")
        old = anchored_bytes(repo, tip, bpath) if tip else None
        if old is None:
            new[bpath] = data
        elif old != data:
            conflicts.append(bpath)
    if conflicts:
        raise AnchorError("already anchored with different content (duplicate / conflicting evidence); nothing "
                          "was anchored: " + ", ".join(conflicts))
    if not new:
        return tip, []
    wt = _ensure_worktree(repo, worktree, branch, tip)
    for bpath, data in new.items():
        dest = os.path.join(wt, *bpath.split("/"))
        if os.path.exists(dest):
            raise AnchorError(f"{dest} exists in the worktree but not on the branch; nothing was committed")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "xb") as f:
            f.write(data)
    _git(wt, "add", "--", *new)
    staged = [ln for ln in _git(wt, "diff", "--cached", "--name-status", "--no-renames").stdout.decode().split("\n") if ln]
    if sorted(staged) != sorted(f"A\t{p}" for p in new):
        _git(wt, "reset", "-q")
        raise AnchorError(f"unexpected staged changes {staged}; nothing was committed")
    body = message + "\n\n" + "\n".join(f"{hashlib.sha256(d).hexdigest()}  {len(d):>10}  {p}"
                                         for p, d in sorted(new.items()))
    _git(wt, "commit", "-q", "--no-verify", "-m", body)
    commit = anchor_tip(repo, branch)
    bad = verify_anchor_history(repo, branch)
    if bad:
        raise AnchorError(f"evidence branch check failed after commit {commit}: " + "; ".join(bad))
    return commit, sorted(new)


def anchor_run(repo, worktree, rec, records_dir, branch=EVIDENCE_BRANCH):
    """Anchor the evidence of one verified completed run. Returns (commit, added paths)."""
    problems, _ = verify_completed_run(rec)
    if problems:
        raise AnchorError(f"run {rec.get('run_id')!r} does not verify; nothing was anchored:\n  " + "\n  ".join(problems))
    files = run_anchor_files(rec, records_dir)
    payload = {b: _read(p) for b, p in files.items()}
    payload[f"runs/{rec['run_id']}/ANCHOR.json"] = canonical(run_manifest(rec, files)) + b"\n"
    return anchor_files(repo, worktree, payload,
                        f"evidence: run {rec['run_id']}\n\nsource commit: {rec.get('git_commit')}\n"
                        f"evidence_sha256: {rec.get('evidence_sha256')}\n"
                        f"final.pt (not anchored): {rec.get('final_pt_sha256')} {rec.get('final_pt_bytes')} bytes",
                        branch)


def anchor_decision(repo, worktree, path, branch=EVIDENCE_BRANCH):
    """Anchor one selection decision file (its name must be the SHA-256 of its bytes)."""
    data = _read(path)
    name = os.path.basename(path)
    if not data or name != hashlib.sha256(data).hexdigest() + ".json":
        raise AnchorError(f"{path} is not a content-hash named decision; nothing was anchored")
    src = json.loads(data).get("source", {}).get("git_commit")
    return anchor_files(repo, worktree, {f"decisions/{name}": data},
                        f"evidence: decision {name[:-5]}\n\nsource commit: {src}", branch)
