"""Phase 5: the pilot λ selection (D22: P4-P7), computed only from verified, anchored evidence.

    decision, path = decide(source=records.git_state())        # writes results/phase5/pilot_decisions/

Inputs (nothing else is read)
-----------------------------
- every completed-run record in the OFFICIAL pilot records folder (records.OFFICIAL_DIRS["pilot"]);
- each run's final.pt, final.json and logs (through evidence.verify_completed_run);
- the evidence branch (evidence.EVIDENCE_BRANCH) of the repository: its tip must hold a byte-identical
  copy of every record, final.json and log used, and its history must be append-only;
- the source revision the decision is computed with (git commit, tracked files unmodified).

Verification (FAIL-CLOSED: any problem refuses the WHOLE decision; no run is silently dropped)
-------------------------------------------------------------------------------------------
per record   readable, named <run_id>.json; verify_completed_run (final.pt hash and size, final.json,
             restricted load, identity, config hash, logs rebuilt into the evidence, not failed);
             mode pilot; 200 training images; config approved for its arm (pilot/config.validate_run_config,
             recovery lr_df for a recovery run, λ from the grid or the predefined widening values);
             Stage 1: 2,000 iterations, validation at 2,000; Stage 2: 4,000 iterations, complete 100-image
             validations at exactly 2,000 and 4,000; dual: complete P7 window = iterations 3,001..4,000
cross-run    exactly one Stage-1 run; every Stage-2 run started from its final.pt and has its identity
             except the parts that differ by construction (snapshot.IDENTITY_MAY_DIFFER): same code,
             software, data, preprocessing, models, mode; one source commit for all runs, with no
             modified tracked files, equal to the decision's source revision; no two runs with the same
             (arm, λ, recovery); a recovery run only for a dual run that collapsed (P7); widening runs only
             with predefined values, in step order, at most pilot.max_extra_runs_per_arm per arm
anchor       evidence branch exists, append-only, and holds every input file byte for byte

Rules (only when everything verifies; all comparisons on the full-precision logged values)
-----------------------------------------------------------------------------------------
P4  the iteration-4,000 validation (100 DIV2K val images) of each run
P7  (dual) collapsed = mean d_f/loss over iterations 3,001..4,000 < 0.05 AND mean(real - fake logit) > 4
    AND (RSE_HF(4,000) > RSE_HF(2,000) OR LPIPS(4,000) > LPIPS(2,000)). A collapsed run is kept, never a
    candidate; its λ_f is represented by its recovery run (lr_df 2.5e-5) if that did not collapse, and
    excluded if it did. A collapsed run without a recovery run = recovery PENDING: that arm is NOT FINAL
    and gets no widening authorization. Recovery runs never count as widening runs.
P5  candidates qualify if LPIPS <= LPIPS(baseline) + 0.005 (inclusive); the qualifying candidate with the
    lowest RSE_HF; if none qualifies, the lowest LPIPS (fallback); exact ties -> the smaller λ
P6  edge = the smallest / largest λ among ALL completed, verified runs of that arm (collapsed ones
    included). If the selected λ (normal or fallback) is at an edge, the next predefined value beyond it
    in that direction is authorized (arm, λ, step) and the arm is NOT FINAL; if no predefined value is
    left or the arm already has the maximum number of extra runs, widening is refused (logged) and the
    arm is FINAL.
An arm with a missing grid run is NOT FINAL. The decision is FINAL only when both arms are FINAL.

Decision record
---------------
Canonical JSON (sorted keys, no timestamps), file name = SHA-256 of its bytes, in DECISIONS_DIR; created
exclusively and never overwritten (an identical decision is accepted as already written). It names every
input (record / evidence / checkpoint / identity hashes), the source revision, the evidence branch tip, the
rules and values used, per-arm results, authorizations, pending recoveries, deviations and every problem.
The same inputs always give the same decision file.
"""
import hashlib
import json
import os

from pilot import evidence, records
from pilot.config import APPROVED, ARM_LAMBDA_KEY, PilotConfigError, same, validate_run_config
from pilot.identity import compare
from pilot.snapshot import IDENTITY_MAY_DIFFER

DECISION_VERSION = 1
DECISIONS_DIR = os.path.join(records.REPO, "results", "phase5", "pilot_decisions")
SPECTRAL_ARMS = ("dual", "spectral_loss")
VAL_IMAGES = 100          # all DIV2K val images (P4)


class SelectionError(RuntimeError):
    pass


def rules():
    """The approved values the decision uses (all from pilot/config.APPROVED)."""
    return {"stage1_iters": APPROVED["pilot.stage1_iters"], "stage2_iters": APPROVED["pilot.stage2_iters"],
            "num_images": APPROVED["pilot.num_images"], "val_images": VAL_IMAGES,
            "lpips_margin": APPROVED["pilot.lpips_margin"],
            "max_extra_runs_per_arm": APPROVED["pilot.max_extra_runs_per_arm"],
            "collapse": {"window_iters": APPROVED["pilot.collapse.window_iters"],
                         "max_df_loss": APPROVED["pilot.collapse.max_df_loss"],
                         "min_logit_gap": APPROVED["pilot.collapse.min_logit_gap"]},
            "recovery_lr_df": APPROVED["pilot.recovery_lr_df"],
            "grid": {a: APPROVED[f"pilot.{k}_grid"] for a, k in ARM_LAMBDA_KEY.items()},
            "widen": {a: {"below": APPROVED[f"pilot.widen.{k}.below"], "above": APPROVED[f"pilot.widen.{k}.above"]}
                      for a, k in ARM_LAMBDA_KEY.items()},
            "text": {"P5": "qualify: LPIPS(4000) <= LPIPS_baseline(4000) + lpips_margin; select the lowest "
                           "RSE_HF(4000); fallback if none qualifies: the lowest LPIPS(4000); ties: smaller λ",
                     "P6": "edge = smallest / largest λ of all completed verified runs of the arm (collapsed "
                           "included); widen with the next predefined value, at most max_extra_runs_per_arm",
                     "P7": "collapsed = mean d_f/loss < max_df_loss AND mean logit gap > min_logit_gap over the "
                           "last window_iters AND (RSE_HF or LPIPS at 4000 > at 2000)"}}


def _in(x, values):
    return any(same(x, v) for v in values)


def lam_of(ev):
    return ev[ARM_LAMBDA_KEY[ev["arm"]]] if ev["arm"] in ARM_LAMBDA_KEY else None


def kind_of(ev):
    if ev["stage"] == 1:
        return "stage1"
    if ev["recovery"]:
        return "recovery"
    if ev["arm"] in ARM_LAMBDA_KEY and not _in(lam_of(ev), rules()["grid"][ev["arm"]]):
        return "widening"
    return "normal"


# ----------------------------------------------------------------------------- verification
def load_records(records_dir):
    """[(record path, record, file bytes)], problems. Unreadable records and unknown files are problems."""
    out, problems = [], []
    if not os.path.isdir(records_dir):
        return out, [f"official pilot records folder {records_dir} does not exist"]
    for name in sorted(os.listdir(records_dir)):
        p = os.path.join(records_dir, name)
        if name.endswith(".tmp") and ".json." in name:
            continue                              # a temp file of a killed writer (pilot/records.py)
        if not name.endswith(".json") or not os.path.isfile(p):
            problems.append(f"{p}: not a completed-run record")
            continue
        with open(p, "rb") as f:
            data = f.read()
        try:
            rec = json.loads(data)
        except ValueError as e:
            problems.append(f"{p}: unreadable ({e})")
            continue
        if not isinstance(rec, dict) or rec.get("run_id") != name[:-len(".json")]:
            problems.append(f"{p}: run_id {rec.get('run_id') if isinstance(rec, dict) else None!r} != file name")
            continue
        out.append((p, rec, data))
    return out, problems


def _pilot_checks(rec, info):
    """Pilot-specific requirements of one verified run (problems list)."""
    R, ev, p = rules(), info["evidence"], []
    rid = rec["run_id"]

    def want(ok, msg):
        if not ok:
            p.append(f"{rid}: {msg}")
    want(rec.get("mode") == "pilot" and ev["mode"] == "pilot", f"mode {rec.get('mode')!r}, not pilot")
    want(ev["limit_images"] == R["num_images"], f"{ev['limit_images']} training images, not {R['num_images']}")
    want(ev["expected_val_images"] == R["val_images"], f"{ev['expected_val_images']} validation images, not {R['val_images']}")
    if ev["stage"] == 1:
        want(ev["arm"] == "baseline" and ev["recovery"] is False, "Stage 1 must be baseline, not a recovery run")
        want(ev["total_iters"] == R["stage1_iters"], f"Stage 1 has {ev['total_iters']} iterations, not {R['stage1_iters']}")
        want(list(ev["validations"]) == [str(R["stage1_iters"])], f"Stage-1 validations {list(ev['validations'])}")
    else:
        T = R["stage2_iters"]
        want(ev["total_iters"] == T, f"{ev['total_iters']} Stage-2 iterations, not {T}")
        want(list(ev["validations"]) == [str(T // 2), str(T)],
             f"validations at {list(ev['validations'])}, need exactly {T // 2} and {T}")
        for v in ev["validations"].values():
            want(v.get("complete") is True and v.get("num_images") == R["val_images"],
                 f"validation at {v.get('stage_iter')} is not complete with {R['val_images']} images")
        if ev["arm"] == "dual":
            w, p7 = R["collapse"]["window_iters"], ev["p7"] or {}
            want(p7.get("complete") is True and p7.get("n_iters") == w and p7.get("window_iters") == w
                 and p7.get("first_iter") == T - w + 1 and p7.get("last_iter") == T,
                 f"P7 window incomplete ({ {k: p7.get(k) for k in ('complete', 'n_iters', 'first_iter', 'last_iter')} })")
        if ev["recovery"] and ev["arm"] != "dual":
            p.append(f"{rid}: a recovery run exists only for the dual arm")
    arm = ev["arm"]
    allowed = None if arm not in ARM_LAMBDA_KEY else \
        R["grid"][arm] + R["widen"][arm]["below"] + R["widen"][arm]["above"]
    try:
        validate_run_config(info["config"], "pilot", arm, recovery=ev["recovery"], allowed=allowed)
    except PilotConfigError as e:
        p.append(f"{rid}: {e}")
    return p


def verify_inputs(records_dir, repo, branch, source):
    """(runs, tip, problems). runs: [{"rec", "info", "data", "path", "kind", "lambda"}]."""
    loaded, problems = load_records(records_dir)
    runs = []
    for path, rec, data in loaded:
        bad, info = evidence.verify_completed_run(rec)
        if bad:
            problems += [f"{rec['run_id']}: {b}" for b in bad]
            continue
        bad = _pilot_checks(rec, info)
        problems += bad
        if not bad:
            ev = info["evidence"]
            runs.append({"rec": rec, "info": info, "data": data, "path": path, "kind": kind_of(ev),
                         "lambda": lam_of(ev) if ev["stage"] == 2 else None})
    # ---- cross-run consistency
    s1 = [r for r in runs if r["kind"] == "stage1"]
    s2 = [r for r in runs if r["kind"] != "stage1"]
    if len(s1) != 1:
        problems.append(f"{len(s1)} verified pilot Stage-1 runs (exactly 1 required)")
    else:
        s1rec, s1id = s1[0]["rec"], s1[0]["info"]["identity"]
        for r in s2:
            rid = r["rec"]["run_id"]
            if r["info"]["evidence"]["snapshot_sha256"] != s1rec["final_pt_sha256"]:
                problems.append(f"{rid}: Stage-1 snapshot {str(r['info']['evidence']['snapshot_sha256'])[:12]}... "
                                f"is not the pilot Stage-1 final.pt {s1rec['final_pt_sha256'][:12]}...")
            diff = [d for d in compare(s1id, r["info"]["identity"]) if d not in IDENTITY_MAY_DIFFER]
            if diff:
                problems.append(f"{rid}: identity differs from the Stage-1 run in " + ", ".join(diff[:20]))
    commits = {(r["rec"].get("git_commit"), r["rec"].get("git_tracked_files_modified")) for r in runs}
    for c, modified in sorted(commits, key=str):
        if not c or modified is not False:
            problems.append(f"a run was made from source commit {c!r} with modified tracked files = {modified!r}")
    if len({c for c, _ in commits}) > 1:
        problems.append(f"runs come from different source commits: {sorted(str(c) for c, _ in commits)}")
    if not source.get("git_commit") or source.get("git_tracked_files_modified") is not False:
        problems.append(f"the decision's source revision {source} is not a clean commit")
    elif commits and {c for c, _ in commits} != {source["git_commit"]}:
        problems.append(f"the decision's source commit {source['git_commit']} is not the runs' commit")
    seen = {}
    for r in s2:          # one run per (arm, λ, recovery); baseline has no λ
        ev = r["info"]["evidence"]
        key = (ev["arm"], None if r["lambda"] is None else float(r["lambda"]), bool(ev["recovery"]))
        if key in seen:
            problems.append(f"duplicate / conflicting runs for arm {key[0]} λ {key[1]} recovery {key[2]}: "
                            f"{seen[key]} and {r['rec']['run_id']}")
        else:
            seen[key] = r["rec"]["run_id"]
    R = rules()
    for arm in SPECTRAL_ARMS:
        wid = [r["lambda"] for r in s2 if r["info"]["evidence"]["arm"] == arm and r["kind"] == "widening"]
        if len({str(x) for x in wid}) > R["max_extra_runs_per_arm"]:
            problems.append(f"{arm}: {len(wid)} widening runs (maximum {R['max_extra_runs_per_arm']})")
        for direction, values in R["widen"][arm].items():
            for i, v in enumerate(values[1:], 1):
                if _in(v, wid) and not _in(values[i - 1], wid):
                    problems.append(f"{arm}: widening value {v} ({direction}, step {i + 1}) without step {i} ({values[i - 1]})")
    for r in s2:
        if r["kind"] == "recovery":
            orig = [o for o in s2 if o["kind"] in ("normal", "widening") and o["info"]["evidence"]["arm"] == "dual"
                    and same(o["lambda"], r["lambda"])]
            if not orig or not collapse(orig[0]["info"]["evidence"])["collapsed"]:
                problems.append(f"{r['rec']['run_id']}: recovery run without a collapsed original dual run of "
                                f"λ_f {r['lambda']}")
    # ---- anchor
    tip = evidence.anchor_tip(repo, branch)
    if tip is None:
        problems.append(f"evidence branch {branch!r} does not exist: the inputs are not anchored")
    else:
        problems += evidence.verify_anchor_history(repo, branch)
        for r in runs:
            problems += evidence.check_against_anchor(repo, tip, evidence.run_anchor_files(r["rec"], records_dir))
    return runs, tip, problems


# ----------------------------------------------------------------------------- rules
def collapse(ev):
    """P7 for one dual run (full-precision comparisons)."""
    C, p7, v2, v4 = rules()["collapse"], ev["p7"], ev["validations"]["2000"], ev["validations"]["4000"]
    low_loss = p7["d_f_loss_mean"] < C["max_df_loss"]
    big_gap = p7["logit_gap_mean"] > C["min_logit_gap"]
    worse = v4["rse_hf"] > v2["rse_hf"] or v4["lpips"] > v2["lpips"]
    return {"collapsed": bool(low_loss and big_gap and worse), "d_f_loss_mean": p7["d_f_loss_mean"],
            "logit_gap_mean": p7["logit_gap_mean"], "d_f_loss_below_max": low_loss,
            "logit_gap_above_min": big_gap, "val_worse_at_final": worse,
            "rse_hf_2000": v2["rse_hf"], "rse_hf_4000": v4["rse_hf"], "lpips_2000": v2["lpips"], "lpips_4000": v4["lpips"]}


def select_arm(arm, runs, base_lpips):
    R = rules()
    grid, widen, margin = R["grid"][arm], R["widen"][arm], R["lpips_margin"]
    primary = {r["lambda"]: r for r in runs if r["kind"] in ("normal", "widening")}
    recov = {r["lambda"]: r for r in runs if r["kind"] == "recovery"}
    out = {"arm": arm, "status": "NOT FINAL", "selected_lambda": None, "selected_run_id": None, "rule": None,
           "rows": [], "pending_recovery": [], "widening": None, "deviations": [], "reasons": []}
    missing = [x for x in grid if not _in(x, list(primary))]
    cands = []
    for lam in sorted(primary):
        r = primary[lam]
        ev = r["info"]["evidence"]
        row = {"lambda": lam, "run_id": r["rec"]["run_id"], "kind": r["kind"],
               "lpips_4000": ev["validations"]["4000"]["lpips"], "rse_hf_4000": ev["validations"]["4000"]["rse_hf"]}
        cand = r
        if arm == "dual":
            row["collapse"] = collapse(ev)
            if row["collapse"]["collapsed"]:
                rc = recov.get(lam)
                if rc is None:
                    cand, row["status"] = None, "collapsed: recovery pending"
                    out["pending_recovery"].append({"original_run_id": r["rec"]["run_id"], "lambda_f": lam,
                                                    "original_final_pt_sha256": r["rec"]["final_pt_sha256"],
                                                    "reason": row["collapse"]})
                else:
                    rev = rc["info"]["evidence"]
                    row["recovery"] = {"run_id": rc["rec"]["run_id"], "collapse": collapse(rev),
                                       "lpips_4000": rev["validations"]["4000"]["lpips"],
                                       "rse_hf_4000": rev["validations"]["4000"]["rse_hf"]}
                    if row["recovery"]["collapse"]["collapsed"]:
                        cand, row["status"] = None, "excluded: original and recovery run collapsed"
                    else:
                        cand, row["status"] = rc, "represented by its recovery run"
        row.setdefault("status", "candidate")
        out["rows"].append(row)
        if cand is not None:
            cev = cand["info"]["evidence"]
            cands.append({"lambda": lam, "run_id": cand["rec"]["run_id"], "recovery": cev["recovery"],
                          "lpips": cev["validations"]["4000"]["lpips"], "rse_hf": cev["validations"]["4000"]["rse_hf"]})
    if missing:
        out["reasons"].append(f"grid runs missing for λ {missing}")
    if out["pending_recovery"]:
        out["reasons"].append("D_f collapse recovery pending for λ_f "
                              f"{[p['lambda_f'] for p in out['pending_recovery']]}: no selection, no widening")
    if missing or out["pending_recovery"]:
        return out
    if not cands:
        out["reasons"].append("no selectable λ (every λ excluded); owner decision required")
        return out
    threshold = base_lpips + margin
    qualifying = [c for c in cands if c["lpips"] <= threshold]
    for row in out["rows"]:
        c = next((c for c in cands if same(c["lambda"], row["lambda"])), None)
        row["qualifies"] = None if c is None else any(q is c for q in qualifying)
    if qualifying:
        sel = min(qualifying, key=lambda c: (c["rse_hf"], c["lambda"]))
        out["rule"] = "P5: lowest RSE_HF(4000) among runs with LPIPS(4000) <= baseline + margin"
    else:
        sel = min(cands, key=lambda c: (c["lpips"], c["lambda"]))
        out["rule"] = "P5 fallback: no run qualifies; lowest LPIPS(4000)"
    out.update(selected_lambda=sel["lambda"], selected_run_id=sel["run_id"], lpips_threshold=threshold)
    if sel["recovery"]:
        out["deviations"].append(f"{arm}: λ_f {sel['lambda']} selected from its D_f-collapse recovery run "
                                 f"{sel['run_id']} (optim.lr_df = {R['recovery_lr_df']}); record as a deviation "
                                 "before the final runs (P7)")
    tried = sorted(primary)                        # every completed, verified λ (collapsed included)
    extra = [x for x in tried if not _in(x, grid)]
    lam = sel["lambda"]
    direction = "below" if same(lam, tried[0]) else "above" if same(lam, tried[-1]) else None
    if direction is None:
        out["widening"] = {"authorized": False, "reason": "selected λ is not at an edge of the λ values tried"}
        out["status"] = "FINAL"
        return out
    values = widen[direction]
    beyond = [(i + 1, v) for i, v in enumerate(values)
              if not _in(v, tried) and (v < lam if direction == "below" else v > lam)]
    if not beyond:
        out["widening"] = {"authorized": False, "direction": direction,
                           "reason": f"selected λ {lam} is at the {direction} edge and no predefined value is left: "
                                     "stop (P6; logged)"}
        out["status"] = "FINAL"
    elif len(extra) >= R["max_extra_runs_per_arm"]:
        out["widening"] = {"authorized": False, "direction": direction,
                           "reason": f"selected λ {lam} is at the {direction} edge but the arm already has "
                                     f"{len(extra)} extra runs (maximum {R['max_extra_runs_per_arm']}): stop (P6; logged)"}
        out["status"] = "FINAL"
    else:
        step, value = beyond[0]
        out["widening"] = {"authorized": True, "arm": arm, "lambda": value, "step": step, "direction": direction,
                           "reason": f"selected λ {lam} ({'fallback' if 'fallback' in out['rule'] else 'P5'}) is at the "
                                     f"{direction} edge of the λ values tried {tried}"}
        out["reasons"].append(f"widening run λ {value} pending")
    return out


# ----------------------------------------------------------------------------- decision
def decision_bytes(decision):
    return evidence.canonical(decision) + b"\n"


def decision_sha256(decision):
    return hashlib.sha256(decision_bytes(decision)).hexdigest()


def write_decision(decision, decisions_dir=None):
    """Create <sha256>.json exclusively; an identical existing file is accepted, a different one is an error."""
    d = decisions_dir or DECISIONS_DIR
    data = decision_bytes(decision)
    name = hashlib.sha256(data).hexdigest() + ".json"
    path = os.path.join(d, name)
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    except FileExistsError:
        with open(path, "rb") as f:
            if f.read() != data:
                raise SelectionError(f"decision file {path} exists with other content (modified); it was NOT overwritten")
    finally:
        os.remove(tmp)
    return path


def verify_decision_file(path):
    with open(path, "rb") as f:
        data = f.read()
    return os.path.basename(path) == hashlib.sha256(data).hexdigest() + ".json"


def _input_entry(r, records_dir):
    rec, ev = r["rec"], r["info"]["evidence"]
    return {"run_id": rec["run_id"], "record_sha256": hashlib.sha256(r["data"]).hexdigest(),
            "stage": ev["stage"], "arm": ev["arm"], "lambda": r["lambda"], "kind": r["kind"],
            "evidence_sha256": rec["evidence_sha256"], "final_pt_sha256": rec["final_pt_sha256"],
            "final_pt_bytes": rec["final_pt_bytes"], "run_identity_sha256": rec["run_identity_sha256"],
            "snapshot_sha256": ev["snapshot_sha256"], "lr_df": ev["lr"]["df"],
            "anchored_files": sorted(evidence.run_anchor_files(rec, records_dir))}


def compute_decision(source, repo=None, branch=evidence.EVIDENCE_BRANCH):
    """The decision (a dict) from the official pilot records; nothing is written."""
    records_dir = records.OFFICIAL_DIRS["pilot"]
    repo = repo or records.REPO
    runs, tip, problems = verify_inputs(records_dir, repo, branch, source)
    dec = {"decision_version": DECISION_VERSION, "kind": "pilot_selection",
           "source": {"git_commit": source.get("git_commit"),
                      "git_tracked_files_modified": source.get("git_tracked_files_modified")},
           "evidence_branch": {"name": branch, "tip": tip}, "rules": rules(),
           "inputs": sorted((_input_entry(r, records_dir) for r in runs), key=lambda e: e["run_id"]),
           "problems": problems}
    if problems:
        dec.update(status="REFUSED", baseline=None, arms=None,
                   authorizations={"widening": [], "recovery_pending": []}, deviations=[])
        return dec
    s2 = [r for r in runs if r["kind"] != "stage1"]
    base = [r for r in s2 if r["info"]["evidence"]["arm"] == "baseline"]
    if not base:
        dec.update(status="NOT FINAL", baseline=None,
                   arms={a: {"arm": a, "status": "NOT FINAL", "reasons": ["pilot baseline run missing"]}
                         for a in SPECTRAL_ARMS},
                   authorizations={"widening": [], "recovery_pending": []}, deviations=[])
        return dec
    b = base[0]
    bv = b["info"]["evidence"]["validations"]["4000"]
    arms = {a: select_arm(a, [r for r in s2 if r["info"]["evidence"]["arm"] == a], bv["lpips"]) for a in SPECTRAL_ARMS}
    dec.update(baseline={"run_id": b["rec"]["run_id"], "lpips_4000": bv["lpips"], "rse_hf_4000": bv["rse_hf"],
                         "lpips_threshold": bv["lpips"] + rules()["lpips_margin"]},
               arms=arms,
               authorizations={"widening": [a["widening"] for a in arms.values()
                                            if a.get("widening") and a["widening"]["authorized"]],
                               "recovery_pending": [p for a in arms.values() for p in a["pending_recovery"]]},
               deviations=[d for a in arms.values() for d in a["deviations"]],
               status="FINAL" if all(a["status"] == "FINAL" for a in arms.values()) else "NOT FINAL")
    return dec


def decide(source, repo=None, branch=evidence.EVIDENCE_BRANCH, write=True):
    """Compute the decision and (write=True) store it immutably. Returns (decision, path or None)."""
    dec = compute_decision(source, repo, branch)
    return dec, (write_decision(dec) if write else None)
