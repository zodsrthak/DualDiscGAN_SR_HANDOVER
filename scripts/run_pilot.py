"""Phase 5 pilot driver (D22). Runs a FIXED list of train.py runs, one after another.

    python scripts/run_pilot.py --mode pilot --runs-root runs            # the 8 pilot runs
    python scripts/run_pilot.py --mode smoke --runs-root runs            # M8 GPU dry run (~20 iterations)
    python scripts/run_pilot.py --mode pilot --runs-root runs --add dual:0.001        # a widening run (P6)
    python scripts/run_pilot.py --mode pilot --runs-root runs --recovery 0.02         # a D_f-collapse rerun (P7)
    python scripts/run_pilot.py ... --dry-run                             # print the plan, run nothing

Pilot runs (all on DIV2K train 0001-0200, validation on DIV2K val only):
  pilot/s1                        Stage 1, G + D_s from the frozen init        (pilot.stage1_iters)
  pilot/s2_baseline               Stage 2 from pilot/s1/final.pt               (pilot.stage2_iters)
  pilot/s2_dual_lf<λ>             one per λ_f in pilot.lambda_f_grid
  pilot/s2_spectral_loss_lfft<λ>  one per λ_fft in pilot.lambda_fft_grid
Extra runs are only added by an explicit --add / --recovery (scripts/pilot_select.py prints them).

Restart-safe: a run whose final.pt matches final.json's SHA-256 is skipped; a run with checkpoints is
resumed (train.py refuses if anything in the run identity changed); a run that stopped before its
first checkpoint is MOVED aside (never deleted) and started again. Existing runs are never overwritten:
a recovery rerun always gets its own folder. Every invocation is appended to <root>/<mode>/driver_log.jsonl.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from utils.runinfo import load_config  # noqa: E402

ARM_LAMBDA_KEY = {"dual": "lambda_f", "spectral_loss": "lambda_fft"}
SHORT = {"lambda_f": "lf", "lambda_fft": "lfft"}


def fmt(x: float) -> str:
    """Float -> text that YAML reads back as the same float (always with a '.')."""
    s = repr(float(x))
    return s if ("." in s) else s.replace("e", ".0e")


def stage2_run(arm, lam=None, lr_df=None):
    name, sets = f"s2_{arm}", []
    if arm in ARM_LAMBDA_KEY:
        key = ARM_LAMBDA_KEY[arm]
        name += f"_{SHORT[key]}{fmt(lam)}"
        sets.append(f"loss.{key}={fmt(lam)}")
    if lr_df is not None:
        name += f"_recovery_lrdf{fmt(lr_df)}"
        sets.append(f"optim.lr_df={fmt(lr_df)}")
    return {"name": name, "stage": 2, "arm": arm, "lambda": lam, "lr_df": lr_df, "sets": sets}


def plan_runs(cfg, mode, add=(), recovery=()):
    p = cfg["pilot"]
    if mode == "smoke":
        sm = p["smoke"]
        common = [f"train.val_every={sm['stage1_iters']}", f"train.val_limit={sm['val_limit']}",
                  "train.ckpt_every=5", "train.log_every=5"]
        s1 = {"name": "s1", "stage": 1, "arm": "baseline", "iters": sm["stage1_iters"], "sets": list(common)}
        lam = cfg["loss"][ARM_LAMBDA_KEY[sm["arm"]]] if sm["arm"] in ARM_LAMBDA_KEY else None
        s2 = stage2_run(sm["arm"], lam)
        s2["iters"] = sm["stage2_iters"]
        s2["sets"] = [f"train.val_every={sm['stage2_iters']}", *common[1:], *s2["sets"]]
        return [s1, s2]
    runs = [{"name": "s1", "stage": 1, "arm": "baseline", "iters": p["stage1_iters"], "sets": []},
            stage2_run("baseline")]
    runs += [stage2_run("dual", x) for x in p["lambda_f_grid"]]
    runs += [stage2_run("spectral_loss", x) for x in p["lambda_fft_grid"]]
    for item in add:
        arm, lam = item.split(":")
        runs.append(stage2_run(arm, float(lam)))
    for lam in recovery:
        runs.append(stage2_run("dual", float(lam), p["recovery_lr_df"]))
    for r in runs:
        r.setdefault("iters", p["stage2_iters"])
    names = [r["name"] for r in runs]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate run in the plan: {names}")
    return runs


def check_extra_runs(cfg, add, recovery):
    """--add must be a predefined widening value, at most max_extra_runs_per_arm per arm;
    --recovery must name a grid or widening λ_f."""
    p = cfg["pilot"]
    per_arm = {}
    for item in add:
        arm, lam = item.split(":")
        key = ARM_LAMBDA_KEY.get(arm)
        if key is None:
            raise SystemExit(f"--add: arm must be dual or spectral_loss, got {arm}")
        allowed = p["widen"][key]["below"] + p["widen"][key]["above"]
        if float(lam) not in allowed:
            raise SystemExit(f"--add {item}: not a predefined widening value {allowed}")
        per_arm[arm] = per_arm.get(arm, 0) + 1
        if per_arm[arm] > p["max_extra_runs_per_arm"]:
            raise SystemExit(f"--add: more than {p['max_extra_runs_per_arm']} extra runs for {arm}")
    dual_lams = set(p["lambda_f_grid"]) | set(p["widen"]["lambda_f"]["below"]) | set(p["widen"]["lambda_f"]["above"])
    for lam in recovery:
        if float(lam) not in dual_lams:
            raise SystemExit(f"--recovery {lam}: no dual run with that λ_f")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_status(run_dir):
    fj, fp = os.path.join(run_dir, "final.json"), os.path.join(run_dir, "final.pt")
    if os.path.exists(fj) and os.path.exists(fp):
        if json.load(open(fj))["sha256"] == sha256(fp):
            return "done"
        raise SystemExit(f"{fp} does not match the SHA-256 in final.json: stop and inspect")
    ck = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(ck) and any(f.startswith("iter_") and f.endswith(".pt") for f in os.listdir(ck)):
        return "resume"
    if os.path.isdir(run_dir) and os.listdir(run_dir):
        return "incomplete_no_checkpoint"
    return "new"


def command(run, run_dir, s1_final, limit, config):
    cmd = [sys.executable, os.path.join(REPO, "train.py"), "--config", config, "--stage", str(run["stage"]),
           "--run-dir", run_dir, "--iters", str(run["iters"]), "--limit-images", str(limit)]
    if run["stage"] == 2:
        cmd += ["--arm", run["arm"], "--snapshot", s1_final]
    if run["sets"]:
        cmd += ["--set", *run["sets"]]
    return cmd


def code_commit(given):
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                             text=True).strip())
        return c, dirty
    except Exception:
        return given, None  # not a git checkout (Colab ZIP): the notebook verified the commit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "smoke"], required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--config", default=os.path.join(REPO, "configs/default.yaml"))
    ap.add_argument("--add", nargs="*", default=[], metavar="ARM:LAMBDA", help="widening run(s), P6")
    ap.add_argument("--recovery", nargs="*", default=[], type=float, metavar="LAMBDA_F",
                    help="D_f-collapse rerun(s) with pilot.recovery_lr_df, P7")
    ap.add_argument("--only", nargs="*", help="run only these run names (s1 is still required)")
    ap.add_argument("--code-commit", help="commit of the code when this is not a git checkout")
    ap.add_argument("--allow-dirty", action="store_true", help="tests only")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.mode == "smoke" and (a.add or a.recovery):
        raise SystemExit("--add / --recovery are pilot-mode options")
    check_extra_runs(cfg, a.add, a.recovery)
    commit, dirty = code_commit(a.code_commit)
    if not commit:
        raise SystemExit("unknown code commit: run from a git checkout or pass --code-commit")
    if dirty and not a.allow_dirty:
        raise SystemExit("tracked files have uncommitted changes: commit first (results must match a commit)")

    root = os.path.join(a.runs_root, a.mode)
    runs = plan_runs(cfg, a.mode, a.add, a.recovery)
    for r in runs:  # every override must load as a known key with the intended value
        c = load_config(a.config, r["sets"])
        if r.get("lambda") is not None:
            assert c["loss"][ARM_LAMBDA_KEY[r["arm"]]] == r["lambda"], r
        if r.get("lr_df") is not None:
            assert c["optim"]["lr_df"] == r["lr_df"], r
    if a.only:
        unknown = set(a.only) - {r["name"] for r in runs}
        if unknown:
            raise SystemExit(f"--only: unknown run names {sorted(unknown)}")
        runs = [r for r in runs if r["name"] == "s1" or r["name"] in a.only]
    limit = cfg["pilot"]["num_images"]
    s1_final = os.path.join(root, "s1", "final.pt")

    if not a.dry_run:
        os.makedirs(root, exist_ok=True)
    log_path = os.path.join(root, "driver_log.jsonl")

    def log(rec):
        rec = {"time_utc": datetime.now(timezone.utc).isoformat(), **rec}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    if not a.dry_run:
        log({"event": "start", "mode": a.mode, "commit": commit, "tracked_files_modified": dirty,
             "argv": sys.argv, "runs": [r["name"] for r in runs]})
    for r in runs:
        run_dir = os.path.join(root, r["name"])
        st = run_status(run_dir)
        cmd = command(r, run_dir, s1_final, limit, a.config)
        if st == "done":
            print(f"[skip  ] {r['name']}: finished (final.pt hash verified)")
            continue
        if st == "resume":
            cmd.append("--resume")
        print(f"[{st:6s}] {r['name']}: {' '.join(cmd)}", flush=True)
        if a.dry_run:
            continue
        if st == "incomplete_no_checkpoint":  # keep the partial run, start a clean one
            aside = f"{run_dir}.incomplete_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            os.replace(run_dir, aside)
            log({"event": "moved_incomplete_run", "run": r["name"], "to": aside})
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=REPO)
        log({"event": "run_end", "run": r["name"], "status_before": st, "exit_code": rc,
             "seconds": time.time() - t0, "command": cmd})
        if rc != 0:
            raise SystemExit(f"run {r['name']} failed with exit code {rc}; fix the cause and re-run this command "
                             "(finished runs are skipped, this one resumes)")
    if not a.dry_run:
        log({"event": "all_runs_finished", "runs": [r["name"] for r in runs]})
    print("all planned runs finished" if not a.dry_run else "dry run: nothing executed")


if __name__ == "__main__":
    main()
