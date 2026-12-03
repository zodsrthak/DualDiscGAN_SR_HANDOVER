"""Resumable, auditable per-image runs (evaluation and audits).

Files in an output directory:
  run.json              identity (what is computed), exact command, full config + SHA-256, checkpoint
                        SHA-256, git commit + dirty flag, environment; one entry per (re)start
  dataset_manifest.csv  name, HR/LR paths, sizes, SHA-256, and whether they match data/manifest.csv
  per_image.csv         one row per finished image, appended and fsync'ed immediately
  failures.jsonl        one line per failed image attempt (exception + traceback)

Resume: a restart with resume=True skips images already in per_image.csv and retries failed ones.
It is refused if the identity (method, checkpoint hash, config hash, dataset-manifest hash, ...)
differs from the one recorded in run.json, so results from different setups never mix.
"""
import csv
import hashlib
import json
import os
import shlex
import subprocess
import sys
import traceback
from datetime import datetime, timezone

import yaml

from utils.runinfo import env_info

RESULT_FILES = ("run.json", "dataset_manifest.csv", "per_image.csv", "failures.jsonl", "summary.json")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def config_sha256(cfg):
    return sha256_bytes(yaml.safe_dump(cfg, sort_keys=True).encode())


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                             text=True, stderr=subprocess.DEVNULL).strip())
        return {"commit": commit, "tracked_files_modified": dirty}
    except Exception:
        return {"commit": None, "tracked_files_modified": None}


def write_dataset_manifest(out_dir, pairs, data_root, staged_manifest="manifest.csv"):
    """pairs: list of (name, hr_path, lr_path). Returns (manifest sha256, number of files that do NOT
    match the staged data/manifest.csv; files missing from it are counted as not matching)."""
    staged = {}
    sp = os.path.join(data_root, staged_manifest)
    if os.path.exists(sp):
        with open(sp) as f:
            staged = {r["path"]: r["sha256"] for r in csv.DictReader(f)}
    rows, mismatches = [], 0
    for name, hp, lp in pairs:
        r = {"name": name}
        for tag, p in (("hr", hp), ("lr", lp)):
            rel = os.path.relpath(p, data_root)
            h = sha256_file(p)
            ok = staged.get(rel) == h
            mismatches += not ok
            r.update({f"{tag}_path": rel, f"{tag}_bytes": os.path.getsize(p), f"{tag}_sha256": h,
                      f"{tag}_matches_staged_manifest": ok})
        rows.append(r)
    path = os.path.join(out_dir, "dataset_manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return sha256_file(path), mismatches


class ResumableRun:
    def __init__(self, out_dir, identity, cfg, resume=False, overwrite=False, extra=None):
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "per_image.csv")
        self.fail_path = os.path.join(out_dir, "failures.jsonl")
        self.run_path = os.path.join(out_dir, "run.json")
        existing = os.path.exists(self.run_path) or os.path.exists(self.csv_path)
        if existing and overwrite:
            for fn in RESULT_FILES:
                if os.path.exists(os.path.join(out_dir, fn)):
                    os.remove(os.path.join(out_dir, fn))
            existing = False
        if existing and not resume:
            raise SystemExit(f"{out_dir} already holds results: pass --resume to continue or --overwrite")
        identity = dict(identity, config_sha256=config_sha256(cfg))
        start = {"time_utc": datetime.now(timezone.utc).isoformat(),
                 "command": " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv]),
                 "cwd": os.getcwd(), "git": git_state(), "env": env_info()}
        if existing:
            with open(self.run_path) as f:
                self.rec = json.load(f)
            if self.rec["identity"] != identity:
                diff = {k: (self.rec["identity"].get(k), identity.get(k))
                        for k in set(identity) | set(self.rec["identity"])
                        if self.rec["identity"].get(k) != identity.get(k)}
                raise SystemExit(f"refusing to resume {out_dir}: identity changed {diff}")
            self.rec["starts"].append(start)
        else:
            self.rec = {"identity": identity, "config": cfg, "starts": [start], **(extra or {})}
        self.save_record()
        self.done = {}
        if os.path.exists(self.csv_path):
            with open(self.csv_path) as f:
                for r in csv.DictReader(f):
                    self.done[r["name"]] = r
        self.attempt = len(self.rec["starts"])

    def save_record(self):
        tmp = self.run_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.rec, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.run_path)

    def add_row(self, row):
        new = not os.path.exists(self.csv_path)
        if not new:
            with open(self.csv_path) as f:
                header = next(csv.reader(f))
            if header != list(row):
                raise RuntimeError(f"per_image.csv columns {header} != {list(row)}")
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        self.done[row["name"]] = {k: str(v) for k, v in row.items()}

    def add_failure(self, name, exc):
        with open(self.fail_path, "a") as f:
            f.write(json.dumps({"name": name, "attempt": self.attempt,
                                "time_utc": datetime.now(timezone.utc).isoformat(),
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc()[-4000:]}) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def rows(self, names):
        """Finished rows in dataset order, values parsed back to float where possible (exact: the
        CSV holds repr() of each float)."""
        out = []
        for n in names:
            if n in self.done:
                r = {}
                for k, v in self.done[n].items():
                    if k == "name" or k.endswith(("_sha256", "_shift")):
                        r[k] = v
                        continue
                    try:
                        r[k] = float(v)
                    except ValueError:
                        r[k] = v
                out.append(r)
        return out
