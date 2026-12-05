"""Make the staged DIV2K training / validation files and data/manifest.csv read-only (or writable
again with --unlock). Only permission bits change; no file is read, moved or rewritten.

    python scripts/protect_data.py --root data            # after staging (scripts/stage_data.sh)
    python scripts/protect_data.py --root data --unlock   # before staging again

Only DIV2K/ and manifest.csv are touched (never benchmark/). Directories stay writable. Read-only
files prevent accidental writes by ordinary processes; a process running as root (e.g. Colab) is
not stopped by them. The run's mid-run data check (train.py) is what detects a change.
"""
import argparse
import os
import stat
import sys

WRITE = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def targets(root):
    div2k = os.path.join(root, "DIV2K")
    if not os.path.isdir(div2k):
        raise SystemExit(f"{div2k} not found: stage the data first")
    for d, _, files in os.walk(div2k):
        for f in sorted(files):
            yield os.path.join(d, f)
    manifest = os.path.join(root, "manifest.csv")
    if os.path.isfile(manifest):
        yield manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="data")
    ap.add_argument("--unlock", action="store_true", help="make the files writable by their owner again")
    a = ap.parse_args(argv)
    n = 0
    for p in targets(a.root):
        mode = os.lstat(p).st_mode
        if stat.S_ISLNK(mode):
            continue                       # never follow a link out of the data folder
        os.chmod(p, (mode | stat.S_IWUSR) if a.unlock else (mode & ~WRITE))
        n += 1
    print(f"{'unlocked' if a.unlock else 'read-only'}: {n} file(s) under {a.root}/DIV2K and manifest.csv")
    return n


if __name__ == "__main__":
    sys.exit(0 if main() >= 0 else 1)
