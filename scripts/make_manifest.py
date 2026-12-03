"""Write <root>/manifest.csv: relative path, size in bytes, SHA-256, for every staged image
(the raw downloads in _raw/ and the npy cache are excluded; archive hashes go in a second file)."""
import argparse
import csv
import hashlib
import os

from concurrent.futures import ThreadPoolExecutor


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def write(rows_paths, root, out):
    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(sha256, rows_paths))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "size", "sha256"])
        for p, h in zip(rows_paths, hashes):
            w.writerow([os.path.relpath(p, root), os.path.getsize(p), h])
    print(f"wrote {out} ({len(rows_paths)} files)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    a = ap.parse_args()
    files = []
    for sub in ("DIV2K", "benchmark"):
        for dp, _, fs in os.walk(os.path.join(a.root, sub)):
            files += [os.path.join(dp, f) for f in fs if not f.startswith(".")]
    write(sorted(files), a.root, os.path.join(a.root, "manifest.csv"))
    raw = os.path.join(a.root, "_raw")
    archives = sorted(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith((".zip", ".tar.gz")))
    write(archives, a.root, os.path.join(a.root, "manifest_archives.csv"))


if __name__ == "__main__":
    main()
