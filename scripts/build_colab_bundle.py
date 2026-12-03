"""Build the Colab GPU-validation bundle from the COMMITTED code.

    python scripts/build_colab_bundle.py

Writes to dist/ (gitignored):
  dist/DualDiscGAN_SR_code.zip                  git archive of HEAD (zip comment = commit id)
  dist/DualDiscGAN_SR_gpu_validation.ipynb      notebooks/gpu_validation_colab.py as a notebook,
                                                with EXPECTED_COMMIT set to HEAD
Refuses to build if tracked files have uncommitted changes, so the ZIP always equals a commit.
"""
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "gpu_validation_colab.py"
DIST = ROOT / "dist"
ZIP = DIST / "DualDiscGAN_SR_code.zip"
NB = DIST / "DualDiscGAN_SR_gpu_validation.ipynb"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def cells_from_percent(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        if line.startswith("# %%"):
            if kind is not None:
                cells.append((kind, cur))
            kind, cur = ("markdown" if "[markdown]" in line else "code"), []
            continue
        cur.append(line[2:] if kind == "markdown" and line.startswith("# ") else
                   ("" if kind == "markdown" and line == "#" else line))
    if kind is not None:
        cells.append((kind, cur))
    out = []
    for kind, lines in cells:
        while lines and not lines[-1].strip():
            lines.pop()
        src = [l + "\n" for l in lines]
        if src:
            src[-1] = src[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return out


def main():
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("ERROR: tracked files have uncommitted changes; commit first so the ZIP equals a commit")
    commit = git("rev-parse", "HEAD")
    DIST.mkdir(exist_ok=True)
    git("archive", "--format=zip", "-o", str(ZIP), "HEAD")
    with zipfile.ZipFile(ZIP) as z:
        comment = z.comment.decode().strip()
        n = len([i for i in z.infolist() if not i.is_dir()])
    tracked = len(git("ls-files").splitlines())
    if comment != commit or n != tracked:
        sys.exit(f"ERROR: zip comment {comment!r} / {n} files does not match HEAD {commit} / {tracked} files")

    text = SRC.read_text()
    marker = 'EXPECTED_COMMIT = "__FILL_AT_BUILD__"'
    if text.count(marker) != 1:
        sys.exit("ERROR: EXPECTED_COMMIT marker not found exactly once")
    text = text.replace(marker, f'EXPECTED_COMMIT = "{commit}"')
    nb = {"nbformat": 4, "nbformat_minor": 0,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": cells_from_percent(text)}
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "<cell>", "exec")  # syntax check every cell
    NB.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"commit   {commit}\nzip      {ZIP}  ({n} files)\nnotebook {NB}  ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
