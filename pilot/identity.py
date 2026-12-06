"""Phase 5: the run identity stored in every checkpoint and checked on --resume.

A run may only be resumed if everything that can change its results is byte-for-byte the same.
The identity holds SHA-256 hashes of file CONTENTS (never just names, sizes or dates):

  run            mode (smoke / pilot / test), stage, arm, recovery rerun or not, number of iterations,
                 number of training images, validation on or off
  config         the full config without operational keys (paths, loader workers)
  preprocessing  scale, seed and the data section (crop sizes, augmentation, batch sizes, cache)
  model          architecture settings; init checkpoint file (Stage 1); spectral-statistics file;
                 VGG-19 weights (loss); AlexNet + LPIPS weights (validation, if validation is on)
  data           every training HR and LR image, every npy cache file used for training, every
                 validation HR and LR image, and the data/manifest.csv rows of those files
                 (each file must also match its manifest SHA-256)
  code           every repository source file train.py can import (the complete static import graph,
                 see code_files(); nothing in that graph is excluded)
  software       versions that can change the numbers: Python, PyTorch, torchvision, NumPy, Pillow,
                 LPIPS, OpenCV (SSIM), and the CUDA / cuDNN versions PyTorch was built with
  snapshot       the Stage-1 snapshot file (Stage 2 only)

  report         device and GPU model: RECORDED for reporting, NOT compared and NOT part of
                 identity_sha256() (a resume on another GPU model is allowed)

    ident = build_identity(cfg, stage, arm, total_iters, limit_images, train_pairs, val_pairs,
                           cache_files, snapshot_path=None, with_validation=True, mode=..., recovery=False)
    diffs = compare(stored, ident)      # [] if identical, else the dotted paths that differ
    identity_sha256(ident)              # hash of everything except "report"

Files outside the import graph that are deliberately not in "code": tests/, scripts/, notebooks/
(never run during training), configs/*.yaml (the parsed config is hashed, not the file text).
pilot/config.py (the approved settings train.py enforces) is in the graph since Stage 4.
"""
import ast
import csv
import hashlib
import json
import os
import platform

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IDENTITY_VERSION = 3          # 3: run.mode and run.recovery (Stage 4)
ENTRY_POINT = "train.py"
NOT_COMPARED = ("report",)   # top-level identity keys recorded for information only

# Keys that never affect results.
OPERATIONAL = {"paths": None, "data": ["num_workers"]}
# Path keys inside result-relevant sections: the file CONTENT is hashed separately instead.
PATH_KEYS = {"generator": ["init_checkpoint", "external_esrgan"], "spectral_map": ["stats_file"]}


class IdentityError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- hashing helpers
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


_BIG_FILE_MEMO = {}


def sha256_reference_file(path):
    """For large, read-only reference weights (VGG, AlexNet): memoised within one process by
    (path, size, mtime_ns, inode), so a test session does not re-read 800 MB per run."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, st.st_ino)
    if key not in _BIG_FILE_MEMO:
        _BIG_FILE_MEMO[key] = sha256_file(path)
    return _BIG_FILE_MEMO[key]


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _copy(obj):
    return json.loads(json.dumps(obj))


def result_config(cfg):
    """The config without operational keys and without file paths (their contents are hashed)."""
    c = _copy(cfg)
    c.pop("paths", None)
    for k in OPERATIONAL["data"]:
        c.get("data", {}).pop(k, None)
    for section, keys in PATH_KEYS.items():
        for k in keys:
            c.get(section, {}).pop(k, None)
    return c


# ----------------------------------------------------------------------------- components
def model_component(cfg, stage, with_validation):
    from torchvision.models import AlexNet_Weights, VGG19_Weights
    import lpips
    hub = os.path.join(torch.hub.get_dir(), "checkpoints")
    arch = {k: result_config(cfg).get(k) for k in ("generator", "disc_spatial", "disc_spectral", "spectral_map")}
    arch["vgg_layer"] = cfg["loss"]["vgg_layer"]
    out = {"arch_sha256": sha256_json(arch),
           "init_checkpoint_sha256": sha256_file(cfg["generator"]["init_checkpoint"]) if stage == 1 else None,
           "spectral_stats_sha256": sha256_file(cfg["spectral_map"]["stats_file"]),
           "vgg19_weights_sha256": sha256_reference_file(
               os.path.join(hub, os.path.basename(VGG19_Weights.IMAGENET1K_V1.url))),
           "lpips_alexnet_sha256": None, "lpips_linear_sha256": None}
    if with_validation:
        out["lpips_alexnet_sha256"] = sha256_reference_file(
            os.path.join(hub, os.path.basename(AlexNet_Weights.IMAGENET1K_V1.url)))
        out["lpips_linear_sha256"] = sha256_file(
            os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", f"{cfg['eval']['lpips_net']}.pth"))
    return out


def read_manifest(data_root):
    path = os.path.join(data_root, "manifest.csv")
    if not os.path.exists(path):
        raise IdentityError(f"{path} missing: stage the data with scripts/stage_data.sh (it writes the manifest)")
    with open(path) as f:
        return {r["path"]: r for r in csv.DictReader(f)}


def data_component(data_root, train_pairs, val_pairs, cache_files):
    """train_pairs / val_pairs: [(name, hr_path, lr_path)]; cache_files: {name: [npy paths]} or None.
    Every image must be listed in data/manifest.csv with the same SHA-256 as its current content."""
    manifest = read_manifest(data_root)
    rows = {}

    def image(path):
        h = sha256_file(path)
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(data_root)).replace(os.sep, "/")
        row = manifest.get(rel)
        if row is None:
            raise IdentityError(f"{rel} is not in data/manifest.csv")
        if row["sha256"] != h:
            raise IdentityError(f"{rel}: content SHA-256 {h[:12]}... != manifest {row['sha256'][:12]}...")
        rows[rel] = row
        return h

    train = {n: {"hr": image(hp), "lr": image(lp)} for n, hp, lp in train_pairs}
    val = {n: {"hr": image(hp), "lr": image(lp)} for n, hp, lp in val_pairs}
    cache = None
    if cache_files is not None:
        cache = {n: {os.path.basename(p): sha256_file(p) for p in paths} for n, paths in cache_files.items()}
    return {"train_files": train, "train_files_sha256": sha256_json(train),
            "train_cache": cache, "train_cache_sha256": sha256_json(cache),
            "val_files": val, "val_files_sha256": sha256_json(val),
            "manifest_rows_sha256": sha256_json([rows[k] for k in sorted(rows)])}


def _local_module(name, repo):
    base = os.path.join(*name.split("."))
    for rel in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(os.path.join(repo, rel)):
            return rel.replace(os.sep, "/")
    return None


def code_files(repo=None, entry=ENTRY_POINT):
    """Every repository .py file reachable from `entry` through import statements anywhere in a file
    (module level or inside functions), including parent packages (their __init__.py runs too)."""
    repo = repo or REPO
    seen, todo = set(), [entry]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        with open(os.path.join(repo, rel)) as f:
            tree = ast.parse(f.read(), filename=rel)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level:
                raise IdentityError(f"{rel}: relative imports are not supported by the code identity")
            for n in names:
                parts = n.split(".")
                for i in range(1, len(parts) + 1):
                    m = _local_module(".".join(parts[:i]), repo)
                    if m and m not in seen:
                        todo.append(m)
    return sorted(seen)


def code_component():
    return {f: sha256_file(os.path.join(REPO, f)) for f in code_files()}


def _dist_version(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def software_component():
    """Versions of everything outside the repository that computes the numbers."""
    import cv2
    import numpy
    import PIL
    import torchvision
    v = {"python": platform.python_version(), "torch": torch.__version__,
         "torchvision": torchvision.__version__, "numpy": numpy.__version__, "pillow": PIL.__version__,
         "lpips": _dist_version("lpips"), "opencv": cv2.__version__,
         "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    # plain str / int only (torch.__version__ is a str subclass): same value and JSON, and checkpoints
    # holding the identity stay loadable with torch.load(weights_only=True)
    return {k: (None if x is None else int(x) if isinstance(x, int) and not isinstance(x, bool) else str(x))
            for k, x in v.items()}


def report_component():
    """For reporting only (never compared): where the run is executing."""
    gpu = _gpu_name()
    return {"device": "cuda" if gpu else "cpu", "gpu_name": gpu}


def build_identity(cfg, stage, arm, total_iters, limit_images, train_pairs, val_pairs, cache_files,
                   snapshot_path=None, with_validation=True, mode=None, recovery=False):
    rc = result_config(cfg)
    return {"version": IDENTITY_VERSION,
            "run": {"mode": mode, "stage": stage, "arm": arm, "recovery": bool(recovery),
                    "total_iters": total_iters, "limit_images": limit_images,
                    "with_validation": with_validation},
            "config_sha256": sha256_json(rc),
            "preprocessing_sha256": sha256_json({"scale": rc["scale"], "seed": rc["seed"], "data": rc["data"]}),
            "model": model_component(cfg, stage, with_validation),
            "data": data_component(cfg["paths"]["data_root"], train_pairs, val_pairs, cache_files),
            "code": code_component(),
            "software": software_component(),
            "snapshot_sha256": sha256_file(snapshot_path) if snapshot_path else None,
            "report": report_component()}


def identity_sha256(ident):
    """Hash of the compared part of an identity (the "report" section is left out)."""
    return sha256_json({k: v for k, v in ident.items() if k not in NOT_COMPARED})


def compare(stored, current, prefix=""):
    """Dotted paths where two identities differ (an empty list means identical).
    Top-level NOT_COMPARED keys (the GPU report) are ignored."""
    if isinstance(stored, dict) and isinstance(current, dict):
        out = []
        for k in sorted(set(stored) | set(current), key=str):
            if not prefix and k in NOT_COMPARED:
                continue
            p = f"{prefix}.{k}" if prefix else str(k)
            if k not in stored or k not in current:
                out.append(p)
            else:
                out += compare(stored[k], current[k], p)
        return out
    return [] if stored == current else [prefix]
