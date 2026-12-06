"""Time the complete run-identity calculation on the REAL pilot inputs (DIV2K only).

    python scripts/benchmark_identity.py --stage 1 --label warm --out results/phase5/stage2_identity_benchmark

Reads DIV2K train 0001-0200 (HR, LR and their npy cache files), the 100 DIV2K validation pairs,
data/manifest.csv (as text), the init checkpoint, spectral statistics, VGG-19 / AlexNet / LPIPS
weights and the source files. An audit hook records every file opened; the result lists any path
under data/benchmark or naming BSD100 / Urban100 (there must be none). No training, no GPU work.
The npy cache must already exist (it is built by the data pipeline); the script refuses to build it.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

OPENED = []
sys.addaudithook(lambda ev, a: OPENED.append(os.fsdecode(a[0])) if ev == "open" and a
                 and isinstance(a[0], (str, bytes, os.PathLike)) else None)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def sh(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def machine():
    cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), None)
    mem = next((int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemTotal")), 0)
    return {"hostname_kind": "colab" if os.path.exists("/content") else "other", "platform": platform.platform(),
            "cpu": cpu, "cpus": os.cpu_count(), "ram_gb": round(mem / 1e6, 1),
            "data_filesystem": sh("findmnt", "-n", "-T", os.path.join(REPO, "data"), "-o", "SOURCE,FSTYPE")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--label", required=True, help="e.g. warm / after-guest-cache-drop / first-touch")
    ap.add_argument("--out", required=True, help="folder for <label>_stage<N>.json")
    a = ap.parse_args()
    t_start = time.perf_counter()
    os.chdir(REPO)
    from utils.runinfo import load_config
    import pilot.identity as ident
    import train
    cfg = load_config("configs/default.yaml")
    n = cfg["pilot"]["num_images"]
    t = {}
    t0 = time.perf_counter()
    ds = train.build_train_dataset(cfg, n)
    missing = [p for name, _, _ in ds.pairs for k in ("hr", "lr")
               for p in [os.path.join(ds.store.cache_dir, f"{name}_{k}.npy")] if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"{len(missing)} npy cache files missing (e.g. {missing[0]}); not building them here")
    ds, cache, val = train.training_inputs(cfg, n)
    t["dataset_and_cache_check"] = time.perf_counter() - t0
    parts = [("model", lambda: ident.model_component(cfg, a.stage, True)),
             ("data", lambda: ident.data_component(cfg["paths"]["data_root"], ds.pairs, val, cache)),
             ("code", ident.code_component), ("software", ident.software_component)]
    for name, fn in parts:
        t0 = time.perf_counter()
        fn()
        t[name] = time.perf_counter() - t0
    t0 = time.perf_counter()
    full = ident.build_identity(cfg, a.stage, "baseline" if a.stage == 1 else "dual",
                                cfg["pilot"][f"stage{a.stage}_iters"], n, ds.pairs, val, cache)
    t["build_identity_again_same_process"] = time.perf_counter() - t0
    size = lambda ps: round(sum(os.path.getsize(p) for p in ps) / 1e6, 1)  # noqa: E731
    hub = os.path.join(__import__("torch").hub.get_dir(), "checkpoints")
    out = {"label": a.label, "stage": a.stage, "git_commit": sh("git", "-C", REPO, "rev-parse", "HEAD"),
           "git_tracked_files_modified": bool(sh("git", "-C", REPO, "status", "--porcelain", "--untracked-files=no")),
           "code_identity_sha256": ident.sha256_json(full["code"]),   # matches the commit holding this code
           "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": machine(),
           "software": full["software"], "report": full["report"],
           "inputs": {"train_pairs": len(ds.pairs), "train_names": [ds.pairs[0][0], ds.pairs[-1][0]],
                      "val_pairs": len(val), "val_names": [val[0][0], val[-1][0]],
                      "MB": {"train_png": size([p for _, h, l in ds.pairs for p in (h, l)]),
                             "npy_cache": size([p for v in cache.values() for p in v]),
                             "val_png": size([p for _, h, l in val for p in (h, l)]),
                             "init_and_stats": size([cfg["generator"]["init_checkpoint"],
                                                     cfg["spectral_map"]["stats_file"]]),
                             "vgg19_alexnet": size([os.path.join(hub, f) for f in
                                                    ("vgg19-dcbb9e9d.pth", "alexnet-owt-7be5be79.pth")])},
                      "code_files": len(full["code"])},
           "seconds": {k: round(v, 2) for k, v in t.items()},
           "process_total_seconds_incl_imports": round(time.perf_counter() - t_start, 2),
           "identity_json_bytes": len(json.dumps(full)), "distinct_files_opened": len(set(OPENED)),
           "test_set_paths_opened": sorted({p for p in OPENED if os.path.join("data", "benchmark") in p
                                            or "BSD100" in p or "Urban100" in p})}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.label}_stage{a.stage}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    print("written", path)


if __name__ == "__main__":
    main()
