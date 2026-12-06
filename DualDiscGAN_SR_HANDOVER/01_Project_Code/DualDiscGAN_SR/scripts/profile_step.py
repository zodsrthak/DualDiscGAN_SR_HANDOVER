"""Profile one FULL training step (D phase + G phase, VGG, AMP) for each arm at the real model size
and effective batch 16, for several physical microbatch sizes. Records peak VRAM (allocated and
reserved), seconds per iteration and iterations/s, then recommends ONE microbatch for all arms:
the fastest that fits in every arm with peak reserved <= --vram-frac of total GPU memory.

    python scripts/profile_step.py                       # on the T4
    python scripts/profile_step.py --microbatches 4 --iters 1 --warmup 0   # CPU smoke only

Output: results/phase3/profile_step.json (+ printed table). Must be run on the training GPU;
CPU numbers are not meaningful for choosing the microbatch.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import VGGLoss  # noqa: E402
from trainer import ARMS, Trainer  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402


def profile(cfg, arm, mb, iters, warmup, vgg):
    t = Trainer(cfg, arm, 2, vgg=vgg)
    dev = t.device
    B = cfg["data"]["effective_batch"]
    g = torch.Generator().manual_seed(0)
    lr, hr = torch.rand(B, 3, 32, 32, generator=g), torch.rand(B, 3, 128, 128, generator=g)
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + iters):
        if i == warmup:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        log = t.train_step(lr, hr, stage2_iter=5000, microbatch=mb)
        assert not log["nonfinite"], log
    if dev == "cuda":
        torch.cuda.synchronize()
    sec = (time.time() - t0) / iters
    r = {"arm": arm, "microbatch": mb, "sec_per_iter": sec, "it_per_s": 1 / sec, "amp": t.amp}
    if dev == "cuda":
        r["peak_allocated_GB"] = torch.cuda.max_memory_allocated() / 1e9
        r["peak_reserved_GB"] = torch.cuda.max_memory_reserved() / 1e9
    del t
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--microbatches", type=int, nargs="+", default=[16, 8, 4, 2])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--vram-frac", type=float, default=0.85)
    ap.add_argument("--out", default="results/phase3/profile_step.json")
    ap.add_argument("--require-cuda", action="store_true",
                    help="exit with code 2 instead of falling back to CPU (GPU validation)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.require_cuda and dev != "cuda":
        print("ERROR: CUDA not available; refusing to produce CPU numbers (--require-cuda)", file=sys.stderr)
        sys.exit(2)
    vgg = VGGLoss()
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if dev == "cuda" else None
    rec = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
           "gpu_total_GB": total_gb, "effective_batch": cfg["data"]["effective_batch"], "runs": [],
           "complete": False, "recommended_microbatch": None, "env": env_info()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def save():  # written after every run, so a crash keeps the finished measurements
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=2)

    errors = 0
    for mb in a.microbatches:
        for arm in ARMS:
            try:
                r = profile(cfg, arm, mb, a.iters, a.warmup, vgg)
            except torch.OutOfMemoryError:
                r = {"arm": arm, "microbatch": mb, "oom": True}
            except Exception as e:  # recorded, never silently skipped
                r = {"arm": arm, "microbatch": mb, "error": f"{type(e).__name__}: {e}"}
                errors += 1
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
            rec["runs"].append(r)
            print(json.dumps(r), flush=True)
            save()
    rec["num_errors"] = errors
    if dev == "cuda":
        ok = {}
        for mb in a.microbatches:
            rs = [r for r in rec["runs"] if r["microbatch"] == mb]
            if len(rs) == len(ARMS) and all("sec_per_iter" in r and r["peak_reserved_GB"] <= a.vram_frac * total_gb
                                            for r in rs):
                ok[mb] = max(r["sec_per_iter"] for r in rs)  # slowest arm decides
        rec["fitting_microbatches"] = sorted(ok)
        rec["recommended_microbatch"] = min(ok, key=ok.get) if ok else None
        rec["rule"] = f"fastest microbatch whose peak reserved <= {a.vram_frac} x GPU memory in ALL arms"
        print("recommended microbatch:", rec["recommended_microbatch"])
    else:
        rec["note"] = "CPU smoke run only; profile on the T4 to choose the microbatch."
    rec["complete"] = True
    save()
    sys.exit(1 if errors or (dev == "cuda" and rec["recommended_microbatch"] is None) else 0)


if __name__ == "__main__":
    main()
