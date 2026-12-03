"""Profile the generator at the TRAINING crop size (LR 32x32 -> SR 128x128): parameter count,
peak memory (CUDA: torch.cuda.max_memory_allocated / reserved) and speed of one
forward + backward + Adam step per microbatch size, with and without fp16 autocast.

    python scripts/profile_generator.py --out results/phase2/profile_generator.json

On CPU only time is measured (VRAM is reported as null). The real numbers MUST come from the
T4 run. The full per-arm profile (G + D_s + D_f + VGG) is done in the pilot.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_generator, count_params  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402


def run(g, opt, mb, amp, device, iters, warmup=2):
    scaler = torch.amp.GradScaler(device, enabled=amp and device == "cuda")
    x = torch.rand(mb, 3, 32, 32, device=device)
    y = torch.rand(mb, 3, 128, 128, device=device)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    for i in range(warmup + iters):
        if i == warmup:
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp and device == "cuda"):
            loss = (g(x).float() - y).abs().mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    r = {"microbatch": mb, "amp_fp16": amp, "sec_per_step": dt, "samples_per_sec": mb / dt}
    if device == "cuda":
        r["peak_allocated_GB"] = torch.cuda.max_memory_allocated() / 1e9
        r["peak_reserved_GB"] = torch.cuda.max_memory_reserved() / 1e9
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="results/phase2/profile_generator.json")
    ap.add_argument("--microbatches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--require-cuda", action="store_true",
                    help="exit with code 2 instead of falling back to CPU (GPU validation)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.require_cuda and not torch.cuda.is_available():
        print("ERROR: CUDA not available; refusing to produce CPU numbers (--require-cuda)", file=sys.stderr)
        sys.exit(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = build_generator(cfg).to(device).train()
    opt = torch.optim.Adam(g.parameters(), lr=1e-4, betas=tuple(cfg["optim"]["betas"]))
    res = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "num_params": count_params(g), "lr_crop": 32, "hr_crop": 128, "runs": [],
           "complete": False, "env": env_info()}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def save():  # written after every run, so a crash keeps the finished measurements
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)

    errors = 0
    for amp in ([True, False] if device == "cuda" else [False]):
        for mb in a.microbatches:
            try:
                r = run(g, opt, mb, amp, device, a.iters if device == "cuda" else 2, 2 if device == "cuda" else 1)
            except torch.OutOfMemoryError:
                r = {"microbatch": mb, "amp_fp16": amp, "oom": True}
            except Exception as e:  # recorded, never silently skipped
                r = {"microbatch": mb, "amp_fp16": amp, "error": f"{type(e).__name__}: {e}"}
                errors += 1
            opt.zero_grad(set_to_none=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            res["runs"].append(r)
            print(json.dumps(r), flush=True)
            save()
    res["complete"] = True
    res["num_errors"] = errors
    save()
    print("params:", res["num_params"], "->", a.out)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
