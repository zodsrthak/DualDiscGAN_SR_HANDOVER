"""Phase 3 GPU checks (run on the T4; exits with code 2 without CUDA).

1. fft_fp32_under_autocast: log_magnitude returns float32 under CUDA fp16 autocast and equals the
   fp32 result.
2. grad_flow_cuda_amp: D_f and L_spec give finite, non-zero gradients to SR on CUDA under autocast.
3. fp16_<steps>_steps_<arm>: <steps> REAL fp16 training steps per arm at FULL model size (RRDB
   nb=23 loaded from the frozen init, D_s, D_f, VGG-19). Effective batch 16 is split into
   --microbatch, on random data. Every loss and logit must be finite at every step, parameters
   finite at the end, and at most 20 G steps skipped by GradScaler.

Each check runs in its own try/except. A crash is recorded as FAIL with the error; it is never
skipped. The JSON is rewritten after every check, so partial results survive.

    python scripts/gpu_check.py --microbatch 8
Writes results/phase3/gpu_check.json. Exit code: 0 all ok, 1 some check failed, 2 no CUDA.
"""
import argparse
import gc
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import (VGGLoss, g_hinge_loss, load_spectral_stats, log_magnitude,  # noqa: E402
                    spectral_l1_loss)
from models import load_verified_init  # noqa: E402
from trainer import ARMS, Trainer  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402

MAX_SKIPPED_G_STEPS = 20


def check_fft(cfg, dev):
    x = torch.rand(4, 3, 128, 128, device=dev)
    with torch.autocast(dev, dtype=torch.float16):
        s_amp = log_magnitude(x)
    s_ref = log_magnitude(x)
    r = {"dtype_under_autocast": str(s_amp.dtype), "max_abs_diff_vs_fp32": float((s_amp - s_ref).abs().max())}
    r["ok"] = s_amp.dtype == torch.float32 and r["max_abs_diff_vs_fp32"] < 1e-4
    return r


def check_grad_flow(cfg, dev):
    st = load_spectral_stats(cfg["spectral_map"]["stats_file"])
    t = Trainer(cfg, "dual", 2, dev)
    sr = torch.rand(4, 3, 128, 128, device=dev, requires_grad=True)
    with torch.autocast(dev, dtype=torch.float16):
        loss = g_hinge_loss(t.D_f(sr))
    loss.backward()
    g_df = sr.grad.clone()
    sr.grad = None
    spectral_l1_loss(sr, torch.rand_like(sr), st["mu"], st["sigma"]).backward()
    r = {"df_grad_abs_sum": float(g_df.abs().sum()), "lspec_grad_abs_sum": float(sr.grad.abs().sum()),
         "finite": bool(torch.isfinite(g_df).all() and torch.isfinite(sr.grad).all())}
    r["ok"] = r["finite"] and r["df_grad_abs_sum"] > 0 and r["lspec_grad_abs_sum"] > 0
    return r


def check_fp16_steps(cfg, dev, arm, steps, mb, vgg, batch):
    t = Trainer(cfg, arm, 2, dev, vgg=vgg)
    if not t.amp:
        raise RuntimeError("AMP is off for this trainer; this check requires fp16 autocast")
    init = cfg["generator"]["init_checkpoint"]
    init_loaded = os.path.exists(init)
    if init_loaded:
        load_verified_init(t.G, init)
        t.G.to(dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    g = torch.Generator().manual_seed(0)
    bad, skipped, t0, log = [], 0, time.time(), {}
    for i in range(steps):
        lr = torch.rand(batch, 3, 32, 32, generator=g)
        hr = torch.rand(batch, 3, 128, 128, generator=g)
        log = t.train_step(lr, hr, stage2_iter=i, microbatch=mb)
        if log["nonfinite"]:
            bad.append((i, log["nonfinite"]))
        skipped += int(log["g/step_skipped"])
    if dev == "cuda":
        torch.cuda.synchronize()
    finite_params = all(torch.isfinite(p).all().item() for m in [t.G, *t.discriminators()] for p in m.parameters())
    r = {"nonfinite_steps": bad[:5], "num_nonfinite_steps": len(bad), "skipped_g_steps": skipped,
         "max_skipped_allowed": MAX_SKIPPED_G_STEPS, "params_finite": finite_params,
         "sec_per_iter": (time.time() - t0) / steps,
         "peak_allocated_GB": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None,
         "final_scale_g": log.get("scale/g"), "init_loaded": init_loaded,
         "final_losses": {k: v for k, v in log.items() if k.startswith(("g/", "d_s/", "d_f/")) and isinstance(v, float)}}
    r["ok"] = not bad and finite_params and skipped <= MAX_SKIPPED_G_STEPS
    del t
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--microbatch", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="results/phase3/gpu_check.json")
    ap.add_argument("--cpu-dry-run", action="store_true",
                    help="code-path test only: CPU, emulated fp16, tiny G, no init (NOT a valid GPU result)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cpu_dry_run:
        dev = "cpu"
        cfg["optim"]["amp_cpu"] = True
        cfg["generator"].update(nf=8, nb=1, gc=4, init_checkpoint="__none__")
    elif not torch.cuda.is_available():
        print("ERROR: CUDA not available; gpu_check.py needs a CUDA GPU", file=sys.stderr)
        sys.exit(2)
    else:
        dev = "cuda"
    batch = 4 if a.cpu_dry_run else cfg["data"]["effective_batch"]
    if batch % a.microbatch:
        print(f"ERROR: effective batch {batch} not divisible by microbatch {a.microbatch}", file=sys.stderr)
        sys.exit(1)
    rec = {"device": dev, "valid_gpu_result": dev == "cuda" and not a.cpu_dry_run,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "CPU DRY RUN (not valid)",
           "microbatch": a.microbatch, "effective_batch": batch, "steps": a.steps, "complete": False,
           "env": env_info(), "checks": {}}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    def save():
        with open(a.out, "w") as f:
            json.dump(rec, f, indent=2)

    def run_check(name, fn, *args):
        print(f"--- {name}", flush=True)
        t0 = time.time()
        try:
            r = fn(*args)
        except Exception as e:  # recorded as FAIL, never silently skipped
            r = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
        r["seconds"] = time.time() - t0
        rec["checks"][name] = r
        print(name, "OK" if r["ok"] else "FAILED", json.dumps({k: v for k, v in r.items() if k != "traceback"}),
              flush=True)
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        save()

    save()
    run_check("fft_fp32_under_autocast", check_fft, cfg, dev)
    run_check("grad_flow_cuda_amp", check_grad_flow, cfg, dev)
    vgg = VGGLoss().to(dev)
    for arm in ARMS:
        run_check(f"fp16_{a.steps}_steps_{arm}", check_fp16_steps, cfg, dev, arm, a.steps, a.microbatch, vgg, batch)

    rec["all_ok"] = all(c["ok"] for c in rec["checks"].values())
    rec["complete"] = True
    save()
    print("ALL OK" if rec["all_ok"] else "SOME CHECKS FAILED", "->", a.out)
    sys.exit(0 if rec["all_ok"] else 1)


if __name__ == "__main__":
    main()
