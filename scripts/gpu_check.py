"""Phase 3 GPU checks (run on the T4; refuses to run without CUDA).

1. spectral_map / log_magnitude return float32 under CUDA fp16 autocast, and match the fp32 result.
2. D_f and L_spec give finite, non-zero gradients to SR on CUDA under autocast.
3. 200 REAL fp16 training steps per arm at FULL model size (RRDB nb=23 from the frozen init if
   present, D_s, D_f, VGG-19), effective batch 16 split into --microbatch, on random data:
   every loss/logit finite at every step; G steps skipped by GradScaler are counted.

    python scripts/gpu_check.py --microbatch 8
Writes results/phase3/gpu_check.json; exits non-zero if any check fails.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from losses import (VGGLoss, g_hinge_loss, load_spectral_stats, log_magnitude,  # noqa: E402
                    spectral_l1_loss)
from models import load_verified_init  # noqa: E402
from trainer import ARMS, Trainer  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--microbatch", type=int, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="results/phase3/gpu_check.json")
    ap.add_argument("--cpu-dry-run", action="store_true",
                    help="code-path test only: CPU, emulated fp16, tiny G, no init (NOT a valid check)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cpu_dry_run:
        dev = "cpu"
        cfg["optim"]["amp_cpu"] = True
        cfg["generator"].update(nf=8, nb=1, gc=4, init_checkpoint="__none__")
    elif not torch.cuda.is_available():
        raise SystemExit("gpu_check.py needs a CUDA GPU")
    else:
        dev = "cuda"
    rec = {"gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "CPU DRY RUN (not valid)", "microbatch": a.microbatch, "steps": a.steps,
           "env": env_info(), "checks": {}}
    ok = True

    # 1. FFT path is fp32 under autocast
    st = load_spectral_stats(cfg["spectral_map"]["stats_file"])
    x = torch.rand(4, 3, 128, 128, device=dev)
    with torch.autocast(dev, dtype=torch.float16):
        s_amp = log_magnitude(x)
    s_ref = log_magnitude(x)
    c1 = {"dtype_under_autocast": str(s_amp.dtype), "max_abs_diff_vs_fp32": float((s_amp - s_ref).abs().max())}
    c1["ok"] = s_amp.dtype == torch.float32 and c1["max_abs_diff_vs_fp32"] < 1e-4
    rec["checks"]["fft_fp32_under_autocast"] = c1
    ok &= c1["ok"]

    # 2. gradients reach SR through D_f and L_spec on CUDA under autocast
    t = Trainer(cfg, "dual", 2, dev)
    sr = torch.rand(4, 3, 128, 128, device=dev, requires_grad=True)
    with torch.autocast(dev, dtype=torch.float16):
        loss = g_hinge_loss(t.D_f(sr))
    loss.backward()
    g_df = sr.grad.clone()
    sr.grad = None
    spectral_l1_loss(sr, torch.rand_like(sr), st["mu"], st["sigma"]).backward()
    c2 = {"df_grad_abs_sum": float(g_df.abs().sum()), "lspec_grad_abs_sum": float(sr.grad.abs().sum()),
          "finite": bool(torch.isfinite(g_df).all() and torch.isfinite(sr.grad).all())}
    c2["ok"] = c2["finite"] and c2["df_grad_abs_sum"] > 0 and c2["lspec_grad_abs_sum"] > 0
    rec["checks"]["grad_flow_cuda_amp"] = c2
    ok &= c2["ok"]
    del t

    # 3. 200 real fp16 steps per arm, full size
    vgg = VGGLoss().to(dev)
    B = 4 if a.cpu_dry_run else cfg["data"]["effective_batch"]
    init = cfg["generator"]["init_checkpoint"]
    for arm in ARMS:
        t = Trainer(cfg, arm, 2, dev, vgg=vgg)
        assert t.amp, "AMP must be on for this check"
        if os.path.exists(init):
            load_verified_init(t.G, init)
            t.G.to(dev)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(0)
        bad, skipped, t0 = [], 0, time.time()
        for i in range(a.steps):
            lr = torch.rand(B, 3, 32, 32, generator=g)
            hr = torch.rand(B, 3, 128, 128, generator=g)
            log = t.train_step(lr, hr, stage2_iter=i, microbatch=a.microbatch)
            if log["nonfinite"]:
                bad.append((i, log["nonfinite"]))
            skipped += int(log["g/step_skipped"])
        if dev == "cuda":
            torch.cuda.synchronize()
        finite_params = all(torch.isfinite(p).all().item() for m in [t.G, *t.discriminators()]
                            for p in m.parameters())
        r = {"nonfinite_steps": bad[:5], "num_nonfinite_steps": len(bad), "skipped_g_steps": skipped,
             "params_finite": finite_params, "sec_per_iter": (time.time() - t0) / a.steps,
             "peak_allocated_GB": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else None,
             "final_scale_g": log["scale/g"], "init_loaded": os.path.exists(init)}
        r["ok"] = not bad and finite_params and skipped <= 20
        rec["checks"][f"fp16_{a.steps}_steps_{arm}"] = r
        ok &= r["ok"]
        print(arm, json.dumps(r))
        del t
        if dev == "cuda":
            torch.cuda.empty_cache()

    rec["all_ok"] = bool(ok)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print("ALL OK" if ok else "SOME CHECKS FAILED", "->", a.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
