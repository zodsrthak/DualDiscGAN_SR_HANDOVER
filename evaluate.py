"""Evaluate a method on a dataset with the locked protocol:
fp32 whole-image inference -> clamp -> round to uint8 -> PSNR/SSIM (studio Y, shave 4),
LPIPS (AlexNet, RGB), RSE / RSE_HF / RSE_bias_HF (full-range Y, shave 4).

    python evaluate.py --method bicubic --dataset div2k_valid --out results/val_bicubic
    python evaluate.py --method rrdb --ckpt pretrained/init/RRDB_PSNR_x4.pth --dataset div2k_valid \
        --out results/val_init

Writes <out>/per_image.csv and <out>/summary.json (mean and std over images).
BSD100 / Urban100 are TEST sets: they are refused unless docs/analysis_plan.md is committed in git
and --test-set-ok is passed.
"""
import argparse
import csv
import json
import os
import subprocess
import time

import numpy as np
import torch

from data import eval_dataset
from metrics import LPIPSMetric, psnr_y, rse, ssim_y, tensor_to_uint8
from models import build_generator, extract_state_dict
from utils.imresize import imresize
from utils.runinfo import env_info, load_config

TEST_SETS = ("bsd100", "urban100")


def analysis_plan_commit():
    try:
        out = subprocess.check_output(["git", "log", "-n", "1", "--format=%H", "--", "docs/analysis_plan.md"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        return out or None
    except Exception:
        return None


class Upscaler:
    """Callable LR uint8 HxWx3 -> SR uint8 HxWx3."""

    def __init__(self, method, cfg, ckpt=None, input_order="RGB", device="cpu"):
        self.method, self.order, self.device = method, input_order, device
        if method == "rrdb":
            self.g = build_generator(cfg)
            self.g.load_state_dict(extract_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)),
                                   strict=True)
            self.g.eval().to(device).float()

    @torch.no_grad()
    def __call__(self, lr_u8: np.ndarray) -> np.ndarray:
        if self.method == "bicubic":
            return imresize(lr_u8, 4.0)
        x = torch.from_numpy(lr_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        if self.order == "BGR":
            x = x[:, [2, 1, 0]]
        y = self.g(x.to(self.device))  # fp32, no autocast
        if self.order == "BGR":
            y = y[:, [2, 1, 0]]
        return tensor_to_uint8(y)


def evaluate(up: Upscaler, ds, out_dir=None, limit=None, lpips_fn=None, save_images=False, log=print):
    rows = []
    n = min(len(ds), limit or len(ds))
    t0 = time.time()
    for i in range(n):
        s = ds[i]
        lr, hr = tensor_to_uint8(s["lr"]), tensor_to_uint8(s["hr"])
        sr = up(lr)
        r = {"name": s["name"], "psnr_y": psnr_y(sr, hr), "ssim_y": ssim_y(sr, hr)}
        if lpips_fn is not None:
            r["lpips"] = lpips_fn(sr, hr)
        r.update(rse(sr, hr))
        rows.append(r)
        if save_images and out_dir:
            from PIL import Image
            os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
            Image.fromarray(sr).save(os.path.join(out_dir, "images", f"{s['name']}.png"))
        log(f"[{i + 1}/{n}] {s['name']} " + " ".join(f"{k}={v:.4f}" for k, v in r.items() if k != "name")
            + f"  ({time.time() - t0:.0f}s)")
    keys = [k for k in rows[0] if k != "name"]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
               for k in keys}
    summary["num_images"] = n
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "per_image.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name"] + keys)
            w.writeheader()
            w.writerows(rows)
    return rows, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", choices=["bicubic", "rrdb"], required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--input-order", choices=["RGB", "BGR"], default="RGB")
    ap.add_argument("--dataset", default="div2k_valid", choices=["div2k_valid", *TEST_SETS])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--test-set-ok", action="store_true")
    a = ap.parse_args()

    if a.dataset in TEST_SETS:
        commit = analysis_plan_commit()
        if not (a.test_set_ok and commit):
            raise SystemExit("Refusing to evaluate a TEST set: commit docs/analysis_plan.md first and pass "
                             "--test-set-ok (plan section 5).")
    cfg = load_config(a.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False  # report true fp32 numbers
    torch.backends.cudnn.allow_tf32 = False
    up = Upscaler(a.method, cfg, a.ckpt, a.input_order, device)
    lp = None if a.no_lpips else LPIPSMetric(cfg["eval"]["lpips_net"], device)
    _, summary = evaluate(up, eval_dataset(cfg, a.dataset), a.out, a.limit, lp, a.save_images)
    rec = {"method": a.method, "ckpt": a.ckpt, "input_order": a.input_order, "dataset": a.dataset,
           "summary": summary, "env": env_info()}
    if a.ckpt:
        from utils.checkpoint import sha256_file
        rec["ckpt_sha256"] = sha256_file(a.ckpt)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
