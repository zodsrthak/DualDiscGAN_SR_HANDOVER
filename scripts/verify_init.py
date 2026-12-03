"""Alignment and colour checks of the init generator on DIV2K val (no test sets).

For each image: PSNR(Y) of SR vs HR at integer HR-pixel shifts in [-2, 2]^2 (aligned must be best),
and per-channel mean difference SR - HR (a colour wash or channel swap shows up here).
Also saves a figure with crops [bicubic | init SR | HR].

    python scripts/verify_init.py --ckpt pretrained/init/RRDB_PSNR_x4.pth --order RGB --n 4
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import eval_dataset  # noqa: E402
from evaluate import Upscaler  # noqa: E402
from metrics import psnr_y, tensor_to_uint8  # noqa: E402
from utils.runinfo import load_config  # noqa: E402


def shifted_psnr(sr, hr, dy, dx, m=8):
    H, W = hr.shape[:2]
    a = sr[m:H - m, m:W - m]
    b = hr[m + dy:H - m + dy, m + dx:W - m + dx]
    return psnr_y(np.ascontiguousarray(a), np.ascontiguousarray(b), border=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--order", default="RGB")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default="results/phase2/verify_init")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = eval_dataset(cfg, "div2k_valid")
    g = Upscaler("rrdb", cfg, a.ckpt, a.order)
    bic = Upscaler("bicubic", cfg)
    os.makedirs(a.out, exist_ok=True)
    report, tiles = [], []
    for i in range(a.n):
        s = ds[i]
        lr, hr = tensor_to_uint8(s["lr"]), tensor_to_uint8(s["hr"])
        sr, bc = g(lr), bic(lr)
        shifts = {f"{dy},{dx}": shifted_psnr(sr, hr, dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)}
        best = max(shifts, key=shifts.get)
        mean_diff = (sr.reshape(-1, 3).mean(0) - hr.reshape(-1, 3).mean(0)).tolist()
        report.append({"name": s["name"], "best_shift": best, "psnr_aligned": shifts["0,0"],
                       "psnr_best_other": max(v for k, v in shifts.items() if k != "0,0"),
                       "mean_rgb_diff_SR_minus_HR": mean_diff})
        print(report[-1])
        H, W = hr.shape[:2]
        y, x = H // 2 - 96, W // 2 - 96
        crop = lambda im: im[y:y + 192, x:x + 192]  # noqa: E731
        tiles.append(np.concatenate([crop(bc), crop(sr), crop(hr)], 1))
    fig = Image.fromarray(np.concatenate(tiles, 0))
    canvas = Image.new("RGB", (fig.width, fig.height + 20), "white")
    canvas.paste(fig, (0, 20))
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(["bicubic (MATLAB-style)", f"init RRDB_PSNR ({a.order})", "HR"]):
        d.text((j * 192 + 4, 4), t, fill="black")
    canvas.save(os.path.join(a.out, "crops.png"))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    ok = all(r["best_shift"] == "0,0" for r in report)
    print("aligned best in all images:", ok)


if __name__ == "__main__":
    main()
