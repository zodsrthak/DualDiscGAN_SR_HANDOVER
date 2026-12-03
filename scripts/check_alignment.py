"""Save an alignment image from the REAL training loader: for several samples show
[bicubic-upsampled LR crop | HR crop | |difference| x4], and print PSNR(bicubic-up(LR), HR) for the
aligned crop vs HR shifted by +-1 LR pixel (+-4 HR px). Aligned must be clearly best.

    python scripts/check_alignment.py --out docs/figures/alignment.png
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import augment_pair, build_train_dataset, make_train_loader  # noqa: E402
from utils.runinfo import load_config  # noqa: E402


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def upsample(lr):  # bicubic x4 (torch, align_corners=False -> matches pixel-centre convention)
    return F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)


def shift_test(ds, k):
    """PSNR of bicubic-up(LR crop) vs HR crop at offsets of (dy,dx) LR pixels (no augmentation)."""
    idx = ds.image_index(k)
    hr, lr = ds.store.get(idx)
    y, x, _ = ds.sample_spec(k, lr.shape[:2])
    y, x = max(1, min(y, lr.shape[0] - 34)), max(1, min(x, lr.shape[1] - 34))
    lr_c = torch.from_numpy(np.asarray(lr[y:y + 32, x:x + 32]).transpose(2, 0, 1).copy()).float()[None] / 255
    up = upsample(lr_c)
    out = {}
    for dy, dx in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        Y, X = 4 * (y + dy), 4 * (x + dx)
        hr_c = torch.from_numpy(np.asarray(hr[Y:Y + 128, X:X + 128]).transpose(2, 0, 1).copy()).float()[None] / 255
        out[(dy, dx)] = psnr(up, hr_c)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="docs/figures/alignment.png")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_train_dataset(cfg, limit=cfg["data"]["pilot_num_images"])
    batch = next(iter(make_train_loader(cfg, 0, 1, dataset=ds, num_workers=0)))

    rows = []
    for i in range(a.n):
        up = upsample(batch["lr"][i:i + 1])[0]
        hr = batch["hr"][i]
        diff = ((up - hr).abs() * 4).clamp(0, 1)
        row = torch.cat([up, hr, diff], dim=2)
        rows.append(row)
        print(f"sample k={batch['k'][i].item():3d} img={batch['img'][i].item():3d} "
              f"origin(LR)={batch['origin'][i].tolist()} flags(h,v,rot)={batch['flags'][i].tolist()} "
              f"PSNR(bicubic-up LR, HR)={psnr(up, hr):.2f} dB")
    grid = torch.cat(rows, dim=1)
    img = Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    img = img.resize((img.width * 2, img.height * 2), Image.NEAREST)
    canvas = Image.new("RGB", (img.width, img.height + 24), "white")
    canvas.paste(img, (0, 24))
    d = ImageDraw.Draw(canvas)
    for j, t in enumerate(["bicubic x4 of LR crop (32->128)", "HR crop (128)", "|diff| x4"]):
        d.text((j * 256 + 6, 6), t, fill="black")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    canvas.save(a.out)
    print(f"saved {a.out}")

    print("\nshift test: PSNR(bicubic-up LR, HR shifted by (dy,dx) LR px); aligned must be best")
    wins = 0
    for k in range(20):
        r = shift_test(ds, k)
        best = max(r, key=r.get)
        wins += best == (0, 0)
        if k < 5:
            print("  k=%2d " % k + "  ".join(f"{o}:{v:5.2f}" for o, v in r.items()))
    print(f"aligned offset was best in {wins}/20 samples")


if __name__ == "__main__":
    main()
