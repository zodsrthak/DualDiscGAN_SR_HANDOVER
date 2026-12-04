"""Visual-review aid (read-only on the audit evidence).

1. Rebuilds every [bicubic | SR | HR] centre-crop triplet from the SOURCE images (bicubic and init SR
   PNGs are hash-checked against the sr_sha256 in their per_image.csv; HR is read from DIV2K val)
   and checks it pixel-for-pixel against the corresponding cell of the committed contact sheets.
   This establishes the sheet layout from the pixels, not only from the code.
2. Writes labelled sheets (column labels Bicubic / SR (init RGB) / HR above every crop, image ID
   on every triplet, crops shown at 2x nearest-neighbour) to --out.

    python scripts/labelled_contact_sheets.py
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import eval_dataset  # noqa: E402
from metrics import tensor_to_uint8  # noqa: E402
from utils.runinfo import load_config  # noqa: E402

AUD = "results/phase2/audit"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def hashes(run):
    with open(f"{AUD}/{run}/per_image.csv") as f:
        return {r["name"]: r["sr_sha256"] for r in csv.DictReader(f)}


def load(run, name, exp):
    im = np.asarray(Image.open(f"{AUD}/{run}/images/{name}.png").convert("RGB"))
    if hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest() != exp:
        raise SystemExit(f"{run}/{name}: pixel hash mismatch")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase2/visual_review")
    ap.add_argument("--per-row", type=int, default=3)
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config("configs/default.yaml")
    ds = eval_dataset(cfg, "div2k_valid")
    names = [p[0] for p in ds.pairs]
    hb, hs = hashes("bicubic"), hashes("init_RGB")
    c = 128
    trip, report = {}, {"cells_checked": 0, "cells_identical": 0, "mismatches": [], "layout": {}}
    for i, n in enumerate(names):
        hr = tensor_to_uint8(ds[i]["hr"])
        bc, sr = load("bicubic", n, hb[n]), load("init_RGB", n, hs[n])
        H, W = hr.shape[:2]
        y, x = H // 2 - c // 2, W // 2 - c // 2
        trip[n] = [im[y:y + c, x:x + c] for im in (bc, sr, hr)]
    # 1. verify every cell of the committed sheets
    for p in range(0, len(names), 25):
        fn = f"contact_sheet_{names[p]}-{names[min(p + 24, len(names) - 1)]}.png"
        sheet = np.asarray(Image.open(f"{AUD}/alignment_colour/{fn}").convert("RGB"))
        report["layout"][fn] = {}
        for k, n in enumerate(names[p:p + 25]):
            r, col = divmod(k, 5)
            cell = sheet[r * c:(r + 1) * c, col * 3 * c:(col + 1) * 3 * c]
            ok = np.array_equal(cell, np.concatenate(trip[n], 1))
            report["cells_checked"] += 1
            report["cells_identical"] += ok
            if not ok:
                report["mismatches"].append(f"{fn} row {r + 1} col {col + 1} ({n})")
            report["layout"][fn][f"row{r + 1}"] = report["layout"][fn].get(f"row{r + 1}", []) + [n]
            # also make sure no position is swapped: left must differ from HR unless identical images
            report.setdefault("left_equals_bicubic", 0)
            report["left_equals_bicubic"] += np.array_equal(cell[:, :c], trip[n][0])
    # 2. labelled sheets
    os.makedirs(a.out, exist_ok=True)
    f_lab, f_id = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 24)
    s, gap, lab_h, id_h = c * a.scale, 8, 28, 34
    tw = 3 * s + 2 * gap
    for p in range(0, len(names), 25):
        grp = names[p:p + 25]
        rows = (len(grp) + a.per_row - 1) // a.per_row
        cw, ch = tw + 40, id_h + lab_h + s + 30
        canvas = Image.new("RGB", (a.per_row * cw + 20, rows * ch + 60), "white")
        d = ImageDraw.Draw(canvas)
        d.text((20, 15), f"DIV2K val {grp[0]}-{grp[-1]}: centre 128x128 crops shown at {a.scale}x. "
                         "Order in every triplet: Bicubic | SR (init RGB) | HR", font=f_lab, fill="black")
        for k, n in enumerate(grp):
            r, col = divmod(k, a.per_row)
            x0, y0 = 20 + col * cw, 60 + r * ch
            d.text((x0, y0), n, font=f_id, fill="black")
            for j, (lab, im) in enumerate(zip(("Bicubic", "SR (init RGB)", "HR (ground truth)"), trip[n])):
                xx = x0 + j * (s + gap)
                d.text((xx, y0 + id_h), lab, font=f_lab, fill=("#555", "#c00", "#060")[j])
                canvas.paste(Image.fromarray(im).resize((s, s), Image.NEAREST), (xx, y0 + id_h + lab_h))
        canvas.save(os.path.join(a.out, f"labelled_{grp[0]}-{grp[-1]}.png"))
    report["all_cells_identical"] = report["cells_identical"] == report["cells_checked"] == len(names)
    json.dump(report, open(os.path.join(a.out, "layout_check.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "layout"}, indent=1))
    for fn, rows in report["layout"].items():
        print(fn, {k: f"{v[0]}-{v[-1]}" for k, v in rows.items()})


if __name__ == "__main__":
    main()
