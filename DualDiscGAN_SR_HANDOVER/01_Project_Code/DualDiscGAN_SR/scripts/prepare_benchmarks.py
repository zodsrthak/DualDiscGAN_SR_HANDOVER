"""Normalise BSD100 / Urban100 into <root>/benchmark/<ds>/{HR, LR_bicubic/X4}.

Decision (docs/deviations.md D3): the downloaded BSD100 x4 LR could not be verified as a
MATLAB-bicubic x4 of the mod-4 HR (mean abs diff 1.6-4.4 grey levels, max ~40-58, at any
crop offset). Following the plan's rule ("otherwise one fixed MATLAB-style bicubic, antialiasing on,
for all of them") the LR for BOTH test sets is generated here with utils/imresize.py, from the HR
cropped bottom/right to a multiple of 4. The resizer is first validated against the official
DIV2K MATLAB-bicubic X4 LR; the run aborts if it does not reproduce it.

A JSON report with all checks is written to <root>/benchmark/staging_report.json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import mod_crop, read_rgb  # noqa: E402
from utils.imresize import imresize  # noqa: E402

SETS = ("BSD100", "Urban100")


def validate_resizer(root, n=10):
    """Compare imresize(modcrop(HR), 1/4) with the official DIV2K bicubic X4 LR."""
    hrs = sorted(glob.glob(os.path.join(root, "DIV2K/DIV2K_valid_HR/*.png")))[:n]
    out = []
    for h in hrs:
        stem = os.path.splitext(os.path.basename(h))[0]
        L = read_rgb(os.path.join(root, f"DIV2K/DIV2K_valid_LR_bicubic/X4/{stem}x4.png")).astype(int)
        M = imresize(mod_crop(read_rgb(h), 4), 0.25).astype(int)
        d = np.abs(M - L)
        out.append({"image": stem, "mean_abs": float(d.mean()), "max_abs": int(d.max()),
                    "frac_exact": float((d == 0).mean())})
    worst = max(r["mean_abs"] for r in out)
    if worst > 0.25:
        raise SystemExit(f"imresize does not reproduce DIV2K MATLAB bicubic (worst mean abs {worst})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./data")
    a = ap.parse_args()
    report = {"lr_generator": "utils/imresize.py (NumPy MATLAB-style bicubic, antialias on, a=-0.5)",
              "numpy_version": np.__version__,
              "pillow_version": Image.__version__,
              "hr_rule": "HR cropped bottom/right to multiple of 4, saved as PNG",
              "resizer_validation_vs_DIV2K_valid_official_LR": validate_resizer(a.root),
              "sets": {}}
    for ds in SETS:
        hr_src = sorted(glob.glob(os.path.join(a.root, "_raw", ds, "HR", "*", "*.png")))
        if len(hr_src) != 100:
            raise SystemExit(f"{ds}: expected 100 HR images, found {len(hr_src)}")
        hr_dir = os.path.join(a.root, "benchmark", ds, "HR")
        lr_dir = os.path.join(a.root, "benchmark", ds, "LR_bicubic", "X4")
        os.makedirs(hr_dir, exist_ok=True)
        os.makedirs(lr_dir, exist_ok=True)
        cropped, cmp = 0, []
        for h in hr_src:
            name = os.path.basename(h)
            H = read_rgb(h)
            Hm = mod_crop(H, 4)
            cropped += Hm.shape != H.shape
            L = imresize(Hm, 0.25)
            assert L.shape[:2] == (Hm.shape[0] // 4, Hm.shape[1] // 4)
            Image.fromarray(Hm).save(os.path.join(hr_dir, name))
            Image.fromarray(L).save(os.path.join(lr_dir, name))
            prov = glob.glob(os.path.join(a.root, "_raw", ds, "LR_x4", "*", name))
            if prov:
                P = read_rgb(prov[0]).astype(int)
                if P.shape == L.shape:
                    d = np.abs(P - L.astype(int))
                    cmp.append((float(d.mean()), int(d.max())))
        report["sets"][ds] = {
            "num_images": len(hr_src), "hr_mod4_cropped": cropped,
            "downloaded_LR_vs_generated": {
                "mean_of_mean_abs": float(np.mean([c[0] for c in cmp])) if cmp else None,
                "max_abs": int(max(c[1] for c in cmp)) if cmp else None, "n": len(cmp)},
            "source": f"huggingface.co/datasets/eugenesiow/{ds} (data/{ds}_HR.tar.gz)"}
        print(ds, report["sets"][ds])
    with open(os.path.join(a.root, "benchmark", "staging_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("resizer validation:", [(r["image"], round(r["mean_abs"], 3), r["max_abs"])
                                  for r in report["resizer_validation_vs_DIV2K_valid_official_LR"]])


if __name__ == "__main__":
    main()
