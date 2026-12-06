"""Phase 4, items 1 and 2: check our metrics against reference implementations.

PSNR / SSIM (studio Y, 4-px shave, SSIM 11x11 Gaussian sigma 1.5) are compared with:
  - BasicSR v1.4.2 calculate_psnr / calculate_ssim (test_y_channel=True, crop_border=4).
    BasicSR's Y conversion expects BGR input, so the images are flipped RGB -> BGR before the call.
  - scikit-image peak_signal_noise_ratio / structural_similarity on our studio-Y channel.
LPIPS (AlexNet) is compared with the lpips package's own input conversion (lpips.im2tensor).

Test images: the first --n DIV2K val images; SR = MATLAB-style bicubic, and the saved init SR
images from the Phase 2 audit if they exist (their pixel hash is checked first).

    git clone --depth 1 --branch v1.4.2 https://github.com/XPixelGroup/BasicSR /tmp/basicsr
    python scripts/check_metrics_reference.py --basicsr /tmp/basicsr
Writes results/phase4/metric_reference_check.json. Exit 1 if a difference is above its tolerance.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import eval_dataset  # noqa: E402
from metrics import LPIPSMetric, _y, psnr_y, shave, ssim_y, tensor_to_uint8  # noqa: E402
from utils.imresize import imresize  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402

# Largest allowed difference between our value and a reference value.
TOLERANCE = {"psnr_db": 1e-3, "ssim": 1e-4, "lpips": 1e-5}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_basicsr_metrics(root):
    """Load only BasicSR's metric files, without importing the whole package (which pulls in
    training code and extra dependencies). Small stand-in modules replace the package parts the
    metric files import."""
    color = load_module("basicsr.utils.color_util", f"{root}/basicsr/utils/color_util.py")

    registry = types.ModuleType("basicsr.utils.registry")

    class _Registry:
        def register(self):
            return lambda f: f

    registry.METRIC_REGISTRY = _Registry()
    utils = types.ModuleType("basicsr.utils")
    utils.bgr2ycbcr = color.bgr2ycbcr
    sys.modules.update({"basicsr": types.ModuleType("basicsr"), "basicsr.utils": utils,
                        "basicsr.utils.registry": registry, "basicsr.metrics": types.ModuleType("basicsr.metrics")})
    load_module("basicsr.metrics.metric_util", f"{root}/basicsr/metrics/metric_util.py")
    return load_module("basicsr.metrics.psnr_ssim", f"{root}/basicsr/metrics/psnr_ssim.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basicsr", required=True, help="path to a BasicSR v1.4.2 checkout")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="results/phase4/metric_reference_check.json")
    a = ap.parse_args()

    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    import lpips

    bsr = load_basicsr_metrics(a.basicsr)
    bsr_commit = subprocess.check_output(["git", "-C", a.basicsr, "rev-parse", "HEAD"], text=True).strip()
    cfg = load_config("configs/default.yaml")
    ds = eval_dataset(cfg, "div2k_valid")
    our_lpips = LPIPSMetric("alex")

    # saved init SR images from the Phase 2 audit (optional)
    init_dir = "results/phase2/audit/init_RGB"
    init_hash = {}
    if os.path.exists(f"{init_dir}/per_image.csv"):
        with open(f"{init_dir}/per_image.csv") as f:
            init_hash = {r["name"]: r["sr_sha256"] for r in csv.DictReader(f)}

    rows = []
    for i in range(a.n):
        sample = ds[i]
        name = sample["name"]
        lr, hr = tensor_to_uint8(sample["lr"]), tensor_to_uint8(sample["hr"])
        candidates = {"bicubic": imresize(lr, 4.0)}
        path = f"{init_dir}/images/{name}.png"
        if os.path.exists(path):
            sr = np.asarray(Image.open(path).convert("RGB"))
            if hashlib.sha256(np.ascontiguousarray(sr).tobytes()).hexdigest() == init_hash.get(name):
                candidates["init_sr"] = sr

        for method, sr in candidates.items():
            row = {"image": name, "method": method}

            # ours
            row["psnr_ours"] = psnr_y(sr, hr)
            row["ssim_ours"] = ssim_y(sr, hr)

            # BasicSR: expects BGR uint8, HWC
            sr_bgr, hr_bgr = sr[..., ::-1].copy(), hr[..., ::-1].copy()
            row["psnr_basicsr"] = float(bsr.calculate_psnr(sr_bgr, hr_bgr, crop_border=4, test_y_channel=True))
            row["ssim_basicsr"] = float(bsr.calculate_ssim(sr_bgr, hr_bgr, crop_border=4, test_y_channel=True))
            # for comparison only: the WRONG way (RGB passed as if it were BGR)
            row["psnr_basicsr_rgb_not_flipped"] = float(bsr.calculate_psnr(sr, hr, crop_border=4, test_y_channel=True))

            # scikit-image on our studio-Y channel (values 16..235, data range 255)
            y_sr = shave(_y(sr, "studio"), 4) * 255.0
            y_hr = shave(_y(hr, "studio"), 4) * 255.0
            row["psnr_skimage"] = float(peak_signal_noise_ratio(y_hr, y_sr, data_range=255))
            row["ssim_skimage"] = float(structural_similarity(y_hr, y_sr, data_range=255, gaussian_weights=True,
                                                              sigma=1.5, use_sample_covariance=False))

            # LPIPS: ours (to_lpips) vs the package's own conversion of uint8 images
            row["lpips_ours"] = our_lpips(sr, hr)
            with torch.no_grad():
                t_sr = lpips.im2tensor(shave(sr, 4))   # uint8 -> [-1, 1]
                t_hr = lpips.im2tensor(shave(hr, 4))
                row["lpips_package"] = float(our_lpips.fn(t_sr, t_hr).item())
            rows.append(row)
            print(json.dumps(row), flush=True)

    def max_diff(ours, ref):
        return max(abs(r[ours] - r[ref]) for r in rows)

    diffs = {"psnr_vs_basicsr_db": max_diff("psnr_ours", "psnr_basicsr"),
             "ssim_vs_basicsr": max_diff("ssim_ours", "ssim_basicsr"),
             "psnr_vs_skimage_db": max_diff("psnr_ours", "psnr_skimage"),
             "ssim_vs_skimage": max_diff("ssim_ours", "ssim_skimage"),
             "lpips_vs_package": max_diff("lpips_ours", "lpips_package"),
             "info_psnr_if_rgb_not_flipped_db": max_diff("psnr_ours", "psnr_basicsr_rgb_not_flipped")}
    checks = {"psnr_vs_basicsr": diffs["psnr_vs_basicsr_db"] <= TOLERANCE["psnr_db"],
              "ssim_vs_basicsr": diffs["ssim_vs_basicsr"] <= TOLERANCE["ssim"],
              "psnr_vs_skimage": diffs["psnr_vs_skimage_db"] <= TOLERANCE["psnr_db"],
              "ssim_vs_skimage": diffs["ssim_vs_skimage"] <= TOLERANCE["ssim"],
              "lpips_vs_package": diffs["lpips_vs_package"] <= TOLERANCE["lpips"]}
    record = {"settings": {"psnr_ssim": "studio Y (BT.601, MATLAB rgb2ycbcr), uint8 input, 4-px shave, "
                                         "data range 255; SSIM Gaussian 11x11, sigma 1.5, K1 0.01, K2 0.03, "
                                         "valid filtering",
                           "lpips": "AlexNet, lpips 0.1.4, version 0.1 weights, RGB in [-1, 1], 4-px shave"},
              "reference": {"basicsr": {"version": "v1.4.2", "commit": bsr_commit,
                                        "note": "BasicSR's Y conversion expects BGR; images were flipped RGB -> BGR"},
                            "skimage": "skimage.metrics on our studio-Y channel"},
              "tolerance": TOLERANCE, "num_rows": len(rows), "max_abs_diff": diffs, "checks": checks,
              "all_pass": all(checks.values()), "rows": rows, "env": env_info()}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(record, f, indent=1)
    print(json.dumps({"max_abs_diff": diffs, "checks": checks}, indent=1))
    sys.exit(0 if record["all_pass"] else 1)


if __name__ == "__main__":
    main()
