"""Phase 4: validate the Haar HF energy error on DIV2K validation images ONLY (0801-0900).

BSD100 / Urban100 are never touched: the dataset is fixed to div2k_valid.

For each image, three SR inputs are scored against HR:
  - hr       : HR itself (must give error 0)
  - bicubic  : MATLAB-style bicubic x4 (recomputed; its pixel hash must match the Phase 2 audit run)
  - init_RGB : the saved Phase 2 init outputs (results/phase2/audit/init_RGB/images, hash-checked)

Pass criteria, fixed before running:
  V1  every image has finite values for every method and no image failed
  V2  HR vs HR gives haar_hf_err == 0 on every image
  V3  bicubic has haar_hf_bias < 0 on every image (bicubic removes high-frequency energy)
Descriptive only (no pass/fail): sign agreement and Spearman correlation with RSE_bias_HF / RSE_HF,
init vs bicubic counts, per-level energies.

    python scripts/validate_haar_div2k.py [--resume]
Writes results/phase4/haar_div2k_val/{per_image.csv, run.json, dataset_manifest.csv, summary.json}.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import eval_dataset  # noqa: E402
from metrics import haar_hf, rse, tensor_to_uint8  # noqa: E402
from utils.imresize import imresize  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402
from utils.runrecord import ResumableRun, sha256_file, write_dataset_manifest  # noqa: E402

DATASET = "div2k_valid"          # fixed: validation only
AUDIT = "results/phase2/audit"


def pixel_hash(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


def read_hashes(run_dir):
    with open(f"{run_dir}/per_image.csv") as f:
        return {r["name"]: r["sr_sha256"] for r in csv.DictReader(f)}


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase4/haar_div2k_val")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = load_config("configs/default.yaml")
    ds = eval_dataset(cfg, DATASET)
    n = len(ds)
    os.makedirs(a.out, exist_ok=True)
    man_sha, man_bad = write_dataset_manifest(a.out, ds.pairs, cfg["paths"]["data_root"])
    bic_hash, init_hash = read_hashes(f"{AUDIT}/bicubic"), read_hashes(f"{AUDIT}/init_RGB")
    identity = {"script": "validate_haar_div2k", "dataset": DATASET, "num_images": n,
                "dataset_manifest_sha256": man_sha, "methods": ["hr", "bicubic", "init_RGB"],
                "haar": {"levels": 2, "border": 4, "y": "full-range", "eps": 1e-10},
                "init_per_image_csv_sha256": sha256_file(f"{AUDIT}/init_RGB/per_image.csv"),
                "bicubic_per_image_csv_sha256": sha256_file(f"{AUDIT}/bicubic/per_image.csv")}
    run = ResumableRun(a.out, identity, cfg, a.resume, a.overwrite,
                       extra={"dataset_files_not_matching_staged_manifest": man_bad})

    names = [ds.pairs[i][0] for i in range(n)]
    for i, name in enumerate(names):
        if name in run.done:
            continue
        try:
            s = ds[i]
            lr, hr = tensor_to_uint8(s["lr"]), tensor_to_uint8(s["hr"])
            bic = imresize(lr, 4.0)
            if pixel_hash(bic) != bic_hash[name]:
                raise ValueError("bicubic output differs from the Phase 2 audit run")
            init = np.asarray(Image.open(f"{AUDIT}/init_RGB/images/{name}.png").convert("RGB"))
            if pixel_hash(init) != init_hash[name]:
                raise ValueError("saved init image hash differs from the Phase 2 audit run")
            row = {"name": name}
            for method, sr in (("hr", hr), ("bicubic", bic), ("init_RGB", init)):
                h = haar_hf(sr, hr, return_details=True)
                r = rse(sr, hr)
                row.update({f"{method}_haar_hf_err": h["haar_hf_err"], f"{method}_haar_hf_bias": h["haar_hf_bias"],
                            f"{method}_E1_sr": h["haar_energy_sr"][0], f"{method}_E2_sr": h["haar_energy_sr"][1],
                            f"{method}_rse_hf": r["rse_hf"], f"{method}_rse_bias_hf": r["rse_bias_hf"]})
            row["E1_hr"], row["E2_hr"] = h["haar_energy_hr"]
            run.add_row(row)
            print(f"[{i + 1}/{n}] {name} bicubic err {row['bicubic_haar_hf_err']:.3f} "
                  f"init err {row['init_RGB_haar_hf_err']:.3f}", flush=True)
        except Exception as e:
            run.add_failure(name, e)
            print(f"[{i + 1}/{n}] {name} FAILED: {e}", flush=True)

    rows = run.rows(names)
    col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    fails = sum(1 for _ in open(run.fail_path)) if os.path.exists(run.fail_path) else 0
    num_cols = [k for k in (rows[0] if rows else {}) if isinstance(rows[0][k], float)]
    complete = len(rows) == n
    checks = {
        "V1_all_finite_no_failures": complete and fails == 0 and all(np.isfinite(col(k)).all() for k in num_cols),
        "V2_hr_error_zero": complete and bool((col("hr_haar_hf_err") == 0).all()),
        "V3_bicubic_bias_negative": complete and bool((col("bicubic_haar_hf_bias") < 0).all()),
    }
    stats = {}
    for m in ("bicubic", "init_RGB"):
        err, bias = col(f"{m}_haar_hf_err"), col(f"{m}_haar_hf_bias")
        stats[m] = {"haar_hf_err": {"mean": float(err.mean()), "std": float(err.std()), "min": float(err.min()),
                                    "max": float(err.max())},
                    "haar_hf_bias": {"mean": float(bias.mean()), "std": float(bias.std()),
                                     "num_negative": int((bias < 0).sum())},
                    "energy_ratio_SR_over_HR_mean": float(np.exp(bias).mean()),
                    "sign_agreement_with_rse_bias_hf": int((np.sign(bias) == np.sign(col(f"{m}_rse_bias_hf"))).sum()),
                    "spearman_err_vs_rse_hf": spearman(err, col(f"{m}_rse_hf")),
                    "spearman_bias_vs_rse_bias_hf": spearman(bias, col(f"{m}_rse_bias_hf"))}
    d = col("init_RGB_haar_hf_err") - col("bicubic_haar_hf_err")
    summary = {"dataset": DATASET, "num_images": len(rows), "num_expected": n, "failures_logged": fails,
               "complete": complete, "checks": checks, "all_pass": all(checks.values()),
               "per_method": stats,
               "init_vs_bicubic": {"init_lower_err": int((d < 0).sum()), "mean_diff_err": float(d.mean())},
               "per_image_csv_sha256": sha256_file(run.csv_path), "dataset_manifest_sha256": man_sha,
               "env": env_info()}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("checks", "per_method", "init_vs_bicubic")}, indent=1))
    sys.exit(0 if summary["all_pass"] else 1)


if __name__ == "__main__":
    main()
