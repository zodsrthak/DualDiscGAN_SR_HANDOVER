"""Evaluate a method on a dataset with the locked protocol:
fp32 whole-image inference -> clamp -> round to uint8 -> PSNR/SSIM (studio Y, shave 4),
LPIPS (AlexNet, RGB), RSE / RSE_HF / RSE_bias_HF and the Haar HF energy error / bias
(full-range Y, shave 4).

    python evaluate.py --method bicubic --dataset div2k_valid --out results/val_bicubic
    python evaluate.py --method rrdb --ckpt pretrained/init/RRDB_PSNR_x4.pth --dataset div2k_valid \
        --out results/val_init

Writes <out>/per_image.csv and <out>/summary.json (mean and std over images), plus run.json (exact
command, full config, checkpoint SHA-256, git state, environment), dataset_manifest.csv (per-image
HR/LR SHA-256) and failures.jsonl. Rows are appended and fsync'ed per image; after an interruption,
re-run with --resume to skip finished images (refused if anything in the run identity changed).
Exit code 1 if any image failed or the run is incomplete.
BSD100 / Urban100 are TEST sets: they are refused unless docs/analysis_plan.md is committed in git
and --test-set-ok is passed.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time

import numpy as np
import torch

from data import eval_dataset
from metrics import LPIPSMetric, haar_hf, psnr_y, rse, ssim_y, tensor_to_uint8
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
        r.update(haar_hf(sr, hr))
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


def save_profiles(out_dir, name, m):
    """Save one image's radial profiles to <out_dir>/radial_profiles/<name>.npz (written to a temp
    file first, then renamed, so an interrupted run never leaves a half-written file)."""
    d = os.path.join(out_dir, "radial_profiles")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{name}.tmp.npz")
    np.savez(tmp, profile_sr=m["profile_sr"], profile_hr=m["profile_hr"], bin_edges=m["bin_edges"])
    os.replace(tmp, os.path.join(d, f"{name}.npz"))


def evaluate_resumable(up, ds, run, limit=None, lpips_fn=None, save_images=False, log=print,
                       save_radial_profiles=False):
    """Per-image, crash-safe version of evaluate(): each finished image is appended to
    run.csv_path at once; an exception on one image is recorded in failures.jsonl and the loop goes
    on. Returns (rows in dataset order, summary, failed names)."""
    n = min(len(ds), limit or len(ds))
    names = [ds.pairs[i][0] for i in range(n)]
    failed, t0 = [], time.time()
    for i in range(n):
        name = names[i]
        if name in run.done:
            continue
        try:
            s = ds[i]
            lr, hr = tensor_to_uint8(s["lr"]), tensor_to_uint8(s["hr"])
            sr = up(lr)
            r = {"name": name, "psnr_y": psnr_y(sr, hr), "ssim_y": ssim_y(sr, hr)}
            if lpips_fn is not None:
                r["lpips"] = lpips_fn(sr, hr)
            m = rse(sr, hr, return_profiles=save_radial_profiles)
            if save_radial_profiles:
                save_profiles(run.out, name, m)
            r.update({k: m[k] for k in ("rse", "rse_hf", "rse_bias_hf")})
            r.update(haar_hf(sr, hr))
            if save_images:
                from PIL import Image
                d = os.path.join(run.out, "images")
                os.makedirs(d, exist_ok=True)
                tmp = os.path.join(d, f".{name}.png.tmp")
                Image.fromarray(sr).save(tmp, format="PNG")
                os.replace(tmp, os.path.join(d, f"{name}.png"))
            r["sr_sha256"] = hashlib.sha256(np.ascontiguousarray(sr).tobytes()).hexdigest()
            run.add_row(r)
            log(f"[{i + 1}/{n}] {name} " + " ".join(f"{k}={v:.4f}" for k, v in r.items()
                                                    if isinstance(v, float)) + f"  ({time.time() - t0:.0f}s)")
        except Exception as e:  # recorded, never silently skipped
            run.add_failure(name, e)
            failed.append(name)
            log(f"[{i + 1}/{n}] {name} FAILED: {type(e).__name__}: {e}")
    rows = run.rows(names)
    keys = [k for k in (rows[0] if rows else {}) if isinstance(rows[0][k], float)]
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
               for k in keys}
    summary.update(num_images=len(rows), num_expected=n, failed_this_attempt=failed,
                   missing=[x for x in names if x not in run.done], complete=len(rows) == n)
    return rows, summary, failed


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
    ap.add_argument("--save-profiles", action="store_true",
                    help="also save each image's RSE radial profiles to <out>/radial_profiles/")
    ap.add_argument("--test-set-ok", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run in --out")
    ap.add_argument("--overwrite", action="store_true", help="delete earlier results in --out first")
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
    from utils.runrecord import ResumableRun, sha256_file, write_dataset_manifest
    ds = eval_dataset(cfg, a.dataset)
    n = min(len(ds), a.limit or len(ds))
    os.makedirs(a.out, exist_ok=True)
    ckpt_sha = sha256_file(a.ckpt) if a.ckpt else None
    exp = cfg["generator"].get("init_sha256")
    if a.ckpt and os.path.abspath(a.ckpt) == os.path.abspath(cfg["generator"]["init_checkpoint"]) and ckpt_sha != exp:
        raise SystemExit(f"init checkpoint SHA-256 {ckpt_sha} != pinned {exp}")
    tmp_dir = os.path.join(a.out, ".manifest_tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    man_sha, man_bad = write_dataset_manifest(tmp_dir, ds.pairs[:n], cfg["paths"]["data_root"])
    identity = {"method": a.method, "ckpt": a.ckpt, "ckpt_sha256": ckpt_sha, "input_order": a.input_order,
                "dataset": a.dataset, "num_images": n, "lpips": not a.no_lpips, "device": device,
                "dataset_manifest_sha256": man_sha, "save_profiles": a.save_profiles,
                "metric_set": "v2: psnr_y ssim_y lpips rse rse_hf rse_bias_hf haar_hf_err haar_hf_bias"}
    run = ResumableRun(a.out, identity, cfg, a.resume, a.overwrite,
                       extra={"dataset_files_not_matching_staged_manifest": man_bad})
    os.replace(os.path.join(tmp_dir, "dataset_manifest.csv"), os.path.join(a.out, "dataset_manifest.csv"))
    os.rmdir(tmp_dir)
    if man_bad:
        print(f"WARNING: {man_bad} dataset files do not match data/manifest.csv (see dataset_manifest.csv)")
    up = Upscaler(a.method, cfg, a.ckpt, a.input_order, device)
    lp = None if a.no_lpips else LPIPSMetric(cfg["eval"]["lpips_net"], device)
    print(f"{len(run.done)} of {n} images already done; computing {n - len([x for x in run.done])}", flush=True)
    _, summary, failed = evaluate_resumable(up, ds, run, a.limit, lp, a.save_images,
                                            log=lambda s: print(s, flush=True),
                                            save_radial_profiles=a.save_profiles)
    rec = {"method": a.method, "ckpt": a.ckpt, "input_order": a.input_order, "dataset": a.dataset,
           "summary": summary, "ckpt_sha256": ckpt_sha, "dataset_manifest_sha256": man_sha,
           "per_image_csv_sha256": sha256_file(run.csv_path) if os.path.exists(run.csv_path) else None,
           "env": env_info()}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        print(f"INCOMPLETE: {len(summary['missing'])} images missing (failed: {failed}); re-run with --resume")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
