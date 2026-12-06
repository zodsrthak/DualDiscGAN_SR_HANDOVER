"""Phase 2 audit: alignment and colour of the init on ALL DIV2K val images (no test sets).

Post-processes the SR images saved by the full-val evaluation runs (no new inference):
    python evaluate.py --method rrdb --ckpt pretrained/init/RRDB_PSNR_x4.pth --save-images \
        --out results/phase2/audit/init_RGB --resume
    python evaluate.py --method bicubic --save-images --out results/phase2/audit/bicubic --resume
    python scripts/audit_init_full.py --resume
Every SR image is checked against the sr_sha256 recorded by evaluate.py before use.

Per image:
- shift test: PSNR(Y) of SR vs HR at integer HR-pixel shifts in [-2, 2]^2; (0,0) must be best;
- colour: per-channel mean difference SR - HR (grey levels 0-255);
- saturation: mean chroma (per-pixel std over R,G,B) SR / HR; a colour wash gives a ratio well
  below 1 (bicubic given for reference);
- a centre crop [bicubic | init | HR] saved to tiles/, assembled into contact sheets at the end.
Resumable (per_image.csv appended per image, failures.jsonl, run.json); exit 1 if incomplete or if
any check fails.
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
from metrics import tensor_to_uint8  # noqa: E402
from scripts.verify_init import shifted_psnr  # noqa: E402
from utils.runrecord import ResumableRun, sha256_file  # noqa: E402
from utils.runinfo import env_info, load_config  # noqa: E402

# Pass thresholds (fixed before the run): aligned must win every shift; |channel mean diff| <= 2 grey
# levels; chroma ratio >= 0.9 (a wash would be well below; bicubic blur gives about 0.9-1.0).
MAX_ABS_MEAN_DIFF = 2.0
MIN_CHROMA_RATIO = 0.9


def chroma(im):
    return float(im.astype(np.float64).std(axis=2).mean())


def load_checked(run_dir, name, expected):
    im = np.asarray(Image.open(os.path.join(run_dir, "images", f"{name}.png")).convert("RGB"))
    h = hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
    if h != expected:
        raise ValueError(f"{run_dir}/images/{name}.png pixel hash {h} != recorded {expected}")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--init-run", default="results/phase2/audit/init_RGB")
    ap.add_argument("--bicubic-run", default="results/phase2/audit/bicubic")
    ap.add_argument("--out", default="results/phase2/audit/alignment_colour")
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--limit", type=int, help="first N images only (testing)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = eval_dataset(cfg, "div2k_valid")
    srcs = {}
    for tag, d in (("init", a.init_run), ("bicubic", a.bicubic_run)):
        s = json.load(open(os.path.join(d, "summary.json")))
        if not s["summary"].get("complete"):
            raise SystemExit(f"{d} is incomplete; finish it first")
        with open(os.path.join(d, "per_image.csv")) as f:
            srcs[tag] = {r["name"]: r["sr_sha256"] for r in csv.DictReader(f)}
        srcs[tag + "_csv_sha256"] = sha256_file(os.path.join(d, "per_image.csv"))
        srcs[tag + "_ckpt_sha256"] = s.get("ckpt_sha256")
    identity = {"init_run": a.init_run, "init_per_image_csv_sha256": srcs["init_csv_sha256"],
                "init_ckpt_sha256": srcs["init_ckpt_sha256"], "bicubic_run": a.bicubic_run,
                "bicubic_per_image_csv_sha256": srcs["bicubic_csv_sha256"], "crop": a.crop, "limit": a.limit,
                "thresholds": {"max_abs_mean_diff": MAX_ABS_MEAN_DIFF, "min_chroma_ratio": MIN_CHROMA_RATIO}}
    run = ResumableRun(a.out, identity, cfg, a.resume, a.overwrite)
    tdir = os.path.join(a.out, "tiles")
    os.makedirs(tdir, exist_ok=True)
    names = [p[0] for p in ds.pairs][:a.limit]
    for i, name in enumerate(names):
        if name in run.done:
            continue
        try:
            hr = tensor_to_uint8(ds[i]["hr"])
            sr = load_checked(a.init_run, name, srcs["init"][name])
            bc = load_checked(a.bicubic_run, name, srcs["bicubic"][name])
            if sr.shape != hr.shape or bc.shape != hr.shape:
                raise ValueError(f"shape mismatch SR {sr.shape} bicubic {bc.shape} HR {hr.shape}")
            shifts = {(dy, dx): shifted_psnr(sr, hr, dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)}
            best = max(shifts, key=shifts.get)
            md = sr.reshape(-1, 3).astype(np.float64).mean(0) - hr.reshape(-1, 3).astype(np.float64).mean(0)
            r = {"name": name, "best_shift": f"{best[0]},{best[1]}", "psnr_aligned": shifts[(0, 0)],
                 "alignment_margin_db": shifts[(0, 0)] - max(v for k, v in shifts.items() if k != (0, 0)),
                 "mean_diff_R": float(md[0]), "mean_diff_G": float(md[1]), "mean_diff_B": float(md[2]),
                 "chroma_ratio_init": chroma(sr) / max(chroma(hr), 1e-9),
                 "chroma_ratio_bicubic": chroma(bc) / max(chroma(hr), 1e-9)}
            H, W = hr.shape[:2]
            c = a.crop
            y, x = H // 2 - c // 2, W // 2 - c // 2
            Image.fromarray(np.concatenate([im[y:y + c, x:x + c] for im in (bc, sr, hr)], 1)).save(
                os.path.join(tdir, f"{name}.png"))
            run.add_row(r)
            print(json.dumps(r), flush=True)
        except Exception as e:  # recorded, never silently skipped
            run.add_failure(name, e)
            print(f"{name} FAILED: {type(e).__name__}: {e}", flush=True)
    rows = run.rows(names)
    complete = len(rows) == len(names)
    if complete:
        tiles = [np.asarray(Image.open(os.path.join(tdir, f"{n}.png"))) for n in names]
        for p in range(0, len(tiles), 25):  # 5 x 5 triplets per sheet
            chunk = tiles[p:p + 25] + [np.full_like(tiles[0], 255)] * max(0, 25 - len(tiles[p:p + 25]))
            grid = np.concatenate([np.concatenate(chunk[k * 5:(k + 1) * 5], 1) for k in range(5)], 0)
            Image.fromarray(grid).save(os.path.join(a.out, f"contact_sheet_{names[p]}-{names[min(p + 24, len(names) - 1)]}.png"))
    md = np.array([[r["mean_diff_R"], r["mean_diff_G"], r["mean_diff_B"]] for r in rows]) if rows else np.zeros((0, 3))
    cr = np.array([r["chroma_ratio_init"] for r in rows])
    summ = {"num_images": len(rows), "num_expected": len(names), "complete": complete,
            "missing": [n for n in names if n not in run.done],
            "aligned_best_count": sum(r["best_shift"] == "0,0" for r in rows),
            "not_aligned": [r["name"] for r in rows if r["best_shift"] != "0,0"],
            "min_alignment_margin_db": min((r["alignment_margin_db"] for r in rows), default=None),
            "max_abs_channel_mean_diff": float(np.abs(md).max()) if rows else None,
            "mean_channel_mean_diff_RGB": md.mean(0).tolist() if rows else None,
            "chroma_ratio_init": {"mean": float(cr.mean()), "min": float(cr.min()), "max": float(cr.max())} if rows else None,
            "chroma_ratio_bicubic_mean": float(np.mean([r["chroma_ratio_bicubic"] for r in rows])) if rows else None,
            "images_over_colour_threshold": [r["name"] for r in rows if max(abs(r["mean_diff_R"]), abs(r["mean_diff_G"]), abs(r["mean_diff_B"])) > MAX_ABS_MEAN_DIFF],
            "images_under_chroma_threshold": [r["name"] for r in rows if r["chroma_ratio_init"] < MIN_CHROMA_RATIO],
            "thresholds": identity["thresholds"],
            "per_image_csv_sha256": sha256_file(run.csv_path) if os.path.exists(run.csv_path) else None,
            "env": env_info()}
    summ["checks"] = {"alignment_all_images": complete and summ["aligned_best_count"] == len(names),
                      "colour_shift_within_threshold": complete and not summ["images_over_colour_threshold"],
                      "no_colour_wash": complete and not summ["images_under_chroma_threshold"]}
    summ["all_pass"] = all(summ["checks"].values())
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "env"}, indent=1))
    sys.exit(0 if summ["all_pass"] else 1)


if __name__ == "__main__":
    main()
