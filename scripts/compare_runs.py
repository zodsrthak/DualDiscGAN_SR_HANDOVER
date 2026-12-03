"""Paired per-image comparison of two COMPLETE evaluate.py runs on the same images.

    python scripts/compare_runs.py --a results/phase2/audit/init_RGB --b results/phase2/audit/init_BGR \
        --label-a RGB --label-b BGR --out results/phase2/audit/compare_RGB_vs_BGR

Writes <out>/per_image_diff.csv (a, b and a - b for every metric) and <out>/summary.json: means of
a and b, mean / median / min / max of a - b, how many images a is better on (direction-aware:
higher PSNR/SSIM, lower LPIPS/RSE/RSE_HF), a paired t-test and a Wilcoxon signed-rank test. Refuses
incomplete runs, different image sets, a different dataset manifest or different configs.
"""
import argparse
import csv
import json
import os
import shlex
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.runrecord import git_state, sha256_file  # noqa: E402

HIGHER_BETTER = {"psnr_y": True, "ssim_y": True, "lpips": False, "rse": False, "rse_hf": False}


def load(d):
    s = json.load(open(os.path.join(d, "summary.json")))
    r = json.load(open(os.path.join(d, "run.json")))
    if not s["summary"].get("complete"):
        raise SystemExit(f"{d}: run incomplete")
    with open(os.path.join(d, "per_image.csv")) as f:
        rows = {x["name"]: x for x in csv.DictReader(f)}
    return s, r, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", required=True)
    ap.add_argument("--label-b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sa, ra, A = load(a.a)
    sb, rb, B = load(a.b)
    for k in ("dataset", "dataset_manifest_sha256", "config_sha256", "lpips"):
        if ra["identity"][k] != rb["identity"][k]:
            raise SystemExit(f"runs differ in {k}: {ra['identity'][k]} vs {rb['identity'][k]}")
    if set(A) != set(B):
        raise SystemExit("runs cover different images")
    names = sorted(A)
    metrics = [m for m in HIGHER_BETTER if m in A[names[0]] and m in B[names[0]]]
    os.makedirs(a.out, exist_ok=True)
    rows, summ = [], {}
    for n in names:
        r = {"name": n}
        for m in metrics:
            va, vb = float(A[n][m]), float(B[n][m])
            r.update({f"{m}_{a.label_a}": va, f"{m}_{a.label_b}": vb, f"{m}_diff": va - vb})
        rows.append(r)
    with open(os.path.join(a.out, "per_image_diff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m in metrics:
        va = np.array([r[f"{m}_{a.label_a}"] for r in rows])
        vb = np.array([r[f"{m}_{a.label_b}"] for r in rows])
        d = va - vb
        better_a = int((d > 0).sum() if HIGHER_BETTER[m] else (d < 0).sum())
        better_b = int((d < 0).sum() if HIGHER_BETTER[m] else (d > 0).sum())
        nz = d[d != 0]
        summ[m] = {f"mean_{a.label_a}": float(va.mean()), f"mean_{a.label_b}": float(vb.mean()),
                   "diff_mean": float(d.mean()), "diff_std": float(d.std(ddof=1)),
                   "diff_median": float(np.median(d)), "diff_min": float(d.min()), "diff_max": float(d.max()),
                   f"{a.label_a}_better": better_a, f"{a.label_b}_better": better_b,
                   "ties": int((d == 0).sum()), "higher_is_better": HIGHER_BETTER[m],
                   "paired_t_p": float(stats.ttest_rel(va, vb).pvalue),
                   "wilcoxon_p": float(stats.wilcoxon(nz).pvalue) if len(nz) else None}
    rec = {"a": {"label": a.label_a, "dir": a.a, "per_image_csv_sha256": sha256_file(os.path.join(a.a, "per_image.csv")),
                 "identity": ra["identity"]},
           "b": {"label": a.label_b, "dir": a.b, "per_image_csv_sha256": sha256_file(os.path.join(a.b, "per_image.csv")),
                 "identity": rb["identity"]},
           "num_images": len(names), "diff": f"{a.label_a} - {a.label_b}", "metrics": summ,
           "command": " ".join(shlex.quote(x) for x in [sys.executable, *sys.argv]), "git": git_state()}
    json.dump(rec, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for m in metrics:
        s = summ[m]
        print(f"{m:8s} {a.label_a} {s[f'mean_{a.label_a}']:.4f}  {a.label_b} {s[f'mean_{a.label_b}']:.4f}  "
              f"diff {s['diff_mean']:+.4f} (median {s['diff_median']:+.4f}, min {s['diff_min']:+.4f}, max {s['diff_max']:+.4f})  "
              f"{a.label_a} better {s[f'{a.label_a}_better']}/{len(names)}  p_t={s['paired_t_p']:.2g}")


if __name__ == "__main__":
    main()
