"""Phase 5: apply the approved pilot selection rule (D22) to finished pilot runs. Reads only the run
logs (DIV2K val numbers); it never trains and never touches BSD100 / Urban100.

    python scripts/pilot_select.py --runs-root runs                 # pilot
    python scripts/pilot_select.py --runs-root runs --mode smoke    # M8 dry run: measurements only

Writes results/phase5/<mode>_selection.json and .md (or --out).

Rule (approved P4, P5): for each spectral arm separately, using the FINAL (4,000-iteration) DIV2K val
numbers of each run:
  qualifies  = LPIPS(run) <= LPIPS(pilot baseline) + 0.005      (inclusive)
  selected   = lowest RSE_HF among qualifying runs (exact tie: smaller λ);
               if none qualifies: lowest LPIPS (exact tie: smaller λ).
Widening (P6): if the selected λ is the smallest or largest λ tried for that arm, the next predefined
value beyond it is proposed (pilot.widen), at most pilot.max_extra_runs_per_arm extra runs per arm.
D_f collapse (P7, dual runs only): collapsed if ALL of
  mean d_f/loss over the last pilot.collapse.window_iters iterations < max_df_loss,
  mean(d_f/real_logit) - mean(d_f/fake_logit) over the same iterations > min_logit_gap,
  val RSE_HF or val LPIPS worse at the final validation than at the previous one.
A collapsed run is kept and reported, but it is not a candidate. Its λ_f is represented by the
separate recovery rerun (optim.lr_df = pilot.recovery_lr_df) if that rerun is not collapsed; if the
rerun is missing, the selection for the dual arm is NOT final; if the rerun also collapsed, that λ_f
is excluded.
"""
import argparse
import json
import os
import statistics
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from utils.runinfo import load_config  # noqa: E402

KEY = {"dual": "lambda_f", "spectral_loss": "lambda_fft"}
METRICS = ["psnr_y", "ssim_y", "lpips", "rse", "rse_hf", "rse_bias_hf", "haar_hf_err", "haar_hf_bias"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


def load_run(run_dir):
    info = read_jsonl(os.path.join(run_dir, "run_info.jsonl"))
    if not info or not os.path.exists(os.path.join(run_dir, "config.yaml")):
        return None
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
    ident = info[-1]["run_identity"]
    arm = ident["arm"]
    vals = sorted(read_jsonl(os.path.join(run_dir, "val_log.jsonl")), key=lambda v: v["stage_iter"])
    final = next((v for v in vals if v["stage_iter"] == ident["total_iters"]), None)
    prev = [v for v in vals if v["stage_iter"] < ident["total_iters"]]
    return {"name": os.path.basename(run_dir), "dir": run_dir, "stage": ident["stage"], "arm": arm,
            "total_iters": ident["total_iters"], "lambda": cfg["loss"][KEY[arm]] if arm in KEY else None,
            "lr_df": cfg["optim"]["lr_df"] if arm == "dual" else None,
            "finished": os.path.exists(os.path.join(run_dir, "final.json")),
            "final_val": final, "prev_val": prev[-1] if prev else None, "vals": vals,
            "train_log": read_jsonl(os.path.join(run_dir, "train_log.jsonl"))}


def collapse_check(run, c):
    """P7 condition for one dual run. Returns a dict with the three parts and 'collapsed'."""
    window = [r for r in run["train_log"] if r["stage_iter"] > run["total_iters"] - c["window_iters"]]
    if not window or run["final_val"] is None or run["prev_val"] is None:
        return {"collapsed": None, "reason": "not enough logs or validations to decide"}
    loss = statistics.fmean(r["d_f/loss"] for r in window)
    gap = statistics.fmean(r["d_f/real_logit"] - r["d_f/fake_logit"] for r in window)
    f, p = run["final_val"], run["prev_val"]
    worse = f["rse_hf"] > p["rse_hf"] or f["lpips"] > p["lpips"]
    parts = {"df_loss_mean": loss, "df_loss_low": loss < c["max_df_loss"],
             "logit_gap_mean": gap, "logits_saturated": gap > c["min_logit_gap"],
             "val_worse_than_previous": worse,
             "val_previous_iter": p["stage_iter"], "val_final_iter": f["stage_iter"]}
    parts["collapsed"] = parts["df_loss_low"] and parts["logits_saturated"] and worse
    return parts


def select(cands, base_lpips, margin):
    """cands: list of dicts with 'lambda', 'lpips', 'rse_hf'. Returns (selected, rule, rows)."""
    rows = [dict(c, qualifies=c["lpips"] <= base_lpips + margin) for c in cands]
    q = [r for r in rows if r["qualifies"]]
    if q:
        return min(q, key=lambda r: (r["rse_hf"], r["lambda"])), "lowest RSE_HF among qualifying runs", rows
    return min(rows, key=lambda r: (r["lpips"], r["lambda"])), "no run qualifies: lowest LPIPS", rows


def widening(selected_lam, tried, grid, widen, max_extra):
    """Next predefined value beyond an edge, or None. tried: all λ with a finished run."""
    extra_used = len([x for x in tried if x not in grid])
    for side, is_edge in (("below", selected_lam == min(tried)), ("above", selected_lam == max(tried))):
        if not is_edge:
            continue
        nxt = next((x for x in widen[side] if x not in tried), None)
        if nxt is None or extra_used >= max_extra:
            return {"edge": side, "next": None, "note": "edge, but widening exhausted (max extra runs reached)"}
        return {"edge": side, "next": nxt}
    return None


def speed_summary(runs):
    out = {}
    for r in runs:
        tl = r["train_log"][1:] or r["train_log"]  # first window includes start-up
        vals100 = [v for v in r["vals"] if "val_seconds" in v]
        out[r["name"]] = {
            "arm": r["arm"], "stage": r["stage"],
            "it_per_s_median": statistics.median([x["it_per_s"] for x in tl]) if tl else None,
            "peak_vram_GB_train": max((x["peak_vram_GB"] for x in r["train_log"] if "peak_vram_GB" in x),
                                      default=None),  # None on CPU
            "peak_vram_GB_incl_val": max((v["peak_vram_GB_so_far"] for v in r["vals"] if "peak_vram_GB_so_far" in v),
                                         default=None),
            "val_seconds_per_image": statistics.fmean(v["val_seconds"] / v["num_images"] for v in vals100)
            if vals100 else None}
    return out


def budget_estimate(cfg, speed):
    """Re-estimate of the final runs from MEASURED pilot numbers (an estimate, not a measurement)."""
    t = cfg["train"]
    by_arm = {}
    for s in speed.values():
        if s["it_per_s_median"]:
            by_arm.setdefault(s["arm"], []).append(s["it_per_s_median"])
    spi = [s["val_seconds_per_image"] for s in speed.values() if s["val_seconds_per_image"]]
    if not by_arm.get("baseline") or not spi:
        return None
    sec_img = statistics.fmean(spi)
    ips = {a: statistics.median(v) for a, v in by_arm.items()}
    s1 = t["stage1_iters"] / ips["baseline"]
    s2 = sum(t["stage2_iters"] / ips.get(a, ips["baseline"]) for a in ("baseline", "spectral_loss", "dual"))
    n_val = (t["stage1_iters"] // t["val_every"]) + 3 * (t["stage2_iters"] // t["val_every"]) if t["val_every"] else 0
    val = n_val * 100 * sec_img
    test_eval = 4 * 200 * sec_img  # 3 arms + external ESRGAN on BSD100 + Urban100 (similar per-image cost assumed)
    total_h = (s1 + s2 + val + test_eval) / 3600
    return {"assumes": {"stage1_iters": t["stage1_iters"], "stage2_iters": t["stage2_iters"],
                        "val_every": t["val_every"], "val_images": 100,
                        "test_eval_images": "200 per model, 4 models, same seconds per image as DIV2K val "
                                            "(an assumption: test images are smaller on average)"},
            "measured_it_per_s": ips, "measured_val_seconds_per_image": sec_img,
            "hours": {"stage1": s1 / 3600, "stage2_three_arms": s2 / 3600, "monitoring_validation": val / 3600,
                      "final_test_evaluation": test_eval / 3600, "total": total_h},
            "budget_hours": cfg["budget"]["final_t4_gpu_hours"],
            "within_budget": total_h <= cfg["budget"]["final_t4_gpu_hours"],
            "note": "estimate from measured pilot throughput; excludes session restarts and checkpoint copies"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--mode", choices=["pilot", "smoke"], default="pilot")
    ap.add_argument("--config", default=os.path.join(REPO, "configs/default.yaml"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    p = cfg["pilot"]
    root = os.path.join(a.runs_root, a.mode)
    runs = [r for r in (load_run(os.path.join(root, d)) for d in sorted(os.listdir(root))
                        if os.path.isdir(os.path.join(root, d)) and ".incomplete_" not in d) if r]
    speed = speed_summary(runs)
    rec = {"mode": a.mode, "runs_root": root, "runs": {}, "speed_and_memory_measured": speed}
    for r in runs:
        rec["runs"][r["name"]] = {k: r[k] for k in ("arm", "stage", "lambda", "lr_df", "total_iters", "finished")}
        rec["runs"][r["name"]]["final_val"] = r["final_val"]
        if r["arm"] == "dual" and r["stage"] == 2:
            rec["runs"][r["name"]]["collapse"] = collapse_check(r, p["collapse"])

    actions = []
    if a.mode == "pilot":
        s2 = [r for r in runs if r["stage"] == 2]
        base = next((r for r in s2 if r["arm"] == "baseline"), None)
        unfinished = [r["name"] for r in runs if not r["finished"] or r["final_val"] is None]
        rec["unfinished_runs"] = unfinished
        if base is None or base["final_val"] is None:
            rec["selection"] = None
            actions.append("pilot baseline not finished: no selection possible")
        else:
            base_lpips = base["final_val"]["lpips"]
            rec["baseline_final_lpips"] = base_lpips
            rec["selection"] = {}
            for arm, key in KEY.items():
                arm_runs = [r for r in s2 if r["arm"] == arm and r["final_val"] is not None]
                cands, status, excluded = [], "final", []
                for lam in sorted({r["lambda"] for r in arm_runs}):
                    orig = [r for r in arm_runs if r["lambda"] == lam and r["lr_df"] != p["recovery_lr_df"]]
                    rec_ = [r for r in arm_runs if r["lambda"] == lam and r["lr_df"] == p["recovery_lr_df"]]
                    use = orig[0] if orig else None
                    if arm == "dual" and use is not None:
                        cc = rec["runs"][use["name"]]["collapse"]
                        if cc["collapsed"] is None:
                            status = "not final"
                            actions.append(f"{use['name']}: collapse check undecided ({cc['reason']})")
                        elif cc["collapsed"]:
                            actions.append(f"{use['name']}: D_f COLLAPSED (P7). Original kept and reported.")
                            if not rec_:
                                use, status = None, "not final"
                                actions.append(f"run the recovery rerun: python scripts/run_pilot.py --mode pilot "
                                               f"--runs-root {a.runs_root} --recovery {lam}")
                            elif rec["runs"][rec_[0]["name"]]["collapse"]["collapsed"]:
                                use = None
                                excluded.append(lam)
                                actions.append(f"recovery rerun for λ_f={lam} also collapsed: λ_f={lam} excluded")
                            else:
                                use = rec_[0]
                    if use is not None:
                        v = use["final_val"]
                        cands.append({"lambda": lam, "run": use["name"], "lr_df": use["lr_df"],
                                      "lpips": v["lpips"], "rse_hf": v["rse_hf"]})
                if not cands:
                    rec["selection"][arm] = {"status": "not final", "reason": "no candidate runs"}
                    continue
                chosen, rule, rows = select(cands, base_lpips, p["lpips_margin"])
                tried = sorted({r["lambda"] for r in s2 if r["arm"] == arm})
                grid = p[f"{key}_grid"]
                w = widening(chosen["lambda"], tried, grid, p["widen"][key], p["max_extra_runs_per_arm"])
                if w and w.get("next") is not None:
                    status = "not final"
                    actions.append(f"{arm}: selected {key}={chosen['lambda']} is at the {w['edge']} edge; widen: "
                                   f"python scripts/run_pilot.py --mode pilot --runs-root {a.runs_root} "
                                   f"--add {arm}:{w['next']}")
                elif w:
                    actions.append(f"{arm}: {w['note']} ({key}={chosen['lambda']}); log as a deviation")
                rec["selection"][arm] = {"status": status, "selected": chosen, "rule_used": rule,
                                         "candidates": rows, "widening": w, "excluded_lambdas": excluded,
                                         "uses_recovery_lr_df": chosen["lr_df"] == p["recovery_lr_df"]}
        rec["budget_reestimate"] = budget_estimate(cfg, speed)
    rec["actions"] = actions

    out = a.out or os.path.join(REPO, "results", "phase5", f"{a.mode}_selection")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".json", "w") as f:
        json.dump(rec, f, indent=1)
    with open(out + ".md", "w") as f:
        f.write(report_md(rec))
    print(report_md(rec))


def report_md(rec):
    L = [f"# Phase 5 {rec['mode']}: selection report", "",
         "Generated by `scripts/pilot_select.py` from the run logs (DIV2K val only).", "",
         "## Runs (final DIV2K val)", "",
         "| Run | Arm | λ | lr_df | finished | PSNR-Y | SSIM-Y | LPIPS | RSE_HF | Haar err | D_f collapsed |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in rec["runs"].items():
        v = r["final_val"] or {}
        g = lambda k: f"{v[k]:.4f}" if k in v else "-"  # noqa: E731
        col = r.get("collapse", {}).get("collapsed", "-") if "collapse" in r else "-"
        L.append(f"| {n} | {r['arm']} | {r['lambda'] if r['lambda'] is not None else '-'} | "
                 f"{r['lr_df'] if r['lr_df'] is not None else '-'} | {r['finished']} | {g('psnr_y')} | {g('ssim_y')} | "
                 f"{g('lpips')} | {g('rse_hf')} | {g('haar_hf_err')} | {col} |")
    L += ["", "## Measured speed and memory", "", "| Run | it/s (median) | peak VRAM train (GB) | "
          "peak VRAM incl. val (GB) | val s/image |", "|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    for n, s in rec["speed_and_memory_measured"].items():
        L.append(f"| {n} | {f(s['it_per_s_median'])} | {f(s['peak_vram_GB_train'])} | "
                 f"{f(s['peak_vram_GB_incl_val'])} | {f(s['val_seconds_per_image'])} |")
    if rec.get("selection"):
        L += ["", "## Selection", ""]
        for arm, s in rec["selection"].items():
            if "selected" in s:
                L.append(f"- **{arm}: {s['status'].upper()}**: λ = {s['selected']['lambda']} (run {s['selected']['run']}, "
                         f"rule: {s['rule_used']}; baseline LPIPS {rec['baseline_final_lpips']:.4f})")
            else:
                L.append(f"- **{arm}: {s['status'].upper()}**: {s.get('reason')}")
    if rec.get("budget_reestimate"):
        b = rec["budget_reestimate"]
        L += ["", "## Budget re-estimate (ESTIMATE from measured pilot speed)", "",
              f"- total {b['hours']['total']:.1f} h vs budget {b['budget_hours']} h "
              f"({'within' if b['within_budget'] else 'OVER'}); parts: "
              + ", ".join(f"{k} {v:.1f} h" for k, v in b["hours"].items() if k != "total")]
    if rec["actions"]:
        L += ["", "## Actions", ""] + [f"- {x}" for x in rec["actions"]]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
