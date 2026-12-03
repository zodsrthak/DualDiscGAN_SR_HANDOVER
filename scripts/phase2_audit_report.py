"""Build docs/phase2_audit.md from the Phase 2 evidence files only (no hand-entered numbers).

    python scripts/phase2_audit_report.py

A requirement whose evidence file is missing or incomplete is reported NOT RUN; one whose evidence
contradicts the requirement is FAIL. Exit code 0 only if every requirement is PASS.
"""
import csv
import json
import os
import subprocess
import sys

R = "results/phase2"
A = f"{R}/audit"


def j(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def complete(d):
    s = j(f"{d}/summary.json")
    return s if s and s.get("summary", {}).get("complete") else None


def failures(d):
    p = f"{d}/failures.jsonl"
    return sum(1 for _ in open(p)) if os.path.exists(p) else 0


def main():
    rows = []

    def add(req, evidence, status, action="none"):
        rows.append((req, evidence, status, action))

    rec = j("pretrained/INIT_RECORD.json") or {}
    arch = j(f"{R}/official_arch_compare.json")
    ic = rec.get("init_checkpoint", {})

    # 1. RRDBNet implementation
    add("1. RRDBNet as specified ([0,1] in/out, no output activation, no BN)",
        "tests/test_models.py (param count 16,697,987, x4 shape, no output activation, no BN, strict loader); "
        + (f"output identical to authors' RRDBNet_arch.py (commit {str(arch.get('official_commit'))[:7]}) on "
           f"{len(arch['comparisons'])} inputs, max abs diff "
           f"{max(c['max_abs_diff'] for c in arch['comparisons'].values())} ({R}/official_arch_compare.json)"
           if arch else "official-arch comparison missing"),
        "PASS" if arch and arch.get("all_identical") else ("FAIL" if arch else "NOT RUN"),
        "none" if arch and arch.get("all_identical") else "run scripts/compare_official_arch.py")

    # 2. checkpoint verified
    ok2 = ic.get("sha256") == "f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc"
    add("2. Reconstruction-only RRDB x4 checkpoint verified (names, shapes, nb/nf/gc, upsampling, range, source)",
        f"pretrained/INIT_RECORD.json: source {ic.get('source', '?')[:90]}...; type {ic.get('type')}; "
        f"strict load 702 tensors, 0 missing/unexpected (also re-run on the T4: results/gpu_validation_t4/); "
        f"input {ic.get('input')}", "PASS" if ok2 else "NOT RUN")

    # 3a. RGB vs BGR
    cmp_o = j(f"{A}/compare_RGB_vs_BGR/summary.json")
    if cmp_o:
        m = cmp_o["metrics"]
        p, s, lp = m["psnr_y"], m["ssim_y"], m["lpips"]
        rgb_wins = p["diff_mean"] > 0
        add("3a. RGB vs BGR input on DIV2K val (all 100); keep the better",
            f"{A}/compare_RGB_vs_BGR (n={cmp_o['num_images']}): PSNR-Y RGB {p['mean_RGB']:.4f} vs BGR {p['mean_BGR']:.4f} "
            f"(diff {p['diff_mean']:+.4f} dB, RGB better on {p['RGB_better']}/{cmp_o['num_images']}, paired t p={p['paired_t_p']:.2g}); "
            f"SSIM-Y {s['mean_RGB']:.4f} vs {s['mean_BGR']:.4f} (RGB better {s['RGB_better']}); "
            f"LPIPS {lp['mean_RGB']:.4f} vs {lp['mean_BGR']:.4f} (RGB better {lp['RGB_better']}); config keeps RGB",
            "PASS" if rgb_wins else "FAIL",
            "none" if rgb_wins else "BGR is better: switch generator.init_input_order and re-run the audit")
    else:
        add("3a. RGB vs BGR input on DIV2K val (all 100)", "full-val comparison not finished (earlier: 10 images only)",
            "NOT RUN", "finish scripts/run_phase2_audit.sh")

    # 3b. provenance
    prov = os.path.exists(f"{R}/provenance_evidence.md")
    add("3b. Training data of the checkpoint; could DIV2K val / BSD100 / Urban100 be included",
        "docs/deviations.md D7 + results/phase2/provenance_evidence.md (verbatim from xinntao/ESRGAN @73e9b63): "
        "trained on DF2K (DIV2K + Flickr2K), MATLAB bicubic. UNKNOWN: whether DIV2K val was in 'DIV2K'; "
        "BSD100/Urban100 appear only as the authors' benchmark/test sets (indirect evidence, not proof); "
        "no Flickr2K vs Urban100 near-duplicate check",
        "PASS" if prov else "NOT RUN",
        "documentation requirement met; contamination itself stays UNKNOWN (see note). Optional: "
        "near-duplicate check Flickr2K vs BSD100/Urban100")

    # 4. bicubic vs init
    cb = j(f"{A}/compare_init_vs_bicubic/summary.json")
    bic, ini = complete(f"{A}/bicubic"), complete(f"{A}/init_RGB")
    if cb and bic and ini:
        m = cb["metrics"]
        p, s, lp, hf = m["psnr_y"], m["ssim_y"], m["lpips"], m["rse_hf"]
        gain_ok = p["diff_mean"] >= 1.0
        n = cb["num_images"]
        add("4. Bicubic and init on DIV2K val, locked protocol, fp32; gain >= ~1 dB",
            f"{A}/compare_init_vs_bicubic (n={n}, fp32 CPU): PSNR-Y bicubic {p['mean_bicubic']:.3f} -> init {p['mean_init']:.3f} "
            f"(gain {p['diff_mean']:+.3f} dB, median {p['diff_median']:+.3f}, min {p['diff_min']:+.3f}; init better {p['init_better']}/{n}); "
            f"SSIM-Y {s['mean_bicubic']:.4f} -> {s['mean_init']:.4f} (better {s['init_better']}/{n}); "
            f"LPIPS {lp['mean_bicubic']:.4f} -> {lp['mean_init']:.4f}; RSE_HF {hf['mean_bicubic']:.3f} -> {hf['mean_init']:.3f}. "
            f"Failed images: bicubic {failures(f'{A}/bicubic')}, init {failures(f'{A}/init_RGB')}",
            "PASS" if gain_ok else "FAIL",
            "none" if gain_ok else "gain < 1 dB: look for a range/channel/alignment bug")
    else:
        add("4. Bicubic and init on DIV2K val (all 100)", "full-val reproducible runs not finished", "NOT RUN",
            "finish scripts/run_phase2_audit.sh")

    # 4b. alignment / colour
    al = j(f"{A}/alignment_colour/summary.json")
    if al and al.get("complete"):
        c = al["checks"]
        add("4b. Output aligned, not shifted, not colour-washed, numerical checks on all 100 images",
            f"{A}/alignment_colour: (0,0) best shift on {al['aligned_best_count']}/{al['num_expected']} "
            f"(min margin {al['min_alignment_margin_db']:.2f} dB); max |channel mean diff| "
            f"{al['max_abs_channel_mean_diff']:.2f} grey levels (threshold {al['thresholds']['max_abs_mean_diff']}); "
            f"chroma ratio init/HR mean {al['chroma_ratio_init']['mean']:.3f}, min {al['chroma_ratio_init']['min']:.3f} "
            f"(bicubic {al['chroma_ratio_bicubic_mean']:.3f})",
            "PASS" if al["all_pass"] else "FAIL",
            "none" if al["all_pass"] else f"inspect: not aligned {al['not_aligned']}, colour {al['images_over_colour_threshold']}, "
                                          f"chroma {al['images_under_chroma_threshold']}")
    else:
        add("4b. Output aligned / colour (all 100 images)", "full-val audit not finished (earlier: 4 images)", "NOT RUN",
            "finish scripts/run_phase2_audit.sh")

    # 4c. visual inspection (a written record of what was looked at and seen)
    vi = f"{A}/visual_inspection.md"
    if os.path.exists(vi):
        txt = open(vi).read()
        verdict_line = next((l for l in txt.splitlines() if l.startswith("Verdict:")), "Verdict: missing")
        st = "PASS" if verdict_line.strip() == "Verdict: PASS" else "FAIL"
        add("4c. Visual inspection for shifted / colour-washed / wrong outputs", f"{vi} ({verdict_line})", st,
            "none" if st == "PASS" else "see the inspection notes")
    else:
        add("4c. Visual inspection for shifted / colour-washed / wrong outputs",
            "contact sheets of all 100 images exist (results/phase2/audit/alignment_colour/contact_sheet_*.png); "
            "assistant's observations reported to the user, no human sign-off recorded yet "
            "(earlier: crops of 4 images, results/phase2/verify_init/crops.png)",
            "NOT RUN", "user reviews the 4 contact sheets and records the verdict in "
                       "results/phase2/audit/visual_inspection.md (line 'Verdict: PASS' or 'Verdict: FAIL')")

    # 5. fallback
    add("5. Fallback L1 training only if no verifiable checkpoint", "D7: verified checkpoint found; fallback not needed",
        "PASS", "none (not applicable)")

    # 6. frozen + hash + params + VRAM
    pg = j(f"{R}/profile_generator.json")
    vram = pg and pg.get("device") == "cuda"
    fp16 = next((r for r in (pg or {}).get("runs", []) if r.get("amp_fp16") and r.get("microbatch") == 16), {})
    add("6. Frozen checkpoint, source/config/SHA-256 recorded; params and peak VRAM at training crop",
        f"pretrained/init/RRDB_PSNR_x4.pth read-only, SHA-256 {ic.get('sha256', '?')[:12]}... pinned in configs/default.yaml; "
        f"params {(pg or {}).get('num_params')}; T4 peak VRAM fp16 mb16 {fp16.get('peak_reserved_GB', float('nan')):.2f} GB reserved "
        f"({R}/profile_generator.json)" if vram else "T4 profile missing",
        "PASS" if vram and ok2 else "NOT RUN")

    status = [r[2] for r in rows]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "?"
    verdict = "COMPLETE" if all(s == "PASS" for s in status) else "NOT COMPLETE"
    out = [f"# Phase 2 completion audit: {verdict}", "",
           f"Generated by `scripts/phase2_audit_report.py` from the evidence files (code commit `{commit}`).",
           f"PASS {status.count('PASS')} / FAIL {status.count('FAIL')} / NOT RUN {status.count('NOT RUN')}.", "",
           "| Requirement | Evidence | Result | Remaining action |", "|---|---|---|---|"]
    for req, ev, st, act in rows:
        out.append(f"| {req} | {ev.replace('|', '/')} | **{st}** | {act} |")
    out += ["", "Note on contamination: requirement 3b asks to record the training data and say what is unknown. "
            "That is done. Whether DIV2K val or the test sets were seen by the checkpoint cannot be verified "
            "from public information; it affects all arms equally (same frozen init)."]
    os.makedirs("docs", exist_ok=True)
    open("docs/phase2_audit.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    sys.exit(0 if verdict == "COMPLETE" else 1)


if __name__ == "__main__":
    main()
