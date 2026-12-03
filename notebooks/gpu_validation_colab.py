# %% [markdown]
# # DualDiscGAN_SR: Phase 2 + Phase 3 GPU validation (T4)
#
# **Before you start:**
# 1. Upload `DualDiscGAN_SR_code.zip` to Google Drive: `MyDrive/DualDiscGAN_SR/DualDiscGAN_SR_code.zip`.
# 2. Runtime → Change runtime type → **T4 GPU**.
# 3. Runtime → **Run all**, and authorize Google Drive when asked.
#
# The pipeline:
# - stops safely if there is no CUDA GPU or the GPU is not a T4;
# - never uses CPU results in place of GPU results;
# - never skips a failed check silently.
#
# Results, logs and a PASS / FAIL / NOT RUN report go to
# `MyDrive/DualDiscGAN_SR/gpu_validation/<UTC timestamp>/` and are rewritten after every step.
# Expected run time is about 30-45 minutes.
#
# If any check is not PASS, the last cell raises an error so the run visibly ends in failure.
# Everything runs in subprocesses; this notebook never imports torch itself.

# %%
# ---- configuration and helpers (standard library only) --------------------------------------
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

EXPECTED_COMMIT = "__FILL_AT_BUILD__"  # set by scripts/build_colab_bundle.py
ZIP_NAME = "DualDiscGAN_SR_code.zip"
FP16_STEPS = 200

# Local-test hooks (NOT used in Colab): DDGAN_LOCAL_DRIVE replaces Google Drive with a folder.
# DDGAN_TEST_BYPASS_GPU_GATE=1 lets a GPU-less machine continue past the gates so that the rest of
# the pipeline can be tested; the gate checks are still recorded as FAIL and no GPU check can PASS.
LOCAL_DRIVE = os.environ.get("DDGAN_LOCAL_DRIVE")
BYPASS_GATE = os.environ.get("DDGAN_TEST_BYPASS_GPU_GATE") == "1"
CONTENT = Path(os.environ.get("DDGAN_CONTENT_DIR", "/content"))
DRIVE_PROJECT = Path(LOCAL_DRIVE) if LOCAL_DRIVE else Path("/content/drive/MyDrive/DualDiscGAN_SR")
PROJ = CONTENT / "DualDiscGAN_SR"
RUN_ID = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT = CONTENT / "gpu_validation_local" / RUN_ID  # moved to Drive once it is mounted
DRIVE_OUT = DRIVE_PROJECT / "gpu_validation" / RUN_ID
DRIVE_READY = False

CHECKS = {}  # name -> dict(phase, description, status, detail)
for name, phase, desc in [
    ("gpu_is_t4", "env", "CUDA GPU present and it is a Tesla T4 (nvidia-smi)"),
    ("drive_zip_found", "env", f"Google Drive mounted and {ZIP_NAME} found"),
    ("zip_commit_verified", "env", "ZIP commit == EXPECTED_COMMIT; required files present"),
    ("project_extracted", "env", "Project extracted to local disk"),
    ("deps_installed", "env", "pip install -r requirements.txt succeeded"),
    ("deps_match_pins", "env", "Installed versions equal the pins in requirements.txt"),
    ("torch_cuda_t4", "env", "torch sees CUDA, device is a T4, torch==2.6.0, fp16 matmul works"),
    ("pretrained_sha256_verified", "phase2", "Init + external ESRGAN downloaded, SHA-256 verified"),
    ("init_strict_load", "phase2", "Frozen init loads strictly into RRDBNet (no missing/unexpected keys)"),
    ("unit_tests_quick_suite", "phase3", "pytest -m 'not slow': 0 failures, 0 errors"),
    ("p2_generator_vram_profile", "phase2", "Generator params + peak VRAM at training crop, fp16 and fp32, on CUDA"),
    ("p3_step_profile_all_arms", "phase3", "Full training step profiled on CUDA for baseline, spectral_loss, dual"),
    ("p3_microbatch_selected", "phase3", "A microbatch fits all arms within 85% of GPU memory"),
    ("p3_fft_fp32_under_autocast", "phase3", "spectral FFT stays float32 under CUDA fp16 autocast"),
    ("p3_grad_flow_cuda_amp", "phase3", "Gradients reach SR through D_f and L_spec on CUDA (finite, non-zero)"),
    ("p3_fp16_200_baseline", "phase3", f"{FP16_STEPS} real CUDA fp16 steps, full size, baseline arm"),
    ("p3_fp16_200_spectral_loss", "phase3", f"{FP16_STEPS} real CUDA fp16 steps, full size, spectral_loss arm"),
    ("p3_fp16_200_dual", "phase3", f"{FP16_STEPS} real CUDA fp16 steps, full size, dual arm"),
    ("results_saved_to_drive", "env", "All result JSONs copied to Drive and SHA-256 verified"),
]:
    CHECKS[name] = {"phase": phase, "description": desc, "status": "NOT RUN", "detail": ""}
KEY_NUMBERS = {}


class PipelineStopped(Exception):
    pass


def out_dirs():
    return [OUT] + ([DRIVE_OUT] if DRIVE_READY else [])


def write_report():
    """status.json + REPORT.md, rewritten after every step (locally and on Drive once mounted)."""
    status = {"run_id": RUN_ID, "expected_commit": EXPECTED_COMMIT, "bypass_gpu_gate_test_mode": BYPASS_GATE,
              "checks": CHECKS, "key_numbers": KEY_NUMBERS,
              "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    counts = {s: sum(c["status"] == s for c in CHECKS.values()) for s in ("PASS", "FAIL", "NOT RUN")}
    verdict = "PASS" if counts["PASS"] == len(CHECKS) else ("FAIL" if counts["FAIL"] else "INCOMPLETE")
    status["verdict"] = verdict
    lines = [f"# GPU validation report: {verdict}", "",
             f"- Run: `{RUN_ID}`  |  expected commit: `{EXPECTED_COMMIT}`",
             f"- PASS {counts['PASS']} / FAIL {counts['FAIL']} / NOT RUN {counts['NOT RUN']} (of {len(CHECKS)})"]
    if BYPASS_GATE:
        lines.append("- **TEST MODE (GPU gate bypassed): this run is NOT a valid GPU validation.**")
    lines += ["", "| # | Check | Phase | Status | Detail |", "|---|---|---|---|---|"]
    for i, (n, c) in enumerate(CHECKS.items(), 1):
        det = str(c["detail"]).replace("|", "/").replace("\n", " ")[:300]
        lines.append(f"| {i} | `{n}`: {c['description']} | {c['phase']} | **{c['status']}** | {det} |")
    if KEY_NUMBERS:
        lines += ["", "## Key numbers", "", "```json", json.dumps(KEY_NUMBERS, indent=2), "```"]
    for d in out_dirs():
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps(status, indent=2))
        (d / "REPORT.md").write_text("\n".join(lines) + "\n")
    return verdict, counts


def set_check(name, status, detail=""):
    assert status in ("PASS", "FAIL", "NOT RUN"), status
    CHECKS[name]["status"], CHECKS[name]["detail"] = status, detail
    print(f"[{status}] {name}: {detail}")
    write_report()


def stop(reason):
    """Critical failure: mark everything still pending as NOT RUN (with the reason), save, halt Run all."""
    for c in CHECKS.values():
        if c["status"] == "NOT RUN" and not c["detail"]:
            c["detail"] = f"not run: pipeline stopped ({reason})"
    write_report()
    print_table()
    raise PipelineStopped(f"STOPPED SAFELY: {reason}. Report: {(DRIVE_OUT if DRIVE_READY else OUT) / 'REPORT.md'}")


def print_table():
    print("\n" + "=" * 100)
    for i, (n, c) in enumerate(CHECKS.items(), 1):
        print(f"{i:2d}. {c['status']:8s} {n:30s} {str(c['detail'])[:120]}")
    print("=" * 100)


def run_cmd(step, cmd, cwd=None):
    """Run a subprocess, stream its output to this cell and to logs/<step>.log. Returns the exit code."""
    log_dirs = [d / "logs" for d in out_dirs()]
    for d in log_dirs:
        d.mkdir(parents=True, exist_ok=True)
    files = [open(d / f"{step}.log", "w") for d in log_dirs]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    header = f"$ {' '.join(map(str, cmd))}\n"
    print(header, end="")
    for f in files:
        f.write(header)
    try:
        p = subprocess.Popen([str(c) for c in cmd], cwd=cwd or PROJ, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        for line in p.stdout:
            print(line, end="")
            for f in files:
                f.write(line)
                f.flush()
        rc = p.wait()
    except FileNotFoundError as e:
        rc = 127
        for f in files:
            f.write(f"{e}\n")
        print(e)
    for f in files:
        f.write(f"\n[exit code {rc}]\n")
        f.close()
    return rc


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(rel):
    p = PROJ / rel
    return json.loads(p.read_text()) if p.exists() else None


def save_result(rel):
    """Copy a result file to Drive right away (so a later crash cannot lose it)."""
    src = PROJ / rel
    if src.exists():
        for d in out_dirs():
            dst = d / "results" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def py(code):
    """Run a Python snippet in a subprocess inside the project; return (rc, parsed last-line JSON or None)."""
    r = subprocess.run([sys.executable, "-c", code], cwd=PROJ, capture_output=True, text=True)
    out = None
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return r.returncode, out, r.stdout[-2000:] + r.stderr[-3000:]


print("run id:", RUN_ID, "| expected commit:", EXPECTED_COMMIT, "| test mode:", bool(LOCAL_DRIVE), BYPASS_GATE)
write_report()

# %%
# ---- 1. GPU gate: CUDA GPU present and it is a T4 ----------------------------------------
try:
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=60)
    smi = r.stdout.strip() if r.returncode == 0 else ""
    err = r.stderr.strip()
except (FileNotFoundError, subprocess.TimeoutExpired) as e:
    smi, err = "", str(e)
KEY_NUMBERS["nvidia_smi"] = smi or None
if not smi:
    set_check("gpu_is_t4", "FAIL", f"no NVIDIA GPU visible (nvidia-smi: {err or 'no output'}). "
              "Select Runtime > Change runtime type > T4 GPU, then Run all again.")
    if not BYPASS_GATE:
        stop("no CUDA GPU")
elif "T4" not in smi:
    set_check("gpu_is_t4", "FAIL", f"GPU is not a T4: {smi}. The plan's measurements must come from a T4.")
    if not BYPASS_GATE:
        stop("GPU is not a T4")
else:
    set_check("gpu_is_t4", "PASS", smi)

# %%
# ---- 2. Google Drive + project ZIP ------------------------------------------------------
if not LOCAL_DRIVE:
    from google.colab import drive  # noqa: E402
    drive.mount("/content/drive")
zip_path = DRIVE_PROJECT / ZIP_NAME
if not zip_path.exists():
    set_check("drive_zip_found", "FAIL", f"{zip_path} not found. Upload {ZIP_NAME} to MyDrive/DualDiscGAN_SR/")
    stop("project ZIP missing on Drive")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
if OUT.exists():  # move anything written before the mount
    shutil.copytree(OUT, DRIVE_OUT, dirs_exist_ok=True)
DRIVE_READY = True
set_check("drive_zip_found", "PASS", f"{zip_path} ({zip_path.stat().st_size:,} bytes); results -> {DRIVE_OUT}")

# %%
# ---- 3. verify the ZIP commit and extract to LOCAL disk ----------------------------------
REQUIRED_FILES = ["configs/default.yaml", "configs/spectral_stats.json", "requirements.txt", "models.py",
                  "losses.py", "trainer.py", "train.py", "metrics.py", "evaluate.py",
                  "scripts/fetch_pretrained.sh", "scripts/profile_generator.py", "scripts/profile_step.py",
                  "scripts/gpu_check.py", "docs/phase3_status.md", "tests/test_phase3.py"]
with zipfile.ZipFile(zip_path) as z:
    zip_commit = z.comment.decode(errors="replace").strip()
    names = set(z.namelist())
    missing = [f for f in REQUIRED_FILES if f not in names]
    KEY_NUMBERS["zip"] = {"commit": zip_commit, "sha256": sha256(zip_path), "files": len(names)}
    if EXPECTED_COMMIT.startswith("__"):
        set_check("zip_commit_verified", "FAIL", "notebook was not built by scripts/build_colab_bundle.py")
        stop("unbuilt notebook")
    if zip_commit != EXPECTED_COMMIT or missing:
        set_check("zip_commit_verified", "FAIL",
                  f"ZIP commit {zip_commit or '<none>'} != expected {EXPECTED_COMMIT}; missing files: {missing}. "
                  "Upload the ZIP that was delivered together with this notebook.")
        stop("wrong project ZIP")
    set_check("zip_commit_verified", "PASS", f"commit {zip_commit}, {len(names)} entries, required files present")
    if PROJ.exists():
        shutil.rmtree(PROJ)
    PROJ.mkdir(parents=True)
    z.extractall(PROJ)
bad = [n for n in names if not n.endswith("/") and not (PROJ / n).exists()]
if bad:
    set_check("project_extracted", "FAIL", f"{len(bad)} files missing after extraction, e.g. {bad[:3]}")
    stop("extraction failed")
# Remove result files that ship in the ZIP (e.g. the Phase 2 CPU timing JSON), so only files written
# by THIS run's GPU scripts can be read or copied to Drive.
for rel in ["results/phase2/profile_generator.json", "results/phase3/profile_step.json",
            "results/phase3/gpu_check.json"]:
    (PROJ / rel).unlink(missing_ok=True)
set_check("project_extracted", "PASS", f"{PROJ} (stale result JSONs from the ZIP removed)")

# %%
# ---- 4. dependencies: install, verify pins, verify torch + CUDA ----------------------------
rc = run_cmd("pip_install", [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
if rc != 0:
    set_check("deps_installed", "FAIL", f"pip exit code {rc} (see logs/pip_install.log)")
    stop("dependency installation failed")
set_check("deps_installed", "PASS", "pip exit code 0 (dependency-conflict warnings about unrelated Colab packages are expected)")
run_cmd("pip_freeze", [sys.executable, "-m", "pip", "freeze"])

rc, res, out = py(r"""
import json, re
from importlib.metadata import version, PackageNotFoundError
pins = {}
for line in open('requirements.txt'):
    line = line.split('#')[0].strip()
    if '==' in line:
        n, v = line.split('==', 1); pins[n.strip()] = v.strip()
got = {}
for n in pins:
    try: got[n] = version(n)
    except PackageNotFoundError: got[n] = None
bad = {n: [pins[n], got[n]] for n in pins if got[n] is None or got[n].split('+')[0] != pins[n]}
print(json.dumps({'pins': pins, 'installed': got, 'mismatch': bad}))
""")
if res is None:
    set_check("deps_match_pins", "FAIL", f"version check crashed: {out[-500:]}")
    stop("version check failed")
KEY_NUMBERS["installed_versions"] = res["installed"]
if res["mismatch"]:
    set_check("deps_match_pins", "FAIL", f"mismatch {{pkg: [pinned, installed]}}: {res['mismatch']}")
    stop("installed versions differ from the pins")
set_check("deps_match_pins", "PASS", f"{len(res['pins'])} packages match the pins")

rc, res, out = py(r"""
import json, torch
r = {'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available()}
if r['cuda_available']:
    r['device'] = torch.cuda.get_device_name(0)
    r['capability'] = list(torch.cuda.get_device_capability(0))
    r['total_GB'] = torch.cuda.get_device_properties(0).total_memory / 1e9
    r['cudnn'] = torch.backends.cudnn.version()
    a = torch.randn(256, 256, device='cuda', dtype=torch.float16)
    r['fp16_matmul_finite'] = bool(torch.isfinite(a @ a).all())
print(json.dumps(r))
""")
KEY_NUMBERS["torch_cuda"] = res
if (res is None or not res.get("cuda_available") or "T4" not in res.get("device", "")
        or not res["torch"].startswith("2.6.0") or not res.get("fp16_matmul_finite")):
    set_check("torch_cuda_t4", "FAIL", f"{res or out[-500:]}")
    if not BYPASS_GATE:
        stop("torch cannot use a T4")
else:
    set_check("torch_cuda_t4", "PASS", f"torch {res['torch']} CUDA {res['cuda_build']} on {res['device']} "
              f"({res['total_GB']:.1f} GB, sm_{res['capability'][0]}{res['capability'][1]})")

# %%
# ---- 5. pretrained checkpoints (Phase 2) ----------------------------------------------------
rc = run_cmd("fetch_pretrained", ["bash", "scripts/fetch_pretrained.sh"])
if rc != 0:
    set_check("pretrained_sha256_verified", "FAIL", f"fetch_pretrained.sh exit {rc} (download or SHA-256 mismatch)")
else:
    set_check("pretrained_sha256_verified", "PASS", "init f372b59f… and external 65fece06… verified by SHA-256")

rc, res, out = py(r"""
import json
from models import build_generator, load_verified_init
from utils.runinfo import load_config
cfg = load_config('configs/default.yaml')
rep = load_verified_init(build_generator(cfg), cfg['generator']['init_checkpoint'])
print(json.dumps({k: rep[k] for k in ('num_tensors', 'num_params', 'missing_keys', 'unexpected_keys', 'shape_mismatches', 'inferred_arch')}))
""")
if rc == 0 and res and not res["missing_keys"] and not res["unexpected_keys"] and not res["shape_mismatches"]:
    set_check("init_strict_load", "PASS", f"{res['num_tensors']} tensors, {res['num_params']:,} params, arch {res['inferred_arch']}")
else:
    set_check("init_strict_load", "FAIL", (res and json.dumps(res)) or out[-600:])

# %%
# ---- 6. quick unit-test suite on this machine -------------------------------------------------
junit = OUT / "pytest_junit.xml"
rc = run_cmd("pytest_quick", [sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-m", "not slow",
                              "-rs", f"--junitxml={junit}"])
try:
    ts = ET.parse(junit).getroot()
    ts = ts if ts.tag == "testsuite" else ts.find("testsuite")
    n = {k: int(ts.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    skipped = [tc.get("name") for tc in ts.iter("testcase") if tc.find("skipped") is not None]
    if DRIVE_READY:
        shutil.copy2(junit, DRIVE_OUT / "pytest_junit.xml")
except Exception as e:
    n, skipped = None, []
    print("could not parse junit xml:", e)
if rc == 0 and n and n["failures"] == 0 and n["errors"] == 0:
    set_check("unit_tests_quick_suite", "PASS",
              f"{n['tests'] - n['skipped']} passed, {n['skipped']} skipped (DIV2K not staged here: {skipped})")
else:
    set_check("unit_tests_quick_suite", "FAIL", f"pytest exit {rc}; counts {n} (see logs/pytest_quick.log)")

# %%
# ---- 7. Phase 2: generator params + peak VRAM at the training crop size ------------------------
rc = run_cmd("profile_generator", [sys.executable, "scripts/profile_generator.py", "--require-cuda"])
save_result("results/phase2/profile_generator.json")
d = load_json("results/phase2/profile_generator.json")
if rc == 2 or d is None or d.get("device") != "cuda":
    set_check("p2_generator_vram_profile", "FAIL", f"exit {rc}: no CUDA result (CPU results are never accepted)")
else:
    runs = d["runs"]
    ok_modes = {amp: any("peak_allocated_GB" in r for r in runs if r["amp_fp16"] == amp) for amp in (True, False)}
    table = {f"{'fp16' if r['amp_fp16'] else 'fp32'}_mb{r['microbatch']}":
             ("OOM" if r.get("oom") else r.get("error") or f"{r['peak_allocated_GB']:.2f} GB alloc, "
              f"{r['peak_reserved_GB']:.2f} GB reserved, {r['samples_per_sec']:.1f} samples/s") for r in runs}
    KEY_NUMBERS["p2_generator"] = {"num_params": d["num_params"], "gpu": d["gpu"], "runs": table}
    if rc == 0 and d.get("complete") and "T4" in (d.get("gpu") or "") and all(ok_modes.values()):
        set_check("p2_generator_vram_profile", "PASS", f"{d['num_params']:,} params; " +
                  "; ".join(f"{k}: {v}" for k, v in table.items() if k.endswith("mb16")))
    else:
        set_check("p2_generator_vram_profile", "FAIL",
                  f"exit {rc}, complete={d.get('complete')}, errors={d.get('num_errors')}, gpu={d.get('gpu')}, ok_modes={ok_modes}")

# %%
# ---- 8. Phase 3: full training step, all three arms, microbatch 16/8/4/2 -----------------------
MB = None
rc = run_cmd("profile_step", [sys.executable, "scripts/profile_step.py", "--require-cuda"])
save_result("results/phase3/profile_step.json")
d = load_json("results/phase3/profile_step.json")
if rc == 2 or d is None or d.get("device") != "cuda":
    set_check("p3_step_profile_all_arms", "FAIL", f"exit {rc}: no CUDA result (CPU results are never accepted)")
    set_check("p3_microbatch_selected", "NOT RUN", "no CUDA step profile")
else:
    arms_ok = {a: any("sec_per_iter" in r for r in d["runs"] if r["arm"] == a)
               for a in ("baseline", "spectral_loss", "dual")}
    KEY_NUMBERS["p3_step_profile"] = {
        f"{r['arm']}_mb{r['microbatch']}": ("OOM" if r.get("oom") else r.get("error") or
                                            f"{r['it_per_s']:.3f} it/s, peak {r['peak_reserved_GB']:.2f} GB reserved")
        for r in d["runs"]}
    if d.get("complete") and d.get("num_errors", 0) == 0 and "T4" in (d.get("gpu") or "") and all(arms_ok.values()):
        set_check("p3_step_profile_all_arms", "PASS", f"{len(d['runs'])} runs on {d['gpu']}; arms ok {arms_ok}")
    else:
        set_check("p3_step_profile_all_arms", "FAIL", f"exit {rc}, complete={d.get('complete')}, "
                  f"errors={d.get('num_errors')}, gpu={d.get('gpu')}, arms ok {arms_ok}")
    MB = d.get("recommended_microbatch")
    KEY_NUMBERS["recommended_microbatch"] = MB
    if MB:
        set_check("p3_microbatch_selected", "PASS", f"microbatch {MB} (fitting: {d.get('fitting_microbatches')}; {d.get('rule')})")
    else:
        set_check("p3_microbatch_selected", "FAIL", "no microbatch fits all arms within 85% of GPU memory "
                  "(see key numbers). The design is NOT changed to make it fit; report this.")

# %%
# ---- 9. Phase 3: real CUDA fp16 checks, 200 steps per arm at full size ---------------------------
GPU_CHECK_MAP = {"fft_fp32_under_autocast": "p3_fft_fp32_under_autocast",
                 "grad_flow_cuda_amp": "p3_grad_flow_cuda_amp",
                 f"fp16_{FP16_STEPS}_steps_baseline": "p3_fp16_200_baseline",
                 f"fp16_{FP16_STEPS}_steps_spectral_loss": "p3_fp16_200_spectral_loss",
                 f"fp16_{FP16_STEPS}_steps_dual": "p3_fp16_200_dual"}
if not MB:
    for name in GPU_CHECK_MAP.values():
        set_check(name, "NOT RUN", "no microbatch selected by the CUDA step profile (step 8)")
else:
    rc = run_cmd("gpu_check", [sys.executable, "scripts/gpu_check.py", "--microbatch", str(MB),
                               "--steps", str(FP16_STEPS)])
    save_result("results/phase3/gpu_check.json")
    d = load_json("results/phase3/gpu_check.json")
    valid = bool(d and d.get("valid_gpu_result") and d.get("device") == "cuda" and "T4" in (d.get("gpu") or ""))
    for src, name in GPU_CHECK_MAP.items():
        c = (d or {}).get("checks", {}).get(src)
        if not valid:
            set_check(name, "FAIL", f"gpu_check exit {rc}: no valid CUDA result")
        elif c is None:
            set_check(name, "FAIL", f"gpu_check exit {rc}: check did not report (crashed before it; see logs/gpu_check.log)")
        elif src.startswith("fp16_"):
            good = c["ok"] and c.get("init_loaded") and d.get("steps") == FP16_STEPS and d.get("effective_batch") == 16
            det = (f"{d['steps']} steps, mb {d['microbatch']}, nonfinite steps {c.get('num_nonfinite_steps')}, "
                   f"skipped G steps {c.get('skipped_g_steps')}/{c.get('max_skipped_allowed')}, params finite "
                   f"{c.get('params_finite')}, init loaded {c.get('init_loaded')}, {c.get('sec_per_iter', 0):.2f} s/it, "
                   f"peak {c.get('peak_allocated_GB') or 0:.2f} GB" + (f", ERROR {c['error']}" if "error" in c else ""))
            set_check(name, "PASS" if good else "FAIL", det)
        else:
            set_check(name, "PASS" if c["ok"] else "FAIL",
                      json.dumps({k: v for k, v in c.items() if k not in ("traceback",)}))
        KEY_NUMBERS.setdefault("p3_gpu_check", {})[src] = {k: v for k, v in (c or {}).items() if k != "traceback"}

# %%
# ---- 10. save everything to Drive and produce the final report -----------------------------------
expected = ["results/phase2/profile_generator.json", "results/phase3/profile_step.json", "results/phase3/gpu_check.json"]
problems = []
for rel in expected:
    src, dst = PROJ / rel, DRIVE_OUT / "results" / rel
    if not src.exists():
        problems.append(f"{rel}: not produced")
        continue
    save_result(rel)
    if not DRIVE_READY or not dst.exists() or sha256(src) != sha256(dst):
        problems.append(f"{rel}: copy to Drive missing or SHA-256 differs")
KEY_NUMBERS["drive_results"] = {rel: (sha256(PROJ / rel) if (PROJ / rel).exists() else None) for rel in expected}
set_check("results_saved_to_drive", "FAIL" if problems else "PASS",
          "; ".join(problems) if problems else f"{len(expected)} files in {DRIVE_OUT / 'results'} (SHA-256 verified)")

verdict, counts = write_report()
print_table()
print(f"\nVERDICT: {verdict}  (PASS {counts['PASS']}, FAIL {counts['FAIL']}, NOT RUN {counts['NOT RUN']})")
print(f"Report: {DRIVE_OUT / 'REPORT.md'}")
print("Send the whole folder", DRIVE_OUT, "back (REPORT.md, status.json, results/, logs/).")
if verdict != "PASS":
    raise RuntimeError(f"GPU validation {verdict}: see {DRIVE_OUT / 'REPORT.md'}. Phase 3 must NOT be marked complete.")
print("ALL CHECKS PASS. Phase 2 and Phase 3 GPU validation complete.")
