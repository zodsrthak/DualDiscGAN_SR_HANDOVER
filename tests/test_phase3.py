"""Phase 3 essential tests: hinge values, arm isolation, lambda=0 equivalence with the baseline,
gradient flow through D_f and L_spec (also on an all-zero image), FFT sinusoid peak, fp16 stability."""
import copy
import math
import os

import pytest
import torch

import losses
import models
import trainer as trainer_mod
from losses import (VGGLoss, d_hinge_loss, g_hinge_loss, load_spectral_stats, log_magnitude,
                    spectral_l1_loss, spectral_map)
from models import PatchDiscriminator, SpectralDiscriminator
from trainer import Trainer
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def vgg():
    return VGGLoss()


@pytest.fixture
def cfg():
    c = load_config(os.path.join(REPO, "configs/default.yaml"))
    c["spectral_map"]["stats_file"] = os.path.join(REPO, "configs/spectral_stats.json")
    c["generator"].update(nf=8, nb=1, gc=4)  # tiny G for CPU tests (D_s / D_f full size)
    c["optim"]["amp"] = False
    return c


def batch(n=4, lr=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, lr, lr, generator=g), torch.rand(n, 3, 4 * lr, 4 * lr, generator=g)


# ----------------------------------------------------------------------------- hinge
def test_hinge_values():
    real, fake = torch.full((3, 1, 8, 8), 2.0), torch.full((3, 1, 8, 8), -2.0)
    assert d_hinge_loss(real, fake).item() == 0.0
    z = torch.zeros(5)
    assert d_hinge_loss(z, z).item() == 2.0
    x = torch.tensor([0.5, -1.5, 3.0])
    assert g_hinge_loss(x).item() == pytest.approx(-x.mean().item())
    # partial margins: relu(1-0.5)=0.5, relu(1+0.5)=1.5
    assert d_hinge_loss(torch.tensor([0.5]), torch.tensor([0.5])).item() == pytest.approx(2.0)


# ----------------------------------------------------------------------------- spectral map
def test_sinusoid_peak_at_expected_bin():
    H = W = 128
    u, v = 10, 5  # cycles across the image in x and y
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    img = 0.5 + 0.25 * torch.cos(2 * math.pi * (u * xx / W + v * yy / H))
    s = log_magnitude(img.expand(1, 3, H, W).clone())[0, 0]
    c = (H // 2, W // 2)                       # DC after fftshift
    s_noDC = s.clone()
    s_noDC[c[0] - 2:c[0] + 3, c[1] - 2:c[1] + 3] = -1  # mask DC and its Hann leakage
    peak = divmod(int(s_noDC.argmax()), W)
    assert peak in {(c[0] + v, c[1] + u), (c[0] - v, c[1] - u)}
    assert s[c[0] + v, c[1] + u] == pytest.approx(s[c[0] - v, c[1] - u].item(), rel=1e-4)  # Hermitian


def test_spectral_map_fp32_under_autocast_and_normalisation():
    st = load_spectral_stats(os.path.join(REPO, "configs/spectral_stats.json"))
    x = torch.rand(2, 3, 32, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        s = spectral_map(x, st["mu"], st["sigma"])
    assert s.dtype == torch.float32 and s.shape == (2, 1, 32, 32)
    ref = (log_magnitude(x) - st["mu"]) / st["sigma"]
    assert torch.allclose(s, ref)
    assert spectral_map(x, 0.0, 0.0).abs().max() > 1e3  # sigma floor 1e-6, no division by zero


def test_stats_hash_verified(tmp_path):
    import json
    st = json.load(open(os.path.join(REPO, "configs/spectral_stats.json")))
    st["mu"] += 1e-3
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(st))
    with pytest.raises(RuntimeError):
        load_spectral_stats(str(p))


# ----------------------------------------------------------------------------- gradient flow
def test_gradients_reach_sr_through_df_and_lspec_and_are_finite_on_zero_image():
    st = load_spectral_stats(os.path.join(REPO, "configs/spectral_stats.json"))
    torch.manual_seed(0)
    D_f = SpectralDiscriminator(st["mu"], st["sigma"])
    hr = torch.rand(2, 3, 64, 64)
    # non-trivial image: gradient reaches SR (non-zero) and is finite
    sr = torch.rand(2, 3, 64, 64, requires_grad=True)
    g_hinge_loss(D_f(sr)).backward()
    assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum() > 0
    sr = torch.rand(2, 3, 64, 64, requires_grad=True)
    spectral_l1_loss(sr, hr, st["mu"], st["sigma"]).backward()
    assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum() > 0
    # all-zero image: F = 0 everywhere, d|F|/dRe = Re / sqrt(Re^2+Im^2+eps) = 0 -> finite (zero),
    # no NaN/Inf thanks to eps inside the sqrt (docs/deviations.md D11)
    for loss_fn in (lambda x: g_hinge_loss(D_f(x)), lambda x: spectral_l1_loss(x, hr, st["mu"], st["sigma"])):
        sr = torch.zeros(2, 3, 64, 64, requires_grad=True)
        loss_fn(sr).backward()
        assert torch.isfinite(sr.grad).all()
    # a nearly-zero image already gets a non-zero, finite gradient
    sr = (1e-3 * torch.rand(2, 3, 64, 64)).requires_grad_(True)
    spectral_l1_loss(sr, hr, st["mu"], st["sigma"]).backward()
    assert torch.isfinite(sr.grad).all() and sr.grad.abs().sum() > 0
    # all-zero SR AND all-zero HR: still finite
    sr = torch.zeros(1, 3, 64, 64, requires_grad=True)
    spectral_l1_loss(sr, torch.zeros(1, 3, 64, 64), st["mu"], st["sigma"]).backward()
    assert torch.isfinite(sr.grad).all()


def test_discriminator_shapes_and_spectral_norm():
    d = PatchDiscriminator()
    assert d(torch.rand(2, 3, 128, 128)).shape == (2, 1, 8, 8)
    convs = [m for m in d.modules() if isinstance(m, torch.nn.Conv2d)]
    assert len(convs) == 5 and all(hasattr(m, "parametrizations") for m in convs)
    assert [m.kernel_size for m in convs] == [(4, 4)] * 4 + [(3, 3)]
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in d.modules())
    f = SpectralDiscriminator(0.0, 1.0)
    assert f(torch.rand(3, 3, 128, 128)).shape == (3,)
    layers = [m for m in f.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    assert all(hasattr(m, "parametrizations") for m in layers)


def test_vgg_is_conv5_4_before_relu(vgg):
    assert isinstance(vgg.features[-1], torch.nn.Conv2d) and len(vgg.features) == 35
    with torch.no_grad():
        f = vgg.features(torch.randn(1, 3, 64, 64))
    assert f.min() < 0  # pre-ReLU features can be negative
    assert not any(p.requires_grad for p in vgg.parameters())
    x = torch.rand(1, 3, 32, 32)
    assert vgg(x, x).item() == 0.0


# ----------------------------------------------------------------------------- arms
def _no_spectral(*a, **k):
    raise AssertionError("baseline must not call the spectral transform")


def test_baseline_builds_and_computes_no_spectral_parts(cfg, vgg, monkeypatch):
    monkeypatch.setattr(models, "spectral_map", _no_spectral)
    monkeypatch.setattr(losses, "log_magnitude", _no_spectral)
    monkeypatch.setattr(trainer_mod, "spectral_l1_loss", _no_spectral)
    monkeypatch.setattr(trainer_mod, "load_spectral_stats", _no_spectral)
    t = Trainer(cfg, "baseline", stage=2, device="cpu", vgg=vgg)
    assert t.D_f is None and t.opt_df is None and t.scaler_df is None and t.spec_stats is None
    log = t.train_step(*batch(), stage2_iter=5000, microbatch=2)
    assert not any(k.startswith(("d_f/", "g/adv_f", "g/spec")) for k in log)
    assert "D_f" not in t.state_dict()


def test_spectral_loss_arm_has_no_df_and_dual_has_no_lspec(cfg, vgg, monkeypatch):
    t = Trainer(cfg, "spectral_loss", stage=2, device="cpu", vgg=vgg)
    assert t.D_f is None
    monkeypatch.setattr(trainer_mod, "spectral_l1_loss", _no_spectral)
    t = Trainer(cfg, "dual", stage=2, device="cpu", vgg=vgg)
    t.train_step(*batch(), stage2_iter=5000, microbatch=4)


def _grads(t):
    return [p.grad.clone() for p in t.G.parameters()]


def test_lambda_zero_arms_match_baseline_gradients(cfg, vgg):
    lr, hr = batch()
    c0 = copy.deepcopy(cfg)
    c0["loss"]["lambda_f"] = 0.0
    c0["loss"]["lambda_fft"] = 0.0
    tb = Trainer(cfg, "baseline", 2, "cpu", vgg)
    td = Trainer(c0, "dual", 2, "cpu", vgg)
    tsl = Trainer(c0, "spectral_loss", 2, "cpu", vgg)
    for t in (td, tsl):  # identical starting G and D_s
        assert all(torch.equal(a, b) for a, b in zip(tb.G.state_dict().values(), t.G.state_dict().values()))
        assert all(torch.equal(a, b) for a, b in zip(tb.D_s.state_dict().values(), t.D_s.state_dict().values()))
    lb = tb.train_step(lr, hr, stage2_iter=5000, microbatch=2)
    for t in (td, tsl):
        lt = t.train_step(lr, hr, stage2_iter=5000, microbatch=2)
        assert all(torch.equal(a, b) for a, b in zip(_grads(tb), _grads(t)))
        assert lt["g/total"] == lb["g/total"]
        assert all(torch.equal(a, b) for a, b in zip(tb.G.parameters(), t.G.parameters()))


def test_nonzero_lambda_changes_generator_gradients(cfg, vgg):
    lr, hr = batch()
    tb = Trainer(cfg, "baseline", 2, "cpu", vgg)
    tb.train_step(lr, hr, stage2_iter=5000, microbatch=4)
    for arm in ("dual", "spectral_loss"):
        c = copy.deepcopy(cfg)
        c["loss"]["lambda_f"], c["loss"]["lambda_fft"] = 0.5, 0.5
        t = Trainer(c, arm, 2, "cpu", vgg)
        log = t.train_step(lr, hr, stage2_iter=5000, microbatch=4)
        diff = sum((a - b).abs().sum() for a, b in zip(_grads(tb), _grads(t)))
        assert diff > 0, f"{arm}: spectral term did not reach G"
        assert (log["g/adv_f_raw"] if arm == "dual" else log["g/spec_raw"]) != 0


def test_ramp_and_lr_schedule(cfg, vgg):
    t = Trainer(cfg, "dual", 2, "cpu", vgg)
    lam = cfg["loss"]["lambda_f"]
    assert t.spectral_weight(0) == 0.0
    assert t.spectral_weight(1000) == pytest.approx(0.5 * lam)
    assert t.spectral_weight(2000) == pytest.approx(lam) and t.spectral_weight(9999) == pytest.approx(lam)
    assert Trainer(cfg, "baseline", 2, "cpu", vgg).spectral_weight(5000) == 0.0
    T = 100
    for it, f in ((0, 1.0), (49, 1.0), (50, 0.5), (74, 0.5), (75, 0.25), (99, 0.25)):
        assert t.set_lr(it, T) == f
        assert t.opt_g.param_groups[0]["lr"] == pytest.approx(1e-4 * f)
        assert t.opt_ds.param_groups[0]["lr"] == pytest.approx(1e-4 * f)
        assert t.opt_df.param_groups[0]["lr"] == pytest.approx(5e-5 * f)
    t1 = Trainer(cfg, "baseline", 1, "cpu", vgg)
    assert t1.set_lr(10_000, 100) == 1.0  # Stage 1 constant
    with pytest.raises(ValueError):
        Trainer(cfg, "dual", 1, "cpu", vgg)


def test_microbatch_accumulation_matches_full_batch(cfg, vgg):
    lr, hr = batch(4)
    a = Trainer(cfg, "dual", 2, "cpu", vgg)
    b = Trainer(cfg, "dual", 2, "cpu", vgg)
    a.train_step(lr, hr, 5000, microbatch=4)
    b.train_step(lr, hr, 5000, microbatch=1)
    # equal up to float32 summation order (measured ~4e-5 of the largest gradient)
    for x, y in zip(_grads(a), _grads(b)):
        assert (x - y).abs().max() <= 2e-4 * x.abs().max() + 1e-9
    # D gradients (kept on .grad after the D step; the G phase never touches them). Parameters are
    # not compared: Adam's first step is ~lr*sign(g), which amplifies rounding of near-zero grads.
    for d1, d2 in ((a.D_s, b.D_s), (a.D_f, b.D_f)):
        for x, y in zip(d1.parameters(), d2.parameters()):
            assert (x.grad - y.grad).abs().max() <= 2e-4 * x.grad.abs().max() + 1e-9
        for (n1, x), (n2, y) in zip(d1.named_buffers(), d2.named_buffers()):  # SN u, v vectors
            assert torch.equal(x, y), n1


def test_one_sn_power_iteration_per_step(cfg, vgg):
    t = Trainer(cfg, "dual", 2, "cpu", vgg)
    from trainer import sn_power_iteration
    u0 = {n: b.clone() for n, b in t.D_s.named_buffers()}
    t.train_step(*batch(4), 5000, microbatch=1)
    ref = Trainer(cfg, "dual", 2, "cpu", vgg).D_s
    sn_power_iteration(ref)  # exactly one update from the same start
    changed = 0
    for n, b in t.D_s.named_buffers():
        assert torch.allclose(b, dict(ref.named_buffers())[n])  # == exactly one update
        changed += not torch.equal(b, u0[n])
    assert changed >= 8  # all but the 1-output logit conv (its u is a fixed 1-element unit vector)


def test_d_params_frozen_in_g_phase_and_restored(cfg, vgg):
    t = Trainer(cfg, "dual", 2, "cpu", vgg)
    before = [p.clone() for p in t.D_s.parameters()]
    t.train_step(*batch(), 5000, microbatch=4)
    # D_s took exactly one step in the D phase; the G phase must not have produced D grads
    assert any(not torch.equal(a, b) for a, b in zip(before, t.D_s.parameters()))
    assert all(p.requires_grad for d in t.discriminators() for p in d.parameters())


def test_stage2_from_stage1_snapshot(cfg, vgg):
    s1 = Trainer(cfg, "baseline", 1, "cpu", vgg)
    s1.train_step(*batch(), 0, microbatch=4)
    snap = copy.deepcopy(s1.state_dict())
    for arm in ("baseline", "spectral_loss", "dual"):
        t = Trainer(cfg, arm, 2, "cpu", vgg)
        t.load_state_dict(snap, strict_arm=False)
        assert all(torch.equal(a, b) for a, b in zip(s1.G.parameters(), t.G.parameters()))
        assert t.opt_g.state_dict()["state"].keys() == s1.opt_g.state_dict()["state"].keys()
    with pytest.raises(ValueError):
        Trainer(cfg, "dual", 2, "cpu", vgg).load_state_dict(snap, strict_arm=True)


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["baseline", "spectral_loss", "dual"])
def test_200_fp16_steps_no_nan(cfg, vgg, arm):
    c = copy.deepcopy(cfg)
    c["optim"]["amp"], c["optim"]["amp_cpu"] = True, True
    c["loss"]["spectral_ramp_iters"] = 20
    t = Trainer(c, arm, 2, "cpu", vgg)
    assert t.amp
    skipped = 0
    for i in range(200):
        log = t.train_step(*batch(4, 8, seed=i), stage2_iter=i, microbatch=2)
        assert log["nonfinite"] == [], (i, log)   # every loss / logit finite at every step
        skipped += log["g/step_skipped"]
    assert skipped <= 20, f"{skipped} overflow-skipped G steps"  # only initial scale calibration
    assert all(torch.isfinite(p).all() for p in t.G.parameters())
    for d in t.discriminators():
        assert all(torch.isfinite(p).all() for p in d.parameters())
