"""Phase 5: pinned, restricted loading of the third-party pretrained weights (utils/pretrained.py).

CPU only. No network: every test runs with outgoing connections disabled; the real weights come
from the torch hub cache and the installed lpips package (pinned SHA-256). Payload / mismatch /
download tests use small files in a pytest temporary hub folder.
"""
import hashlib
import os
import socket

import numpy as np
import pytest
import torch

import utils.pretrained as pt
from utils.pretrained import PretrainedWeightsError


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted in a pretrained-weight test")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def tmp_hub(tmp_path, monkeypatch):
    """An empty torch hub folder (the real cache is never touched)."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "hub"))
    os.makedirs(tmp_path / "hub" / "checkpoints")
    return tmp_path / "hub" / "checkpoints"


class Payload:
    """Unpickling this calls open(marker, 'w'): proof of code execution if it ever happens."""
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def spec_of(path, url="https://example.invalid/fake-0000.pth"):
    data = open(path, "rb").read()
    return {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def same_sd(a, b):
    return list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------- normal loading
def test_pins_match_the_cached_and_installed_files():
    for spec in (pt.VGG19, pt.ALEXNET):
        p = pt.hub_path(spec)
        assert os.path.basename(p).split("-")[-1].split(".")[0] == spec["sha256"][:8]   # torchvision prefix
        assert os.path.getsize(p) == spec["size"]
    assert os.path.getsize(pt.lpips_linear_path()) == pt.LPIPS_ALEX_LINEAR["size"]


def test_vgg_loss_identical_to_torchvision_loading():
    from torchvision.models import vgg19
    from losses import VGGLoss
    torch.manual_seed(1)
    ref = vgg19(weights="IMAGENET1K_V1").features[:35].eval()      # torchvision's own (verified) file
    rng_ref = torch.get_rng_state()
    torch.manual_seed(1)
    new = VGGLoss()
    assert torch.equal(torch.get_rng_state(), rng_ref)                # same random-number draws
    assert same_sd(ref.state_dict(), new.features.state_dict())       # bit-identical weights
    x = torch.rand(2, 3, 64, 64)
    assert torch.equal(ref(x), new.features(x))
    assert not new.features.training and not any(p.requires_grad for p in new.parameters())


def test_lpips_identical_to_lpips_package_loading():
    import lpips
    from metrics import LPIPSMetric
    torch.manual_seed(2)
    ref = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()
    rng_ref = torch.get_rng_state()
    torch.manual_seed(2)
    m = LPIPSMetric("alex")
    assert torch.equal(torch.get_rng_state(), rng_ref)
    assert same_sd(ref.state_dict(), m.fn.state_dict())               # parameters and buffers
    assert ref.training == m.fn.training
    assert [p.requires_grad for p in ref.parameters()] == [p.requires_grad for p in m.fn.parameters()]
    p, q = torch.rand(3, 3, 48, 48) * 2 - 1, torch.rand(3, 3, 48, 48) * 2 - 1
    assert torch.equal(ref(p, q), m.fn(p, q))
    rng = np.random.default_rng(0)
    u, v = (rng.integers(0, 256, (40, 40, 3), dtype=np.uint8) for _ in range(2))
    ref_metric = LPIPSMetric.__new__(LPIPSMetric)
    ref_metric.fn, ref_metric.device = ref, "cpu"
    assert ref_metric(u, v) == m(u, v)                                # evaluation value unchanged


def test_unrestricted_loaders_are_never_used(monkeypatch):
    """VGGLoss and LPIPSMetric build without torchvision's / torch hub's own loader and without
    any download."""
    def forbidden(*a, **k):
        raise AssertionError("unrestricted pretrained loader or download used")
    import torchvision.models._api as tv_api
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", forbidden)
    monkeypatch.setattr(tv_api, "load_state_dict_from_url", forbidden)
    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    real_load = torch.load

    def load_restricted_only(*a, **k):
        assert k.get("weights_only") is True, "torch.load without weights_only=True"
        return real_load(*a, **k)
    monkeypatch.setattr(torch, "load", load_restricted_only)
    from losses import VGGLoss
    from metrics import LPIPSMetric
    VGGLoss()
    LPIPSMetric("alex")


def test_only_the_pinned_variants_are_accepted():
    from losses import VGGLoss
    from metrics import LPIPSMetric
    with pytest.raises(ValueError, match="only the pinned IMAGENET1K_V1"):
        VGGLoss(weights="IMAGENET1K_V2")
    with pytest.raises(ValueError, match="only the pinned 'alex'"):
        LPIPSMetric("vgg")


# ----------------------------------------------------------------------------- hash mismatch
@pytest.mark.parametrize("name", ["VGG19", "ALEXNET"])
def test_cached_file_with_wrong_hash_is_refused_before_loading(tmp_hub, monkeypatch, name):
    spec = getattr(pt, name)
    bad = tmp_hub / os.path.basename(spec["url"])
    torch.save({"features.0.weight": torch.zeros(1)}, bad)            # plain, but not the pinned file
    before = bad.read_bytes()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserialised before the hash check"))
    with pytest.raises(PretrainedWeightsError, match=r"SHA-256 [0-9a-f]{64} .* != pinned .*NOT loaded") as e:
        pt.load_hub_weights(spec)
    print(f"\nREFUSED: {e.value}")
    assert bad.read_bytes() == before                                 # left as it is, never replaced


def test_lpips_linear_weights_with_wrong_hash_are_refused(monkeypatch):
    monkeypatch.setitem(pt.LPIPS_ALEX_LINEAR, "sha256", "0" * 64)
    with pytest.raises(PretrainedWeightsError, match="LPIPS linear weights .* != pinned"):
        pt.lpips_alex()


def test_other_lpips_version_is_refused(monkeypatch):
    import importlib.metadata
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda n: "0.1.3" if n == "lpips" else real(n))
    with pytest.raises(PretrainedWeightsError, match=r"lpips 0\.1\.3 is installed"):
        pt.lpips_alex()


# ----------------------------------------------------------------------------- malicious payload
def test_payload_never_executes(tmp_hub, tmp_path, monkeypatch):
    marker, control = tmp_path / "PAYLOAD_EXECUTED", tmp_path / "CONTROL_EXECUTED"
    torch.save({"x": Payload(str(control))}, tmp_path / "control.pth")
    torch.load(tmp_path / "control.pth", weights_only=False)
    assert control.exists()                                           # the payload is real
    # (a) in place of the real VGG file: refused on the hash, never deserialised
    path = tmp_hub / os.path.basename(pt.VGG19["url"])
    torch.save({"features.0.weight": Payload(str(marker))}, path)
    with pytest.raises(PretrainedWeightsError, match="!= pinned"):
        pt.load_hub_weights(pt.VGG19)
    assert not marker.exists()
    # (b) even if the pin matched the payload file: the restricted load refuses it
    spec = spec_of(path, pt.VGG19["url"])
    with pytest.raises(PretrainedWeightsError, match=r"cannot be loaded as plain weights \(weights_only=True\)"):
        pt.load_hub_weights(spec)
    assert not marker.exists()


def test_non_tensor_content_is_refused(tmp_hub):
    path = tmp_hub / "fake-0000.pth"
    torch.save({"features.0.weight": [1, 2, 3]}, path)                # plain, but not a tensor
    with pytest.raises(PretrainedWeightsError, match="not a plain state dict of tensors"):
        pt.load_hub_weights(spec_of(path))


# ----------------------------------------------------------------------------- missing file / download
def _fake_downloader(content, calls):
    def download(url, dst, hash_prefix=None, progress=True):
        calls.append((url, os.path.basename(dst)))
        with open(dst, "wb") as f:
            f.write(content)
    return download


def test_missing_file_is_downloaded_verified_and_cached(tmp_hub, tmp_path, monkeypatch):
    good = tmp_path / "good.pth"
    torch.save({"w": torch.arange(4.0)}, good)
    spec = spec_of(good, "https://example.invalid/fake-0000.pth")
    calls = []
    monkeypatch.setattr(torch.hub, "download_url_to_file", _fake_downloader(good.read_bytes(), calls))
    sd = pt.load_hub_weights(spec)
    assert torch.equal(sd["w"], torch.arange(4.0)) and calls and calls[0][0] == spec["url"]
    assert sorted(os.listdir(tmp_hub)) == ["fake-0000.pth"]               # verified file only, no temp left
    assert (tmp_hub / "fake-0000.pth").read_bytes() == good.read_bytes()
    calls.clear()
    pt.load_hub_weights(spec)                                          # cached now: no second download
    assert calls == []


def test_wrong_download_never_enters_the_cache(tmp_hub, tmp_path, monkeypatch):
    good = tmp_path / "good.pth"
    torch.save({"w": torch.arange(4.0)}, good)
    spec = spec_of(good)
    monkeypatch.setattr(torch.hub, "download_url_to_file", _fake_downloader(b"not the pinned file", []))
    with pytest.raises(PretrainedWeightsError, match="downloaded file .* != pinned"):
        pt.load_hub_weights(spec)
    assert os.listdir(tmp_hub) == []                                   # nothing cached, no temp file


def test_failed_download_leaves_nothing(tmp_hub, tmp_path, monkeypatch):
    good = tmp_path / "good.pth"
    torch.save({"w": torch.arange(4.0)}, good)

    def broken(url, dst, hash_prefix=None, progress=True):
        with open(dst, "wb") as f:
            f.write(b"partial")
        raise ConnectionError("connection lost")
    monkeypatch.setattr(torch.hub, "download_url_to_file", broken)
    with pytest.raises(ConnectionError):
        pt.load_hub_weights(spec_of(good))
    assert os.listdir(tmp_hub) == []


# ----------------------------------------------------------------------------- architecture / layout
def test_check_layout_reports_every_problem():
    layout = {"a": (2, 3), "b": (4,)}
    sd = {"a": torch.zeros(3, 2), "c": torch.zeros(1), }
    with pytest.raises(PretrainedWeightsError) as e:
        pt.check_layout(sd, layout, "test weights")
    msg = str(e.value)
    assert "missing keys ['b']" in msg and "unexpected keys ['c']" in msg and "a: shape (3, 2) != (2, 3)" in msg
    with pytest.raises(PretrainedWeightsError, match="dtype torch.float64 != torch.float32"):
        pt.check_layout({"a": torch.zeros(2, 3, dtype=torch.float64), "b": torch.zeros(4)}, layout, "w")
    pt.check_layout({"a": torch.zeros(2, 3), "b": torch.zeros(4)}, layout, "w")        # exact: accepted


def _patched_hub(monkeypatch, name, change):
    real = pt.load_hub_weights

    def load(spec):
        sd = real(spec)
        if spec is getattr(pt, name):
            change(sd)
        return sd
    monkeypatch.setattr(pt, "load_hub_weights", load)


@pytest.mark.parametrize("change, match", [
    (lambda sd: sd.pop("features.34.weight"), r"missing keys \['features.34.weight'\]"),
    (lambda sd: sd.__setitem__("features.99.weight", torch.zeros(1)), r"unexpected keys \['features.99.weight'\]"),
    (lambda sd: sd.__setitem__("features.0.weight", torch.zeros(64, 3, 3, 4)), r"features.0.weight: shape"),
    (lambda sd: sd.__setitem__("features.0.bias", sd["features.0.bias"].double()), r"dtype torch.float64"),
])
def test_vgg_layout_differences_are_refused(monkeypatch, change, match):
    from losses import VGGLoss
    _patched_hub(monkeypatch, "VGG19", change)
    with pytest.raises(PretrainedWeightsError, match=match):
        VGGLoss()


@pytest.mark.parametrize("change, match", [
    (lambda sd: sd.pop("features.10.bias"), r"AlexNet weights .*missing keys \['features.10.bias'\]"),
    (lambda sd: sd.__setitem__("features.3.weight", torch.zeros(192, 64, 3, 3)), r"features.3.weight: shape"),
    (lambda sd: sd.__setitem__("classifier.9.weight", torch.zeros(1)), r"unexpected keys"),
])
def test_alexnet_layout_differences_are_refused(monkeypatch, change, match):
    from metrics import LPIPSMetric
    _patched_hub(monkeypatch, "ALEXNET", change)
    with pytest.raises(PretrainedWeightsError, match=match):
        LPIPSMetric("alex")


def test_lpips_slice_layout_must_match_alexnet_features(monkeypatch):
    """If the lpips package split AlexNet differently (a feature layer the slices do not hold), the
    backbone is refused instead of being loaded partially."""
    layout = dict(pt.ALEXNET_LAYOUT, **{"features.12.weight": (1,)})
    monkeypatch.setattr(pt, "ALEXNET_LAYOUT", layout)
    _patched_hub(monkeypatch, "ALEXNET", lambda sd: sd.__setitem__("features.12.weight", torch.zeros(1)))
    with pytest.raises(PretrainedWeightsError, match=r"lpips slices vs. AlexNet features.*unexpected keys \['features.12.weight'\]"):
        pt.lpips_alex()


def test_lpips_linear_layout_differences_are_refused(monkeypatch):
    monkeypatch.setattr(pt, "LPIPS_LINEAR_LAYOUT", dict(pt.LPIPS_LINEAR_LAYOUT, **{"lin5.model.1.weight": (1, 1, 1, 1)}))
    with pytest.raises(PretrainedWeightsError, match=r"LPIPS linear weights .*missing keys \['lin5.model.1.weight'\]"):
        pt.lpips_alex()
