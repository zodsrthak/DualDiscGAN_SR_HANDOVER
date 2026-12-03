import os

import pytest
import torch

from models import RRDBNet, build_generator, count_params, infer_rrdb_arch, load_verified_init
from utils.runinfo import load_config

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_config(os.path.join(REPO, "configs/default.yaml"))
INIT = os.path.join(REPO, "pretrained/init/RRDB_PSNR_x4.pth")


def small():
    return RRDBNet(nf=16, nb=2, gc=8)


def test_param_count_matches_esrgan():
    assert count_params(build_generator(CFG)) == 16_697_987


def test_output_shape_x4():
    with torch.no_grad():
        y = small()(torch.rand(2, 3, 32, 20))
    assert y.shape == (2, 3, 128, 80)


def test_no_output_activation():
    g = small()
    with torch.no_grad():
        g.conv_last.bias.fill_(5.0)
        assert g(torch.rand(1, 3, 8, 8)).min() > 1.0   # not squashed into [0,1]
        g.conv_last.bias.fill_(-5.0)
        assert g(torch.rand(1, 3, 8, 8)).max() < 0.0


def test_no_batchnorm():
    assert not any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in build_generator(CFG).modules())


def test_strict_loader_accepts_match_and_rejects_mismatch(tmp_path):
    g = small()
    p = tmp_path / "ok.pth"
    torch.save(g.state_dict(), p)
    rep = load_verified_init(small(), str(p))
    assert rep["missing_keys"] == [] and rep["inferred_arch"]["nb"] == 2
    bad = RRDBNet(nf=16, nb=3, gc=8).state_dict()          # one extra RRDB block
    torch.save(bad, tmp_path / "bad.pth")
    with pytest.raises(RuntimeError):
        load_verified_init(small(), str(tmp_path / "bad.pth"))
    sd = g.state_dict()
    sd["conv_first.weight"] = sd["conv_first.weight"][:, :2]  # shape mismatch
    torch.save(sd, tmp_path / "bad2.pth")
    with pytest.raises(RuntimeError):
        load_verified_init(small(), str(tmp_path / "bad2.pth"))


@pytest.mark.skipif(not os.path.exists(INIT), reason="init checkpoint not downloaded")
def test_init_checkpoint_architecture():
    sd = torch.load(INIT, map_location="cpu", weights_only=True)
    assert infer_rrdb_arch(sd) == {"nb": 23, "nf": 64, "gc": 32, "in_nc": 3, "out_nc": 3, "has_two_upconvs": True}
    load_verified_init(build_generator(CFG), INIT)
