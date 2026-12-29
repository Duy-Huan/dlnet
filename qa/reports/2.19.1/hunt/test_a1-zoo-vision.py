"""Failing tests of hunter a1-zoo-vision (DLNet 2.19.1): one function per finding."""

import copy

import pytest
import torch

from dlnet import core as dlcore
from dlnet import proxies
from dlnet.zoo import core


def _net(spec, dims, train=False):
    torch.manual_seed(0)
    return core._build(spec, "map", dims)[0].train(train)


def test_a1_zoo_vision_01_fused_mbconv_honours_out_with_expand_1():
    """Was: `fused_mbconv` with expand 1 ignored `out` and returned the input width."""
    info = core.check({"op": "fused_mbconv", "out": 64, "expand": 1}, "map", (24, 8, 8))
    assert info["dims"] == (64, 8, 8)


def test_a1_zoo_vision_02_fused_mbconv_expand_1_has_the_identity_skip():
    """Was: with expand 1, stride 1 and equal widths the block had no residual (torchvision has one)."""
    m = _net({"op": "fused_mbconv", "out": 24, "expand": 1, "s": 1}, (24, 8, 8))
    for p in m.parameters():
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 24, 8, 8)
    assert torch.allclose(m(x), x)  # x + f(x) with f = 0


def test_a1_zoo_vision_03_efficientvit_block_trains_under_fp16_autocast():
    """Was: the linear attention ran in float16, its eps 1e-15 became 0: NaN, training diverged."""
    torch.manual_seed(0)
    x, y = torch.randn(64, 3, 16, 16), torch.randint(0, 3, (64,))
    data = {"Xtr": x, "ytr": y, "task": "multiclass", "shape": (3, 16, 16)}
    spec = {"op": "seq", "body": [{"op": "conv_bn_act", "out": 16}, {"op": "efficientvit_block"}]}
    model = core.build_model(
        {"spec": spec, "input": {"kind": "map", "dims": (3, 16, 16)}, "out_dim": 3}
    )
    trainer = dlcore.Trainer(model, data, batch=16, device="cpu", amp="fp16")
    trainer.fit(1)
    assert trainer.last_train_loss == trainer.last_train_loss


@pytest.mark.parametrize("batch", [2, 1])
def test_a1_zoo_vision_04_group_norm_on_a_1x1_map_takes_one_sample(batch):
    """Was: a spec that passes `check` crashed in eval mode for a batch of one sample."""
    body = [
        {"op": "conv_bn_act", "out": 8, "norm": "group"},
        *[{"op": "pool"}] * 3,
        {"op": "segres_block"},
    ]
    spec = {"op": "seq", "body": body}
    core.check(spec, "map", (3, 8, 8))
    assert _net(spec, (3, 8, 8))(torch.randn(batch, 3, 8, 8)).shape == (batch, 8, 1, 1)


def test_a1_zoo_vision_05_mobilenetv3_se_width_follows_make_divisible():
    """Was: the squeeze width used round() (half to even, no 90% rule): 16 instead of 24 for 72."""
    m = _net({"op": "mbconv", "out": 24, "expand": 3, "se": 1, "act": "hswish"}, (24, 8, 8))
    se = next(k for k in m.modules() if type(k).__name__ == "SE")
    # MobileNetV3-Large, 72 expanded channels: torchvision _make_divisible(72 // 4, 8) = 24
    assert se.f[0].out_channels == 24


def test_a1_zoo_vision_06_synflow_scores_the_fahm_family():
    """Was: FGEM casts its input to float32, so the float64 pass of synflow raised RuntimeError."""
    cfg = {"spec": {"op": "fahm", "size": "tiny"}, "input": {"kind": "map", "dims": (30, 7, 7)}}
    model = core.build_model({**cfg, "out_dim": 3})
    assert isinstance(proxies.synflow(model, (30, 7, 7)), float)


def test_a1_zoo_vision_07_spectral_msab_zero_tile_under_fp16_autocast():
    """Was: F.normalize's eps 1e-12 is 0 in float16, an all-zero tile gave NaN (CPU autocast)."""
    m = _net({"op": "spectral_msab"}, (16, 8, 8))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        assert torch.isfinite(m(torch.zeros(1, 16, 8, 8))).all()


@pytest.mark.filterwarnings("ignore:Casting complex")
def test_a1_zoo_vision_08_axial_rope_survives_to_dtype():
    """Was: `.to(dtype)` dropped the imaginary part of the complex `cis` buffer."""
    m = _net({"op": "rope_vit_block", "mode": "axial"}, (16, 8, 8))
    with torch.no_grad():
        m.gamma_1.fill_(1.0)
    x = torch.randn(2, 16, 8, 8)
    assert torch.allclose(copy.deepcopy(m).to(torch.float32)(x), m(x), atol=1e-4)
