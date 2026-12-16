"""CST blocks (dlnet/zoo/ops_hsisr_cst.py): window partition, masks, batch independence and refusals.
scripts/verify_cst.py compares the blocks with the original modules weight for weight."""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import catalog
from dlnet.zoo import ops_hsisr_cst as C
from dlnet.zoo.core import _build

DIMS = (32, 16, 16)


def _mod(name, dims=DIMS, **params):
    return _build({"op": name, **params}, "map", dims)[0]


def test_windows_round_trip_and_follow_the_row_major_order():
    x = torch.randn(2, 5, 8, 12)
    win = C.img2windows(x, 2, 4)
    assert win.shape == (2 * 4 * 3, 8, 5)
    back = C.windows2img(win, 2, 4, 8, 12)
    torch.testing.assert_close(back.permute(0, 3, 1, 2), x)
    torch.testing.assert_close(win[0, 0], x[0, :, 0, 0])
    torch.testing.assert_close(
        win[0, 1], x[0, :, 0, 1]
    )  # the next token of a window is the next column


def test_shift_masks_separate_the_regions_that_the_roll_brings_together():
    m0, m1 = C.shift_masks(8, 16, (2, 4), (1, 2))
    assert m0.shape == (8 // 2 * 16 // 4, 8, 8) and m1.shape == m0.shape
    assert set(m0.unique().tolist()) <= {0.0, -100.0}
    assert torch.equal(m0, m0.transpose(1, 2))  # a token sees another iff the other sees it
    assert (m0.diagonal(dim1=1, dim2=2) == 0).all()
    assert (m0 == -100.0).any() and (m0 == 0.0).any()


def test_a_block_keeps_the_shape_and_changes_the_map():
    m = _mod("cst_block", heads=4, win_h=2, win_w=8, shift=1).eval()
    x = torch.randn(2, *DIMS)
    y = m(x)
    assert y.shape == x.shape and not torch.allclose(y, x)


@pytest.mark.parametrize("name", ["cst_block", "cst_stage"])
def test_each_sample_is_processed_alone(name):
    """The original pairs the windows of sample j with the pooled query of sample j mod B; here every
    sample uses its own, so a batch gives the same result as the samples one by one."""
    params = {"cst_block": {"shift": 1}, "cst_stage": {"depth": 2}}[name]
    m = _mod(name, heads=4, win_h=2, win_w=8, **params).eval()
    x = torch.randn(3, *DIMS)
    with torch.no_grad():
        both = m(x)
        for i in range(3):
            torch.testing.assert_close(both[i : i + 1], m(x[i : i + 1]), atol=1e-5, rtol=1e-5)


def test_the_stage_alternates_plain_and_shifted_windows_and_trains():
    m = _mod("cst_stage", heads=4, depth=3, win_h=2, win_w=8)
    assert [layer.attns.shift for layer in m.layers1] == [(0, 0), (1, 4), (0, 0)]
    m(torch.randn(2, *DIMS)).square().mean().backward()
    unused = {n for n, p in m.named_parameters() if p.grad is None}
    assert all(n.endswith(("spectral_attn.norm.weight", "spectral_attn.norm.bias")) for n in unused)


def test_spectral_attention_equals_a_hand_written_channel_attention():
    torch.manual_seed(0)
    cse = C.CSE(32, 4).eval()
    x = torch.randn(2, 32, 8, 8)
    q, k = cse.qk(x).chunk(2, dim=1)
    v = cse.v(x)
    r = lambda t: t.reshape(2, 4, 4, -1)
    q, k, v = (
        torch.nn.functional.normalize(r(t), dim=-1) if i < 2 else r(t)
        for i, t in enumerate((q, k, v))
    )
    att = ((q @ k.transpose(-2, -1)) * cse.temperature).softmax(-1)
    ref = cse.project_out((att @ v).reshape(2, 16, 8, 8))
    torch.testing.assert_close(cse(x), ref, atol=1e-6, rtol=1e-6)


def test_the_relative_position_index_covers_the_bias_table_exactly():
    a = C.RwinAttention(32, 0, (2, 8), 2)
    idx = a.relative_position_index
    assert idx.shape == (16, 16) and idx.min() == 0 and idx.max() == a.rpe_biases.shape[0] - 1


@pytest.mark.parametrize(
    ("name", "dims", "params"),
    [
        ("cst_block", (24, 16, 16), {"heads": 4}),  # width not a multiple of 16
        ("cst_block", (32, 16, 16), {"heads": 3}),  # odd heads
        ("cst_block", (32, 16, 16), {"heads": 6}),  # half the width not divisible by the heads
        ("cst_block", (32, 12, 16), {"heads": 4}),  # the map is not tiled by the windows
        ("cst_block", (32, 16, 16), {"heads": 4, "win_h": 0}),
        ("cst_stage", (32, 16, 16), {"heads": 4, "depth": 0}),
    ],
)
def test_refusals(name, dims, params):
    spec = {
        "op": name,
        "heads": 4,
        "win_h": 2,
        "win_w": 8,
        **({"shift": 0} if name == "cst_block" else {"depth": 2}),
    }
    with pytest.raises(ValueError, match="cst"):
        zoo.check({**spec, **params}, "map", dims)


def test_the_ops_carry_source_and_licence():
    for name in ("cst_block", "cst_stage"):
        e = catalog.entry(name)
        assert "Tomchenshi/CST" in e["source"] and e["licence"] == "MIT"
