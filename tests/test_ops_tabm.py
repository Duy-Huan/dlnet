"""TabM-mini and TabM-packed (dlnet/zoo/ops_tabm.py): closed forms against plain MLPs; the numerical
comparison with the `tabm` package is in scripts/verify_modern.py (CI job verify-modern)."""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import catalog, families
from dlnet.zoo.core import _build


def _op(name, d=6, **params):
    return _build({"op": name, **params}, "vec", (d,))[0]


def test_tabm_mini_is_one_shared_mlp_on_k_scaled_copies_of_the_input():
    torch.manual_seed(0)
    m = _op("tabm_mini", k=4, width=8, depth=2, dropout=0.0).eval()
    x = torch.randn(5, 6)
    out = m(x)
    assert out.shape == (5, 4, 8)
    for i in range(4):
        h = x * m.affine.weight[i]
        for blk in m.blocks:
            h = torch.relu(blk[0](h))
        torch.testing.assert_close(out[:, i], h, atol=1e-6, rtol=1e-6)


def test_tabm_mini_scaling_is_the_only_non_shared_parameter_and_has_no_bias():
    m = _op("tabm_mini", k=4, width=8, depth=2)
    assert m.affine.weight.shape == (4, 6)
    non_shared = [n for n, p in m.named_parameters() if p.shape[0] == 4 and "blocks" not in n]
    assert non_shared == ["affine.weight"]
    assert set(m.affine.weight.unique().tolist()) <= {-1.0, 1.0}  # random signs
    assert not torch.equal(_op("tabm_mini", init="normal").affine.weight.abs(), torch.ones(8, 6))


def test_tabm_packed_members_are_independent_mlps():
    torch.manual_seed(0)
    m = _op("tabm_packed", k=3, width=8, depth=2, dropout=0.0).eval()
    x = torch.randn(5, 6)
    out = m(x)
    assert out.shape == (5, 3, 8)
    for i in range(3):
        h = x
        for blk in m.blocks:
            lin = blk[0]
            h = torch.relu(h @ lin.weight[i] + lin.bias[i])
        torch.testing.assert_close(out[:, i], h, atol=1e-6, rtol=1e-6)
    x2 = x.clone()
    m.blocks[0][0].weight.data[1] += 1.0  # change member 1 only: members 0 and 2 stay the same
    out2 = m(x2)
    torch.testing.assert_close(out2[:, 0], out[:, 0])
    torch.testing.assert_close(out2[:, 2], out[:, 2])
    assert not torch.allclose(out2[:, 1], out[:, 1])


def test_packed_has_k_times_the_parameters_of_one_member():
    one = sum(p.numel() for p in _op("tabm_packed", k=1, width=8, depth=2).parameters())
    four = sum(p.numel() for p in _op("tabm_packed", k=4, width=8, depth=2).parameters())
    assert four == 4 * one


@pytest.mark.parametrize("name", ["tabm_mini", "tabm_packed"])
def test_backward_reaches_every_parameter(name):
    m = _op(name, k=3, width=8, depth=2)
    m(torch.randn(4, 6)).square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize(
    "spec",
    [
        {"op": "tabm_mini", "k": 0},
        {"op": "tabm_mini", "width": 0},
        {"op": "tabm_mini", "init": "ones"},
        {"op": "tabm_packed", "depth": 0},
    ],
)
def test_refusals(spec):
    with pytest.raises(ValueError, match="TabM|tabm_mini"):
        zoo.check(spec, "vec", (6,))


@pytest.mark.parametrize("family", ["tabm_mini", "tabm_packed"])
def test_the_families_build_a_network_with_the_ensemble_head(family):
    assert family in families.TABULAR and family in families.ENSEMBLE_FAMILIES
    cfg = {"family": family, "width": 8, "depth": 2, "dropout": 0.0, "k": 3}
    model = families.tabular_model(cfg, 6, 2)
    x = torch.randn(5, 6)
    assert model.train()(x).shape == (5, 3, 2)  # one output layer and one loss per member
    assert model.eval()(x).shape == (5, 2)  # the members are averaged at inference


def test_the_ops_carry_source_and_licence():
    for name in ("tabm_mini", "tabm_packed"):
        e = catalog.entry(name)
        assert "yandex-research/tabm" in e["source"] and e["licence"] == "Apache-2.0"
