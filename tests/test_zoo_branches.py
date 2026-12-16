"""One behavior test per zoo branch that the rest of the suite never took (branch coverage).

Each test names the option or input it exercises; none depends on how the code is laid out.
"""

import numpy as np
import pytest

pytest.importorskip("torch")

import torch
from torch import nn

from dlnet import zoo
from dlnet.zoo import cost, ops_graph2, ops_hsi, ops_img, ops_lib, ops_prim_tensor, presets, space
from dlnet.zoo.ops_domain import TimeXer
from dlnet.zoo.ops_freq import FFC
from dlnet.zoo.ops_modern import ITransformer


class _NoTensorOut(nn.Module):
    def forward(self, x):
        return None


class _WithSilentLeaf(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc, self.silent = nn.Linear(4, 4), _NoTensorOut()

    def forward(self, x):
        self.silent(x)
        return self.fc(x)


def test_cost_ignores_leaf_modules_that_return_no_tensor():
    out = cost.model_cost(_WithSilentLeaf(), (4,), batch=2, kind="vec")
    assert out["params"] == 4 * 4 + 4


def test_timexer_without_per_series_normalisation_keeps_the_input_scale():
    m = TimeXer(3, 16, patch_len=8, d_model=16, n_heads=2, d_ff=16, e_layers=1, use_norm=False)
    y = m(torch.randn(2, 3, 16) + 100.0)
    assert y.shape[0] == 2 and torch.isfinite(y).all()


def test_itransformer_without_per_series_normalisation_runs():
    m = ITransformer(16, d=16, layers=1, heads=2, d_ff=16, use_norm=False)
    assert m(torch.randn(2, 3, 16)).shape == (2, 3, 16)


def test_ffc_with_no_global_output_returns_a_zero_global_part():
    out_l, out_g = FFC(8, 8, 3, 0.0, 0.0, padding=1)(torch.randn(1, 8, 6, 6))
    assert out_l.shape == (1, 8, 6, 6) and out_g == 0


def test_ffc_with_only_global_output_returns_a_zero_local_part():
    out_l, out_g = FFC(8, 8, 3, 0.0, 1.0, padding=1)(torch.randn(1, 8, 6, 6))
    assert out_l == 0 and out_g.shape == (1, 8, 6, 6)


def test_random_walk_landing_probabilities_for_a_sparse_set_of_steps():
    a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]])
    out = ops_graph2.rw_landing_probs(a, [2])
    assert out.shape == (1, 3, 1)
    torch.testing.assert_close(out[0, :, 0], torch.tensor([0.5, 1.0, 0.5]))


@pytest.mark.parametrize("beta", [-1.0, 0.5])
def test_polynormer_gates_are_learned_for_negative_beta_and_fixed_otherwise(beta):
    glob = ops_graph2.GlobalAttn(4, 2, 2, beta=beta)
    if beta < 0:
        assert glob.betas.abs().sum() > 0  # Xavier-initialised, then squashed by a sigmoid
    else:
        assert torch.all(glob.betas == beta)
    poly = ops_graph2.Polynormer(5, 3, 4, heads=2, local_layers=2, global_layers=1, beta=beta)
    if beta < 0:
        assert poly.betas.abs().sum() > 0
    else:
        assert torch.all(poly.betas == beta)
    assert glob(torch.randn(1, 5, 8)).shape == (1, 5, 8)


def test_row_col_mamba_without_attention_adds_the_two_scans():
    m = ops_hsi._RowCol(nn.Identity(), nn.Identity(), 4, 2, use_att=False)
    assert not hasattr(m, "weights")
    assert m.mix(torch.randn(1, 4, 3, 3)).shape == (1, 4, 3, 3)


def test_res2net_with_a_single_scale_has_no_pooled_branch():
    m = ops_img.Bottle2neck(16, 4, 1, 26, 1)
    assert m(torch.randn(1, 16, 8, 8)).shape == (1, 16, 8, 8)


def test_res2net_refuses_a_width_that_cannot_be_split():
    with pytest.raises(ValueError, match="res2net"):
        zoo.check({"op": "res2net_block", "out": 6, "s": 1, "scale": 4, "base_width": 26},
                  "map", (8, 16, 16))  # fmt: skip


def test_swin_v2_attention_without_qkv_bias_builds_and_runs():
    m = ops_lib.WindowAttention(8, (2, 2), (0, 0), 2, qkv_bias=False, version=2)
    assert m.qkv.bias is None
    assert m(torch.randn(1, 4, 4, 8)).shape == (1, 4, 4, 8)


def test_learned_tensor_with_an_unknown_init_starts_at_zero():
    p = ops_prim_tensor.Param((2, 3), "zeros")
    assert torch.all(p.weight == 0) and p.weight.shape == (2, 3)


def test_sequence_presets_skip_the_ssm_and_cls_variants_when_the_width_is_not_a_multiple_of_4():
    odd = presets.presets("seq", (16, 30), "cls", 16)
    even = presets.presets("seq", (16, 32), "cls", 16)
    assert "mamba" not in odd and "transformer_cls" not in odd
    assert "mamba" in even and "transformer_cls" in even


class _AlwaysTakeTheTransformerBranch:
    """A numpy generator whose random() always falls below every threshold."""

    def __init__(self):
        self._g = np.random.default_rng(0)

    def random(self):
        return 0.0

    def __getattr__(self, name):
        return getattr(self._g, name)


@pytest.mark.parametrize(("side", "patch"), [(8, 4), (6, 2), (7, 1)])
def test_patch_token_sampler_uses_the_largest_patch_that_divides_the_map(side, patch):
    spec = space._sample_conv("map", (3, side, side), _AlwaysTakeTheTransformerBranch(), 16)
    assert spec["body"][0]["op"] == "patchify" and spec["body"][0]["patch"] == patch


def test_delete_mutation_refuses_a_single_block_sequence():
    spec = {"op": "seq", "body": [{"op": "linear_act", "out": 4, "act": "relu"}]}
    assert space.mutate(spec, "vec", (8,), np.random.default_rng(0), op="delete") is None


def test_super_resolution_candidates_must_keep_a_map_shaped_body():
    spec = presets.presets("vec", (8,), "cls", 16)["mlp"]
    got = space._candidate(spec, "vec", (8,), 3, "sr2", None, np.random.default_rng(0), 10**9, "t")
    assert got is None
