"""Failing tests for DLNet 2.19.1 bug hunt area `a2-zoo-seq`.

Each test function reproduces one finding in `qa/reports/2.19.1/hunt/a2-zoo-seq.md`
and fails on v2.19.1 (commit 92a8715) because of the bug.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from dlnet import core, tensor, tensor_lora
from dlnet.zoo import (
    OPS,
    families,
    ops_basic,
    ops_freq,
    ops_graph,
    ops_graph2,
    ops_lib,
    ops_pyg,
    ops_seq2,
    ops_static,
    ops_tensorly,
    ops_v21,
)
from dlnet.zoo import (
    core as zoo_core,
)


def test_a2_zoo_seq_01_tabm_ensemble_head_destroys_multioutput_regression_and_multilabel():
    """Was: Head(mode='ensemble') applied log_softmax across outputs whenever out_dim > 1, breaking multi-output regression and multilabel eval."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)).astype("float32")
    raw = np.stack(
        [X[:, 0] + X[:, 1] + 5.0, X[:, 2] - X[:, 0] + 10.0, X[:, 3] + 2.0], axis=1
    ).astype("float32")

    # 1. Multi-output regression: after training to tiny loss, eval predictions must fit targets (R^2 > 0.5)
    data_reg = core.prepare(X, raw, "regression", seed=0)
    cfg_reg = families.complete(
        {"family": "tabm", "width": 32, "depth": 1, "dropout": 0.0},
        "tabular",
        (5,),
        data_reg["out_dim"],
    )
    torch.manual_seed(0)
    tr_reg = core.Trainer(
        families.tabular_model(cfg_reg, 5, data_reg["out_dim"]), data_reg, lr=1e-2, batch=32
    )
    tr_reg.fit(30)
    ev_reg = tr_reg.evaluate("va")
    assert tr_reg.last_train_loss < 0.05
    assert ev_reg["r2"] > 0.5, f"multi-output regression eval ruined by log_softmax: {ev_reg}"

    # 2. Multilabel: eval logits must be able to be positive and achieve non-zero F1
    y_ml = (raw > raw.mean(0)).astype(int)
    data_ml = core.prepare(X, y_ml, "multilabel", seed=0)
    cfg_ml = families.complete(
        {"family": "tabm", "width": 32, "depth": 1, "dropout": 0.0},
        "tabular",
        (5,),
        data_ml["out_dim"],
    )
    torch.manual_seed(0)
    tr_ml = core.Trainer(
        families.tabular_model(cfg_ml, 5, data_ml["out_dim"]), data_ml, lr=1e-2, batch=32
    )
    tr_ml.fit(30)
    ev_ml = tr_ml.evaluate("va")
    assert tr_ml.last_train_loss < 0.1
    assert ev_ml["f1_macro"] > 0.5, f"multilabel eval ruined by log_softmax: {ev_ml}"


def test_a2_zoo_seq_02_tcl_crashes_under_autocast():
    """Was: ops_tensorly.TCL.forward crashed under float16/bfloat16 autocast because tensordot rejected mixed dtypes on mode >= 1."""
    m = ops_tensorly.TCL((16, 8, 8), (8, 4, 4)).train()
    x = torch.randn(2, 16, 8, 8)
    for dt in (torch.bfloat16, torch.float16):
        with torch.autocast("cpu", dtype=dt):
            y = m(x)
        assert y.shape == (2, 8, 4, 4) and torch.isfinite(y).all()


def test_a2_zoo_seq_03_diff_time_embed_crashes_on_fp16_and_fp64():
    """Was: ops_diffusion.TimeEmbed.forward passed float32 sinusoidal() directly into t_mlp, crashing on float16 and float64 models."""
    for dt in (torch.float16, torch.float64):
        m = (
            families.build(
                {"family": "ddpm_resnet", "width": 16, "depth": 1, "dropout": 0.0},
                "hsi_diffusion",
                (7, 8, 8),
                3,
            )
            .to(dt)
            .eval()
        )
        x = torch.randn(2, 7, 8, 8, dtype=dt)
        with torch.no_grad():
            y = m(x)
        assert y.shape == (2, 3, 8, 8) and y.dtype == dt and torch.isfinite(y).all()


def test_a2_zoo_seq_04_gat_overflows_fp16():
    """Was: ops_graph.GAT.nodes masked non-neighbours with -1e9, overflowing float16 (sibling of BUG-122)."""
    m = ops_graph.GAT(n=4, i=8, o=16, heads=2).half().eval()
    h = torch.randn(2, 4, 8, dtype=torch.float16)
    a = torch.tensor(
        [[[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float16,
    ).expand(2, 4, 4)
    out = m.nodes(h, a)
    assert out.shape == (2, 4, 16) and torch.isfinite(out).all()


def test_a2_zoo_seq_05_ops_freq_crashes_on_non_fp32_dtypes():
    """Was: AFNO2D, SpectralConv/FNOBlock, GlobalFilter and SpectralGlobalFilter cast inputs to float32/cfloat without matching weights, crashing on fp16/bf16/fp64."""
    cases = [
        (
            ops_freq.AFNO2D(8, 2),
            torch.randn(2, 4, 4, 8),
            (torch.float16, torch.bfloat16, torch.float64),
        ),
        (
            ops_freq.SpectralConv(8, 8, (4, 4), 2),
            torch.randn(2, 8, 4, 4),
            (torch.float16, torch.bfloat16, torch.float64),
        ),
        (ops_freq.GlobalFilter(8, (4, 4)), torch.randn(2, 4, 4, 8), (torch.bfloat16,)),
        (ops_freq.SpectralGlobalFilter(8), torch.randn(2, 8, 4, 4), (torch.bfloat16,)),
    ]
    for mod, x, dtypes in cases:
        for dt in dtypes:
            m = mod.to(dt).eval()
            with torch.no_grad():
                y = m(x.to(dt))
            assert y.dtype == dt and torch.isfinite(y).all()
        mod.float()


def test_a2_zoo_seq_06_tensor_hosvd_integer_overflow_fp16_crash_and_zero_rank():
    """Was: dlnet/tensor.py overflowed uint8/int16/uint16 in M @ M.T, crashed on float16, and returned multilinear_rank > shape on zero tensors."""
    rng = np.random.default_rng(0)
    img_u8 = rng.integers(0, 255, size=(8, 8, 3), dtype=np.uint8)
    sv_u8 = tensor.mode_singular_values(img_u8, 0)
    sv_64 = tensor.mode_singular_values(img_u8.astype(np.float64), 0)
    assert np.allclose(sv_u8, sv_64, rtol=1e-5), f"uint8 overflow: {sv_u8} vs {sv_64}"

    arr_f16 = rng.normal(size=(4, 5, 6)).astype(np.float16)
    sv_f16 = tensor.mode_singular_values(arr_f16, 0)
    assert np.isfinite(sv_f16).all()

    zeros = np.zeros((3, 4, 5))
    ranks = tensor.multilinear_rank(zeros)
    assert all(1 <= r <= s for r, s in zip(ranks, zeros.shape, strict=True)), (
        f"ranks {ranks} exceed shape {zeros.shape}"
    )


def test_a2_zoo_seq_07_mamba3_fp64_and_mambavision_fp16_dtype_crashes():
    """Was: Mamba3 crashed on float64 due to hardcoded float32 state/qr cast and MambaVisionMixer crashed on float16 due to .float() A_log/D."""
    m3 = ops_v21.Mamba3Block(16, d_state=16, headdim=16).double().eval()
    with torch.no_grad():
        y3 = m3(torch.randn(2, 8, 16, dtype=torch.float64))
    assert y3.dtype == torch.float64 and torch.isfinite(y3).all()

    mv = ops_seq2.MambaVisionBlock(16).half().eval()
    with torch.no_grad():
        yv = mv(torch.randn(2, 8, 16, dtype=torch.float16))
    assert yv.dtype == torch.float16 and torch.isfinite(yv).all()


def test_a2_zoo_seq_08_fp16_eps_underflow_produces_nan_on_zero_inputs_and_padding():
    """Was: 1e-12/1e-8 eps underflowed to 0 in float16, producing NaN in SGFormer, SwinV2 WindowAttention, AGNNConv, RWKV7 and Escort."""
    # SGFormer full_attention_conv (incomplete BUG-124 fix)
    sg = ops_graph2.full_attention_conv(
        torch.zeros(1, 4, 2, 8, dtype=torch.float16),
        torch.randn(1, 4, 2, 8, dtype=torch.float16),
        torch.randn(1, 4, 2, 8, dtype=torch.float16),
    )
    assert torch.isfinite(sg).all(), "SGFormer produced NaN on zero queries in float16"

    # SwinV2 WindowAttention on non-multiple-of-window size (padded pixels have k=0)
    wa = ops_lib.WindowAttention(12, [7, 7], [0, 0], heads=3, version=2).half().eval()
    with torch.no_grad():
        yw = wa(torch.randn(2, 5, 9, 12, dtype=torch.float16))
    assert torch.isfinite(yw).all(), "WindowAttention v2 produced NaN on padded input in float16"

    # AGNNConv on zero node features
    agnn = ops_pyg.AGNNConv(3).half().eval()
    a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float16)
    assert torch.isfinite(agnn.nodes(torch.zeros(1, 3, 4, dtype=torch.float16), a)).all()

    # RWKV7 on zero input
    rwkv = ops_v21.RWKV7Block(16, 2).half().eval()
    assert torch.isfinite(rwkv(torch.zeros(1, 4, 16, dtype=torch.float16))).all()

    # Escort on zero vector
    esc = ops_basic.Escort().half()
    assert torch.isfinite(esc(torch.zeros(2, 8, dtype=torch.float16))).all()


def test_a2_zoo_seq_09_masked_softmax_fp16_zeroes_large_negative_valid_logits():
    """Was: ops_pyg._masked_softmax used fill=finfo.min/2 (-32752 in fp16), which exceeded valid logits < -32752 and zeroed all weights."""
    e = torch.tensor([[[-40000.0, -40000.0, 0.0]]], dtype=torch.float16)
    mask = torch.tensor([[[True, True, False]]])
    w = ops_pyg._masked_softmax(e, mask, dim=2)
    expected = torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float16)
    assert torch.allclose(w, expected, atol=1e-3), f"got {w}, expected {expected}"


def test_a2_zoo_seq_10_sgformer_single_node_antialigned_qk_nan():
    """Was: ops_graph2.full_attention_conv divided by den = q.k + n = -1 + 1 = 0 on a 1-node graph with q = -k."""
    qs = torch.ones(1, 1, 1, 4)
    ks = -torch.ones(1, 1, 1, 4)
    vs = torch.ones(1, 1, 1, 4)
    out = ops_graph2.full_attention_conv(qs, ks, vs)
    assert torch.isfinite(out).all(), f"SGFormer produced {out}"


def test_a2_zoo_seq_11_tensor_lora_rank_validation_and_reapply_breaks_merge():
    """Was: TensorLoRALinear raised ZeroDivisionError on rank=0 and apply_tensor_lora re-wrapped TensorLoRALinear.base, breaking merge."""
    with pytest.raises(ValueError):
        tensor_lora.TensorLoRALinear(nn.Linear(8, 8), fmt="lora", rank=0)

    m = nn.Sequential(nn.Linear(8, 8))
    tensor_lora.apply_tensor_lora(m, fmt="lora", rank=2)
    tensor_lora.apply_tensor_lora(m, fmt="lora", rank=2)
    tensor_lora.merge_tensor_lora(m)
    assert isinstance(m[0], nn.Linear)


def test_a2_zoo_seq_12_missing_builder_validations_in_v18_domain_prim_static():
    """Was: builders accepted invalid configs that crashed at forward/init (SDTABlock scales=1, GatedCNNBlock c=1, even moving_avg, odd d_model, upsample list scale+size, StaticExpr squeeze axis=None)."""
    # SDTABlock scales=1 (incomplete BUG-124 fix)
    with pytest.raises(ValueError, match="sdta_block"):
        OPS["sdta_block"].build(
            (8, 8, 8), "map", scales=1, heads=4, expand=2.0, pos_emb=False, ls=1e-6
        )

    # GatedCNNBlock c=1, conv_ratio=0.5 -> conv_channels=0
    with pytest.raises(ValueError, match="gated_cnn_block"):
        OPS["gated_cnn_block"].build((1, 8, 8), "map", expansion=2.0, kernel=3, conv_ratio=0.5)

    # DLinear / TimeMixer even moving_avg
    with pytest.raises(ValueError):
        OPS["dlinear"].build((4, 16), "ser", moving_avg=4, individual=0)

    # TimeXer odd d_model
    with pytest.raises(ValueError):
        OPS["timexer"].build(
            (4, 16), "ser", patch_len=8, d_model=15, heads=1, e_layers=1, dropout=0.0
        )

    # ops_prim upsample with list scale + size
    up = OPS["upsample"].build(
        (4, 4, 4), "map", scale=[2, 2], size=[8, 8], mode="bilinear", align_corners=False
    )
    assert up(torch.randn(2, 4, 4, 4)).shape == (2, 4, 8, 8)

    # StaticExpr squeeze with axis=None
    se = ops_static.StaticExpr(
        [{"shape": [1, 4], "dtype": "float32", "learned": True}],
        [{"op": "squeeze", "in": [0], "axis": None}],
    )
    assert se().shape == (4,)


def test_a2_zoo_seq_13_causal_conv1d_k1_dead_and_spectral_conv_size1_dead_weight():
    """Was: CausalConv1d(k=1) returned x unchanged (skipping conv) and SpectralConv on H=1 overwrote weights[0] with weights[1]."""
    cc = ops_seq2.CausalConv1d(8, k=1)
    x = torch.randn(2, 5, 8)
    y = cc(x)
    assert not torch.equal(x, y), "CausalConv1d(k=1) skipped its convolution completely"
    y.sum().backward()
    assert cc.conv.weight.grad is not None and cc.conv.weight.grad.abs().sum() > 0

    sc = ops_freq.SpectralConv(4, 4, (1, 4), modes=2)
    sc(torch.randn(2, 4, 1, 4)).sum().backward()
    assert sc.weights[0].grad.abs().sum() > 0, "SpectralConv weights[0] was completely overwritten"


def test_a2_zoo_seq_14_combinator_moe_topk_k0_and_residual_drop_path_1_produce_nan():
    """Was: MoE(mode='topk', k=0) and Residual(drop_path=1.0) were accepted by core.build_model and produced NaN."""
    with pytest.raises(ValueError):
        zoo_core.build_model(
            {
                "spec": {
                    "op": "moe",
                    "experts": {"n": 2, "body": {"op": "linear_act", "out": 16, "act": "relu"}},
                    "mode": "topk",
                    "k": 0,
                },
                "input": {"kind": "vec", "dims": [16]},
                "out_dim": 2,
                "head": "none",
            }
        )

    with pytest.raises(ValueError):
        zoo_core.build_model(
            {
                "spec": {
                    "op": "res",
                    "body": {"op": "linear_act", "out": 16, "act": "relu"},
                    "drop_path": 1.0,
                },
                "input": {"kind": "vec", "dims": [16]},
                "out_dim": 2,
                "head": "none",
            }
        )
