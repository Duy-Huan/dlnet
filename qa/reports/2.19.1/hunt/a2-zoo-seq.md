# DLNet 2.19.1 Bug Hunt Report — `a2-zoo-seq`

Area: Module zoo, part 2 (sequence, graph, primitive, tensor, diffusion, frequency, tabular/domain, and non-vision/non-HSI ops) plus `dlnet/tensor.py` and `dlnet/tensor_lora.py`.

Baseline: `origin/dev` commit `92a8715` (v2.19.1).

Pytest failing suite: `qa/reports/2.19.1/hunt/test_a2-zoo-seq.py`

```
============================== 14 failed in 3.47s ==============================
```

Summary by severity:
- Critical: 1 (`a2-zoo-seq-01`)
- High: 7 (`a2-zoo-seq-02` .. `a2-zoo-seq-08`)
- Medium: 6 (`a2-zoo-seq-09` .. `a2-zoo-seq-14`)
- Low: 0

---

## a2-zoo-seq-01: `Head(mode="ensemble")` applies `log_softmax` across outputs when `out_dim > 1`, silently destroying TabM evaluation on multi-output regression and multilabel classification

Severity: critical
Affected: `dlnet/zoo/core_blocks.py` (`Head.forward`), lines 211–218; `dlnet/zoo/core.py` (`build_model`), lines 421–426; `dlnet/zoo/families.py` (`complete`), lines 387–393
Impact: Every TabM family (`tabm`, `tabm_plr`, `tabm_mini`, `tabm_packed`) trains to near-zero loss on multi-output regression and multilabel classification, yet produces completely invalid, strictly non-positive evaluation and inference predictions. Multi-output regression yields catastrophic negative `R^2` (e.g. `-1.84` on a trivial linear 3-target problem), and multilabel classification can never predict a single positive label (`F1 = 0.000` always because `Trainer.evaluate` thresholds `out > 0`).
Reproduction:
```python
import numpy as np, torch
from dlnet import core
from dlnet.zoo import families

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)).astype("float32")
raw = np.stack([X[:, 0] + X[:, 1] + 5.0, X[:, 2] - X[:, 0] + 10.0, X[:, 3] + 2.0], 1).astype(
    "float32"
)

for task, y in [("regression", raw), ("multilabel", (raw > raw.mean(0)).astype(int))]:
    data = core.prepare(X, y, task, seed=0)
    cfg = families.complete(
        {"family": "tabm", "width": 32, "depth": 1, "dropout": 0.0},
        "tabular",
        (5,),
        data["out_dim"],
    )
    torch.manual_seed(0)
    tr = core.Trainer(families.tabular_model(cfg, 5, data["out_dim"]), data, lr=1e-2, batch=32)
    tr.fit(30)
    print(task, "train_loss=", round(tr.last_train_loss, 4), "eval=", tr.evaluate("va"))
```
Actual:
```
regression train_loss= 0.0041 eval= {'rmse': 1.8772, 'r2': -1.8442, 'score': -1.8772}
  eval preds min=-4.1317 max=-0.1283 >0 count=0
multilabel train_loss= 0.0351 eval= {'f1_macro': 0.0, 'f1_micro': 0.0, 'hamming_accuracy': 0.5, 'subset_accuracy': 0.1, 'score': 0.0}
  eval preds min=-48.9602 max=0.0000 >0 count=0
```
Expected: For multi-output regression, `Head(mode="ensemble")` in eval mode must average member predictions (`y.mean(1)`), achieving high `R^2` matching the low training MSE. For multilabel classification, each label is an independent binary logit trained with `BCEWithLogitsLoss`, so eval must aggregate per-label logits/probabilities across the `k` members (e.g. `y.mean(1)` or `logit(sigmoid(y).mean(1))`), never softmax across labels. `BUG-032` (`test_bug_032_an_ensemble_trains_on_several_targets`) intended to make TabM work on multi-output regression and multilabel, but only checked `tr.last_train_loss < first` and never inspected `tr.evaluate("va")`.
Root cause: `Head.forward` (`dlnet/zoo/core_blocks.py:216-218`) guesses the task solely from `y.shape[-1] == 1`:
```python
if y.shape[-1] == 1:
    return y.mean(1)
return torch.logsumexp(torch.log_softmax(y, -1), 1) - math.log(self.k)
```
Any multi-output regression (`out_dim > 1`) or multilabel (`out_dim > 1`) model falls into the `log_softmax` branch.
Suggested fix: Pass the task (or distinct head modes `ensemble_cls`, `ensemble_reg`, `ensemble_multilabel`, or an explicit `task` argument on `Head`) from `build_model` / `families.complete`: use `y.mean(1)` for regression, `torch.logit(torch.sigmoid(y).mean(1).clamp(1e-6, 1 - 1e-6))` (or `y.mean(1)`) for multilabel, and `torch.logsumexp(torch.log_softmax(y, -1), 1) - math.log(self.k)` only for multiclass classification. Check exported `model.py` templates as well so inference matches.

---

## a2-zoo-seq-02: `TCL` (`tcl` op) crashes under `float16` and `bfloat16` `torch.autocast`

Severity: high
Affected: `dlnet/zoo/ops_tensorly.py` (`TCL.forward`), lines 66–70
Impact: Any model containing the registered `tcl` (Tensor Contraction Layer) op crashes immediately on the first forward pass under `torch.autocast` (`bfloat16` or `float16`), which `dlnet.core.Trainer` enables by default on CUDA GPUs.
Reproduction:
```python
import torch
from dlnet.zoo.ops_tensorly import TCL

m = TCL((16, 8, 8), (8, 4, 4)).train()
x = torch.randn(2, 16, 8, 8)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = m(x)
```
Actual:
```
RuntimeError: both inputs should have same dtype
```
Expected: `TCL.forward` should succeed under `float16` and `bfloat16` autocast, like `TTConv` and `TensorRegression` in the same module.
Root cause: On loop iteration `i = 0`, `torch.tensordot(x, factor_0, ...)` dispatches through `torch.mm`, which autocast converts to `bfloat16`/`float16`, returning a low-precision `x`. On iteration `i = 1`, `x` is `bfloat16`/`float16` while `factor_1` is still `float32`; `torch.tensordot` itself validates matching dtypes before reaching `mm` and raises `RuntimeError`.
Suggested fix: Cast the factor to `x.dtype` (or use `torch.einsum` / `F.linear` on the moved axis, which participates in autocast): `f = getattr(self, f"factor_{i}").to(x.dtype)` inside `TCL.forward`.

---

## a2-zoo-seq-03: `TimeEmbed` (`diff_time_embed`) crashes on `float16` and `float64` models, breaking all four diffusion families

Severity: high
Affected: `dlnet/zoo/ops_diffusion.py` (`sinusoidal`, `TimeEmbed.forward`), lines 55–62 and 100–105
Impact: All four diffusion model families (`sr3_unet`, `ddpm_resnet`, `dit_sr`, `adaln_net`) start with `diff_time_embed` and crash on `.half()` (`float16`) or `.double()` (`float64`) models.
Reproduction:
```python
import torch
from dlnet.zoo import families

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
    m(torch.randn(2, 7, 8, 8, dtype=dt))
```
Actual:
```
RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Half
RuntimeError: mat1 and mat2 must have the same dtype, but got Float and Double
```
Expected: Calling `.half()` or `.double()` on `TimeEmbed` or any diffusion family should run cleanly in that dtype (just like all other blocks in `ops_diffusion.py`: `diff_resblock`, `diff_unet`, `dit_block`, `dit_patchify`, `dit_final`, `diff_adaln_zero`).
Root cause: `sinusoidal()` computes frequencies and sin/cos in `torch.float32` and returns a `float32` tensor; `TimeEmbed.forward` feeds it directly into `self.t_mlp(...)` without `.to(x.dtype)`.
Suggested fix: Cast the sinusoidal embedding before `t_mlp`: `e = self.t_mlp(sinusoidal(x[:, -1, 0, 0] * GAMMA_SCALE, self.emb).to(x.dtype))`. Also guard `half == 1` (`dim == 2`) in `sinusoidal` (`max(half - 1, 1)`) so direct callers with `dim=2` do not hit `ZeroDivisionError`.

---

## a2-zoo-seq-04: `GAT` (`gat`, `gat_net`) overflows `-1e9` under `float16` (unfixed sibling of BUG-122)

Severity: high
Affected: `dlnet/zoo/ops_graph.py` (`GAT.nodes`), line 90
Impact: Any graph model using `gat` or the `gat_net` family crashes immediately when cast to `float16` (`.half()`).
Reproduction:
```python
import torch
from dlnet.zoo.ops_graph import GAT

m = GAT(n=4, i=8, o=16, heads=2).half().eval()
h = torch.randn(2, 4, 8, dtype=torch.float16)
a = torch.zeros(2, 4, 4, dtype=torch.float16)
m.nodes(h, a)
```
Actual:
```
RuntimeError: value cannot be converted to type c10::Half without overflow
```
Expected: `GAT.nodes` should produce finite outputs in `float16`, just like `GATv2` (`ops_more.py:153`) and `TransformerConv` (fixed in BUG-122).
Root cause: Line 90 uses `e.masked_fill(~mask, -1e9)`, which exceeds the `float16` representable range (`[-65504, 65504]`). Because `mask` includes `torch.eye(n)` (every node always attends to at least itself), `float("-inf")` is safe here without producing NaN.
Suggested fix: Replace `-1e9` with `float("-inf")` in `dlnet/zoo/ops_graph.py:90`.

---

## a2-zoo-seq-05: `ops_freq` Fourier ops crash on `float16`, `bfloat16`, or `float64` due to mismatched parameter dtypes

Severity: high
Affected: `dlnet/zoo/ops_freq.py` (`GlobalFilter.forward` line 79, `AFNO2D.forward` lines 155–166, `SpectralConv.forward` lines 224–231, `SpectralGlobalFilter.forward` line 513)
Impact: Casting models containing `afno`, `afno_block`, `spectral_conv`, `fno_block`, `global_filter`, `gfnet_block`, or `spectral_gf` to `float16`, `bfloat16`, or `float64` crashes in `forward`.
Reproduction:
```python
import torch
from dlnet.zoo import ops_freq

ops_freq.AFNO2D(8, 2).double()(torch.randn(2, 4, 4, 8, dtype=torch.float64))
ops_freq.SpectralConv(8, 8, (4, 4), 2).half()(torch.randn(2, 8, 4, 4, dtype=torch.float16))
ops_freq.GlobalFilter(8, (4, 4)).bfloat16()(torch.randn(2, 4, 4, 8, dtype=torch.bfloat16))
ops_freq.SpectralGlobalFilter(8).bfloat16()(torch.randn(2, 8, 4, 4, dtype=torch.bfloat16))
```
Actual:
```
AFNO2D       fp64: RuntimeError: expected scalar type Double but found Float
AFNO2D       fp16: RuntimeError: expected scalar type Float but found Half
AFNO2D       bf16: RuntimeError: expected scalar type Float but found BFloat16
SpectralConv fp64: RuntimeError: expected scalar type ComplexFloat but found ComplexDouble
SpectralConv fp16: RuntimeError: expected scalar type ComplexFloat but found ComplexHalf
SpectralConv bf16: NotImplementedError: view_as_complex is only supported for half, float and double tensors, but got a tensor of scalar type: BFloat16
GlobalFilter bf16: NotImplementedError: view_as_complex is only supported for half, float and double tensors, but got a tensor of scalar type: BFloat16
```
Expected: Module docstring (`ops_freq.py:34`) states "FFTs run in float32 (as GFNet and AFNO do) and cast back". Upcasting inputs to `float32` must be paired with upcasting weights (`.float()`) before complex view / einsum, then casting back to `dtype`.
Root cause: `AFNO2D`, `SpectralConv`, `GlobalFilter`, and `SpectralGlobalFilter` cast `x` to `x.float()` (and allocate `out` as `torch.cfloat` / `torch.float32`) while leaving `self.w1`/`self.w2`/`self.b1`/`self.b2`/`self.weights`/`self.complex_weight` in the model's `dtype` (`float16`, `bfloat16`, or `float64`).
Suggested fix: Cast parameters to `float32` inside the float32 spectral computation (e.g. `self.w1.float()`, `torch.view_as_complex(w.float())`, `torch.view_as_complex(self.complex_weight.float())`) before multiplying/contracting, or preserve `float64` when `x.dtype == torch.float64`.

---

## a2-zoo-seq-06: `dlnet/tensor.py` silently overflows on integer arrays (`uint8`/`int16`/`uint16`), crashes on `float16`, and returns invalid ranks on zero tensors

Severity: high
Affected: `dlnet/tensor.py` (`mode_singular_values`, `multilinear_rank`), lines 25–36
Impact:
1. Calling `mode_singular_values`, `multilinear_rank`, `hosvd_error_bound`, or `compress_report` on integer image/HSI arrays (`uint8`, `int16`, `uint16`) silently overflows `M @ M.T`, producing wildly wrong singular values (95.9% relative error on `uint8`, 68.0% on `int16`, 44.9% on `uint16`).
2. Calling them on `float16` arrays crashes with `TypeError: array type float16 is unsupported in linalg`.
3. Calling `multilinear_rank` on an all-zero tensor `np.zeros((3, 4, 5))` returns `[4, 5, 6]`, exceeding the tensor's own shape `(3, 4, 5)` and causing `compress_report` to report `ranks=[4, 5, 6]` and `stored_fraction=1.833`.
Reproduction:
```python
import numpy as np
from dlnet import tensor

img = np.random.default_rng(0).integers(0, 255, size=(8, 8, 3), dtype=np.uint8)
print("uint8 :", tensor.mode_singular_values(img, 0))
print("float64:", tensor.mode_singular_values(img.astype(np.float64), 0))
print("zeros rank:", tensor.multilinear_rank(np.zeros((3, 4, 5))))
tensor.mode_singular_values(np.ones((4, 5, 6), dtype=np.float16), 0)
```
Actual:
```
uint8  : [35.066 14.238 10.470  9.354  0.     0.     0.     0.   ]
float64: [1811.342 465.731 422.011 389.298 356.309 299.819 215.997 200.531]
zeros rank: [4, 5, 6]
TypeError: array type float16 is unsupported in linalg
```
Expected: `mode_singular_values` should compute accurate singular values regardless of numeric input dtype (by converting to `np.float64`), and `multilinear_rank` must always return ranks in `[1, T.shape[mode]]` (and `<= min(M.shape)`).
Root cause:
- `mode_singular_values` performs `G = M @ M.T` in the raw input dtype (overflowing narrow integers and failing `eigvalsh` on `float16`).
- `multilinear_rank` computes `np.searchsorted(np.cumsum(w) / max(w.sum(), 1e-300), energy) + 1`: when `w` is all zeros, `cumsum / 1e-300` is all zeros, so `searchsorted` returns `len(w)`, and `+ 1` returns `len(w) + 1 > T.shape[mode]`.
Suggested fix: Cast `M = unfold(np.asarray(T, dtype=np.float64), mode)` in `mode_singular_values` (and `np.asarray(T, dtype=np.float64)` in `hosvd`). In `multilinear_rank`, if `w.sum() <= 0`, append `1`, and clamp `min(int(np.searchsorted(...)) + 1, len(w))`.

---

## a2-zoo-seq-07: `Mamba3` crashes on `float64` and `MambaVisionMixer` crashes on `float16` due to inconsistent `.float()` casts

Severity: high
Affected: `dlnet/zoo/ops_v21.py` (`mamba3_recurrence`, `Mamba3.forward`), lines 369–388, 424–431; `dlnet/zoo/ops_seq2.py` (`MambaVisionMixer.forward`), line 426
Impact:
- `mamba3_block`, `scan2d_block(mixer="mamba3")`, and the `mamba3` timeseries family all crash with `RuntimeError` when run in `float64`.
- `mambavision_block` crashes with `RuntimeError` when run in `float16`.
Reproduction:
```python
import torch
from dlnet.zoo import ops_v21, ops_seq2

ops_v21.Mamba3Block(16, d_state=16, headdim=16).double()(torch.randn(2, 8, 16, dtype=torch.float64))
ops_seq2.MambaVisionBlock(16).half()(torch.randn(2, 8, 16, dtype=torch.float16))
```
Actual:
```
Mamba3Block      fp64: RuntimeError: expected scalar type Double but found Float
MambaVisionBlock fp16: RuntimeError: expected scalar type Float but found Half
```
Expected: Both blocks should support `float16` and `float64`, matching sibling mixers (`mamba_block`, `mamba2_block`, `rwkv7_block`, `kda_block`, `fox_block`, `mla_block`, `gated_deltanet_block`, `mlstm_block`).
Root cause:
- In `mamba3_recurrence`, `s` and `ang` are initialized with `dtype=torch.float32` and `qr` is explicitly cast to `qr.float()` in `torch.einsum("bhpn,bhn->bhp", s, qr.float())`, while `k_prev`, `v_prev`, and `dt` stay `float64`. The first state update promotes `s` to `float64`, causing `einsum(float64, float32)` to fail.
- In `MambaVisionMixer.forward`, `self.A_log.float()` and `self.D.float()` are passed as `float32` to `selective_scan` while `x`, `dt`, `bb`, `cc` are `float16`, causing `torch.einsum("bdl,dn->bdln", delta, A)` to fail.
Suggested fix: In `mamba3_recurrence`, cast all inputs to a single compute dtype (`acc = torch.float64 if v.dtype == torch.float64 else torch.float32`) consistently. In `MambaVisionMixer.forward`, cast `x, dt, bb, cc` to `float32` (and cast the output back to `h.dtype`) or drop `.float()` on `A_log`/`D` as `ops_seq.Mamba` does.

---

## a2-zoo-seq-08: `float16` epsilon underflow (`1e-12`/`1e-8` -> `0.0`) produces `NaN` on zero inputs or padding in `SGFormer` (incomplete BUG-124 fix), `WindowAttention` v2, `AGNNConv`, `RWKV7`, and `Escort`

Severity: high
Affected:
- `dlnet/zoo/ops_graph2.py` (`full_attention_conv`), lines 274–275
- `dlnet/zoo/ops_lib.py` (`shifted_window_attention`, version 2), line 74
- `dlnet/zoo/ops_pyg.py` (`AGNNConv.nodes`), line 233
- `dlnet/zoo/ops_v21.py` (`RWKV7Attention.forward`), line 169
- `dlnet/zoo/ops_basic.py` (`Escort.forward`), line 34
Impact: In `float16`, `1e-12` and `1e-8` round to exact `0.0` (smallest positive `float16` subnormal is `5.96e-8`). As a result:
- `SGFormer` `full_attention_conv` (just patched for zero queries/keys in v2.19.1 BUG-124) still produces `NaN` on zero queries/keys in `float16`.
- `WindowAttention` (Swin v2) produces `NaN` on ANY non-multiple-of-window spatial input (e.g. `5x9` with `window=[7, 7]`) in `float16`, because zero-padding with Swin v2's zeroed key bias creates zero keys whose `F.normalize` divides `0 / 0`, and softmax spreads `NaN` to all real pixels in the window.
- `AGNNConv` (zero node features), `RWKV7` (zero token input), and `Escort` (zero vector, contradicting its docstring) all produce `NaN` in `float16`.
Reproduction:
```python
import torch
from dlnet.zoo import ops_graph2, ops_lib, ops_pyg, ops_v21, ops_basic

print(
    "SGFormer:",
    torch.isfinite(
        ops_graph2.full_attention_conv(
            torch.zeros(1, 4, 2, 8, dtype=torch.float16),
            torch.randn(1, 4, 2, 8, dtype=torch.float16),
            torch.randn(1, 4, 2, 8, dtype=torch.float16),
        )
    )
    .all()
    .item(),
)
print(
    "WinAttnV2:",
    torch.isfinite(
        ops_lib.WindowAttention(12, [7, 7], [0, 0], 3, version=2).half()(
            torch.randn(2, 5, 9, 12, dtype=torch.float16)
        )
    )
    .all()
    .item(),
)
a = torch.tensor([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float16)
print(
    "AGNNConv:",
    torch.isfinite(ops_pyg.AGNNConv(3).half().nodes(torch.zeros(1, 3, 4, dtype=torch.float16), a))
    .all()
    .item(),
)
print(
    "RWKV7:",
    torch.isfinite(ops_v21.RWKV7Block(16, 2).half()(torch.zeros(1, 4, 16, dtype=torch.float16)))
    .all()
    .item(),
)
print(
    "Escort:",
    torch.isfinite(ops_basic.Escort().half()(torch.zeros(2, 8, dtype=torch.float16))).all().item(),
)
```
Actual:
```
SGFormer: False
WinAttnV2: False
AGNNConv: False
RWKV7: False
Escort: False
```
Expected: All five ops should return finite tensors on zero inputs/padding in `float16`.
Root cause: `clamp_min(1e-12)`, `F.normalize(..., eps=1e-12)` (PyTorch default), and `+ 1e-8` all become `0.0` when evaluated in `float16`.
Suggested fix: Use `eps = max(1e-12, torch.finfo(x.dtype).tiny)` (or `torch.finfo(x.dtype).eps` / compute the norm in `float32` and cast back) in `full_attention_conv`, `shifted_window_attention`, `AGNNConv`, `RWKV7Attention`, and `Escort`. Also check `ops_v18.XCA` (`F.normalize`), `ops_pyg.sym_norm` (`clamp_min(1e-12)`), `ops_graph.renormalize` (`clamp_min(1e-12)`), and `ops_graph2.rw_landing_probs` (`clamp_min(1e-12)`).

---

## a2-zoo-seq-09: `ops_pyg._masked_softmax` (v2.19.1 BUG-122 fix) silently zeroes valid attention weights in `float16` when valid logits are below `-32752`

Severity: medium
Affected: `dlnet/zoo/ops_pyg.py` (`_masked_softmax`), lines 46–50
Impact: Affects `TransformerConv` and `AGNNConv` in `float16`. Whenever valid neighbour scores fall below `-32752.0` (which is still finite in `float16`, min `-65504.0`), masked non-neighbour entries receive a *larger* fill value (`-32752.0`) than the valid entries, capturing 100% of softmax mass before `* mask` zeroes them out — silently outputting all-zero attention weights instead of weights summing to 1 over neighbours.
Reproduction:
```python
import torch
from dlnet.zoo.ops_pyg import _masked_softmax

e = torch.tensor([[[-40000.0, -40000.0, 0.0]]], dtype=torch.float16)
mask = torch.tensor([[[True, True, False]]])
print(_masked_softmax(e, mask, dim=2))
```
Actual:
```
tensor([[[0., 0., 0.]]], dtype=torch.float16)
```
Expected: `tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float16)` — softmax over the two valid entries `[-40000, -40000]` equals `[0.5, 0.5]`, independent of any additive shift.
Root cause: The v2.19.1 BUG-122 patch set `fill = torch.finfo(e.dtype).min / 2` (`-32752.0` for `float16`) instead of `-inf` to avoid `NaN` on isolated nodes (all-False rows).
Suggested fix: Mask with `float("-inf")` and guard all-False rows explicitly:
```python
has_any = mask.any(dim=dim, keepdim=True)
safe = torch.where(has_any, e.masked_fill(~mask, float("-inf")), torch.zeros_like(e))
return torch.softmax(safe, dim=dim) * mask
```
This never overflows, never distorts valid logits of any magnitude, gives exact zeros on isolated nodes, and produces finite gradients on backward.

---

## a2-zoo-seq-10: `SGFormer` `full_attention_conv` produces `NaN` on 1-node graphs when `q` and `k` are anti-aligned

Severity: medium
Affected: `dlnet/zoo/ops_graph2.py` (`full_attention_conv`), lines 278–280
Impact: On a 1-node graph (`n = 1`), if normalized `qs` and `ks` point in opposite directions (`qs = -ks`), the denominator `einsum(qs, ks.sum(1)) + n` equals `-1 + 1 = 0`, producing `NaN`.
Reproduction:
```python
import torch
from dlnet.zoo.ops_graph2 import full_attention_conv

print(full_attention_conv(torch.ones(1, 1, 1, 4), -torch.ones(1, 1, 1, 4), torch.ones(1, 1, 1, 4)))
```
Actual:
```
tensor([[[[nan, nan, nan, nan]]]])
```
Expected: Finite attention output (no division by zero).
Root cause: `qs` and `ks` are normalized to unit Frobenius norm over `(1, 2, 3)`. For `n = 1` (single node, single head), `||q_0|| = ||k_0|| = 1`, so `q_0 . k_0` can reach `-1`, making `den = q_0 . k_0 + 1 = 0`.
Suggested fix: Clamp the denominator away from zero: `den = (torch.einsum("bnhm,bhm->bnh", qs, ks.sum(1)).unsqueeze(-1) + n).clamp_min(1e-6)`.

---

## a2-zoo-seq-11: `TensorLoRALinear` raises `ZeroDivisionError` on `rank=0` / `n=0`, and re-applying `apply_tensor_lora` corrupts the model and breaks `merge_tensor_lora`

Severity: medium
Affected: `dlnet/tensor_lora.py` (`TensorLoRALinear.__init__` lines 107, 131; `apply_tensor_lora` lines 185–204)
Impact:
1. Passing `rank=0` (or negative `rank`, or `n <= 0` for `kronecker`) raises unhandled `ZeroDivisionError` / raw tensor shape `RuntimeError` instead of a clear `ValueError`.
2. Calling `apply_tensor_lora` on a model that already contains `TensorLoRALinear` layers (e.g. re-adapting or stacking without merging first) wraps the inner `TensorLoRALinear.base` (`nn.Linear`) in a nested `TensorLoRALinear`, after which `merge_tensor_lora` crashes with `AttributeError: 'TensorLoRALinear' object has no attribute 'in_features'`.
Reproduction:
```python
import torch
from torch import nn
from dlnet import tensor_lora

tensor_lora.TensorLoRALinear(nn.Linear(8, 8), fmt="lora", rank=0)  # ZeroDivisionError

m = nn.Sequential(nn.Linear(8, 8))
tensor_lora.apply_tensor_lora(m, fmt="lora", rank=2)
tensor_lora.apply_tensor_lora(m, fmt="lora", rank=2)
tensor_lora.merge_tensor_lora(m)
```
Actual:
```
ZeroDivisionError: division by zero
AttributeError: 'TensorLoRALinear' object has no attribute 'in_features'
```
Expected: `TensorLoRALinear` should validate `rank >= 1` (and `n >= 1` for `kronecker`) with `ValueError`. `apply_tensor_lora` should not descend into existing `TensorLoRALinear` modules (either skip them or raise a clear `ValueError` instructing the user to merge first).
Root cause: Missing validation of `rank` and `n` in `__init__`; `apply_tensor_lora` walks `model.named_modules()`, which visits `TensorLoRALinear` itself and sees its `.base` attribute as an `nn.Linear` child.
Suggested fix: Validate `if rank < 1: raise ValueError(...)` and `if n < 1: raise ValueError(...)` in `TensorLoRALinear.__init__`. In `apply_tensor_lora`, skip `mod` when `isinstance(mod, TensorLoRALinear)`.

---

## a2-zoo-seq-12: Missing builder/runtime validations in `ops_v18`, `ops_domain`/`ops_more`, `ops_prim`, and `ops_static`

Severity: medium
Affected:
- `dlnet/zoo/ops_v18.py` (`_sdta_block` line 365; `_gated_cnn_block` line 107)
- `dlnet/zoo/ops_domain.py` (`MovingAvg` line 118; `PositionalEmbedding` line 265; `_timemixer` line 249; `_timexer` line 390) & `dlnet/zoo/ops_more.py` (`_dlinear` line 85)
- `dlnet/zoo/ops_prim.py` (`_upsample` line 362)
- `dlnet/zoo/ops_static.py` (`StaticExpr.forward` line 159)
Impact: Valid-looking configurations pass builder validation and then crash at init or forward time with raw PyTorch errors:
1. `_sdta_block` (patched in v2.19.1 BUG-124) still allows `scales=1` (e.g. `c=8, scales=1, heads=4`), where `SDTABlock` creates 1 conv of width 8 but `forward` chunks input into 2 chunks of width 4 (`RuntimeError`).
2. `_gated_cnn_block` allows `c=1, conv_ratio=0.5`, where `conv_channels = int(0.5 * 1) = 0`, crashing `nn.Conv2d(..., groups=0)`.
3. `_dlinear` and `_timemixer` allow even `moving_avg` (e.g. `4`), where `MovingAvg` pads `(k - 1) // 2 = 1` on each side, producing length `T - 1` and crashing `x - trend` (`RuntimeError: size 16 vs 15`).
4. `_timexer` allows odd `d_model` (e.g. `d_model=15, heads=1`), crashing `PositionalEmbedding` (`pe[:, 1::2] = cos(...)`, size 7 vs 8).
5. `ops_prim._upsample` only clears `scale` when `size` is set for scalar `scale`, not list `scale` (`scale=[2, 2], size=[8, 8]`), so `nn.Upsample` builds and then crashes at forward (`ValueError: only one of size or scale_factor should be defined`).
6. `ops_static.StaticExpr` runs `a[0].squeeze(s["axis"])`, crashing with `TypeError` when `axis` is `None` (no-arg squeeze).
Reproduction:
```python
import torch
from dlnet.zoo import OPS, ops_static

OPS["sdta_block"].build((8, 8, 8), "map", scales=1, heads=4, expand=2.0, pos_emb=False, ls=1e-6)(
    torch.randn(2, 8, 8, 8)
)
OPS["gated_cnn_block"].build((1, 8, 8), "map", expansion=2.0, kernel=3, conv_ratio=0.5)
OPS["dlinear"].build((4, 16), "ser", moving_avg=4, individual=0)(torch.randn(2, 4, 16))
OPS["timexer"].build((4, 16), "ser", patch_len=8, d_model=15, heads=1, e_layers=1, dropout=0.0)
OPS["upsample"].build(
    (4, 4, 4), "map", scale=[2, 2], size=[8, 8], mode="bilinear", align_corners=False
)(torch.randn(2, 4, 4, 4))
ops_static.StaticExpr(
    [{"shape": [1, 4], "dtype": "float32", "learned": True}],
    [{"op": "squeeze", "in": [0], "axis": None}],
)()
```
Actual:
```
sdta_block scales=1: RuntimeError: Given groups=8, weight of size [8, 1, 3, 3], expected input[2, 4, 8, 8] to have 8 channels, but got 4 channels instead
gated_cnn_block c=1: ValueError: groups must be a positive integer
dlinear moving_avg=4: RuntimeError: The size of tensor a (16) must match the size of tensor b (15) at non-singleton dimension 1
timexer d_model=15: RuntimeError: The expanded size of the tensor (7) must match the existing size (8) at non-singleton dimension 1
upsample scale=[2,2] size=[8,8]: ValueError: only one of size or scale_factor should be defined
StaticExpr squeeze axis=None: TypeError: squeeze() received an invalid combination of arguments - got (NoneType)
```
Expected: Each builder should reject invalid parameters cleanly with `ValueError` (for `sdta_block`, `gated_cnn_block`, `dlinear`/`timemixer`, `timexer`), `_upsample` should set `sc = None` whenever `sz` is given regardless of whether `scale` is a list, and `StaticExpr` should call `a[0].squeeze()` when `s.get("axis") is None`.
Root cause: Incomplete boundary checks in the respective builders and `StaticExpr.forward`.
Suggested fix:
- `_sdta_block`: add `s < 2` to the rejection condition.
- `_gated_cnn_block`: check `conv_channels < 1`.
- `MovingAvg` / `_dlinear` / `_timemixer`: require odd `moving_avg >= 1` (or pad `(k - 1) // 2` left and `k // 2` right).
- `PositionalEmbedding` / `_timexer`: slice `div[: d_model // 2]` for `pe[:, 1::2]` (matching `ops_basic.SinePos:376`) or require even `d_model`.
- `_upsample`: check `if scale is None or sz: sc = None` before converting list `scale`.
- `StaticExpr.forward`: `y = a[0].squeeze() if s.get("axis") is None else a[0].squeeze(s["axis"])`.

---

## a2-zoo-seq-13: `CausalConv1d(k=1)` silently skips its convolution (dead weights) and `SpectralConv` overwrites `weights[0]` when a non-last spatial size is `1`

Severity: medium
Affected: `dlnet/zoo/ops_seq2.py` (`CausalConv1d.forward`), line 205; `dlnet/zoo/ops_freq.py` (`SpectralConv`), lines 216–231
Impact:
1. `CausalConv1d(d, k=1)` allocates a trainable `nn.Conv1d(d, d, 1, groups=d)` with weights and bias, but `forward()` returns `x` unchanged (identity), so the layer does nothing and receives `None` gradients.
2. `SpectralConv` (and `FNOBlock`) on any 2D/3D input with a non-last spatial dimension equal to `1` (e.g. `(C, 1, W)`) constructs overlapping positive and negative corner slices (`0:1` and `-1:None`, both index `0`). `weights[1]` completely overwrites `weights[0]` in `out[idx] = ...`, leaving half the spectral parameters dead with exact zero gradient.
Reproduction:
```python
import torch
from dlnet.zoo import ops_seq2, ops_freq

cc = ops_seq2.CausalConv1d(8, k=1)
x = torch.randn(2, 5, 8)
y = cc(x)
print("CausalConv1d(k=1) == identity:", torch.equal(x, y))

sc = ops_freq.SpectralConv(4, 4, (1, 4), modes=2)
sc(torch.randn(2, 4, 1, 4)).sum().backward()
print(
    "SpectralConv H=1 weights[0].grad:",
    sc.weights[0].grad.abs().sum().item(),
    "weights[1].grad:",
    sc.weights[1].grad.abs().sum().item(),
)
```
Actual:
```
CausalConv1d(k=1) == identity: True
SpectralConv H=1 weights[0].grad: 0.0 weights[1].grad: 35.68956756591797
```
Expected: `CausalConv1d(k=1)` should apply its 1x1 depthwise convolution (without slicing off padding); `SpectralConv` should not allocate or overwrite duplicate corner slices when `s == 1`.
Root cause:
- `CausalConv1d.forward` writes `self.conv(x.transpose(2, 1))[..., : -self.pad].transpose(1, 2) if self.pad else x`, bypassing `self.conv` instead of only bypassing the `[..., : -self.pad]` slice.
- `SpectralConv` clamps `modes` to `max(1, min(modes, s // 2))` even when `s == 1` (`s // 2 == 0`), then iterates all `2^(n-1)` sign combinations, colliding `slice(0, 1)` and `slice(-1, None)`.
Suggested fix:
- `CausalConv1d.forward`: `y = self.conv(x.transpose(2, 1)); return (y[..., : -self.pad] if self.pad else y).transpose(1, 2)`.
- `SpectralConv`: only emit the negative-frequency corner along axes with `s >= 2` (or reject `s < 2` on non-last axes).

---

## a2-zoo-seq-14: `MoE(mode="topk", k=0)` and `Residual(drop_path=1.0)` pass `core.build_model` and silently produce `NaN`

Severity: medium
Affected: `dlnet/zoo/core_blocks.py` (`Residual.forward` line 24, `MoE.forward` lines 99–101); `dlnet/zoo/core.py` (`_build` lines 317–320, 368–372)
Impact: Building a spec with `{"op": "moe", "mode": "topk", "k": 0, ...}` or `{"op": "res", "drop_path": 1.0, ...}` passes `core.check` and `core.build_model` (because `core.check` traces in eval mode where `drop_path` is inactive, and `core.check` only inspects shapes, not NaNs), and then produces all-`NaN` tensors in training.
Reproduction:
```python
import torch
from dlnet.zoo import core

m_moe = core.build_model(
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
).train()
print("MoE k=0 finite:", torch.isfinite(m_moe(torch.randn(2, 16))).all().item())

m_res = core.build_model(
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
).train()
print("Residual drop_path=1.0 finite:", torch.isfinite(m_res(torch.randn(2, 16))).all().item())
```
Actual:
```
MoE k=0 finite: False
Residual drop_path=1.0 finite: False
```
Expected: `core._build` (and `MoE.__init__` / `Residual.__init__`) should reject `k < 1` and `drop_path` outside `[0, 1)` with `ValueError`.
Root cause: `MoE` masks all experts to `-inf` when `k == 0`, so `softmax([-inf, -inf])` yields `NaN`; `Residual` divides `y * keep / (1 - self.p)` where `keep == 0` and `1 - self.p == 0`, yielding `0 / 0 = NaN`.
Suggested fix: Validate `if k < 1: raise ValueError("moe topk needs k >= 1")` and `if not 0.0 <= drop_path < 1.0: raise ValueError("drop_path must be in [0, 1)")` in `core._build` (and in `MoE.__init__` / `Residual.__init__`).

---

## Checked and fine

- **Systematic sweep (462 `(op, kind, dims)` combinations across 25 target zoo modules)**: verified forward/backward finite outputs, gradient flow to every trainable parameter, `state_dict` round-trip equivalence, and `copy.deepcopy` equivalence across `ops_basic`, `ops_diffusion`, `ops_domain`, `ops_fla`, `ops_freq`, `ops_gen`, `ops_graph`, `ops_graph2`, `ops_lib`, `ops_modern`, `ops_more`, `ops_more_fields`, `ops_next`, `ops_paper`, `ops_prim`, `ops_prim_tensor`, `ops_pyg`, `ops_seq`, `ops_seq2`, `ops_tabm`, `ops_tensorly`, `ops_text`, `ops_v18`, `ops_v21`, and `ops_vec`.
- **Hyperparameter space sweep**: tested every non-default choice in `op.space` for all non-primitive ops in scope; all built and backpropagated with finite gradients and no dead parameters.
- **Causality sweep**: verified strict prefix invariance (`prefix_diff == 0.0`) on `attn_seq(causal=1)`, `transformer_block(causal=1)`, `mamba_block`, `mamba2_block`, `mamba3_block`, `gated_deltanet_block`, `mlstm_block`, `gla_block`, `retention_block`, `hgrn2_block`, `linear_attn_block` (both `normalize=False` and `True`), `gsa_block`, `rebased_block`, `rwkv7_block`, `kda_block`, `fox_block`, `mla_block`, `gated_attn_block(causal=1)`, and `diff_attn_block(causal=1)`. (`mambavision_block` is intentionally bidirectional via `padding="same"` symmetric convs per NVlabs/MambaVision.)
- **Mamba-2 chunk invariance**: verified `Mamba2(chunk=16)`, `Mamba2(chunk=64)`, and `Mamba2(chunk=1)` agree to `<= 1.2e-7` across lengths `1, 7, 16, 17, 33`.
- **Graph isolated nodes / empty edges / self-loops**: verified all 22 graph ops (`ops_graph`, `ops_graph2`, `ops_pyg`, `ops_more`) in `float32` and `bfloat16` autocast produce finite forward outputs and finite gradients (including `DenseGATConv` / `Polynormer` on isolated nodes).
- **Batch size 1 in train mode**: ops using `nn.BatchNorm1d` (`norm`, `gps_layer`, `sgformer`, `patchtst` when `B=C=n=1`) raise PyTorch's standard `ValueError` on 1-element batches; `dlnet/core.py` `Trainer.fit` explicitly skips batches with `len(b) < 2`, so this is handled in training.
- **Tensor-LoRA core math and v2.19.1 BUG-121 fix**: verified all 4 formats (`lora`, `tt`, `tr`, `kronecker`) with and without bias in `float32`/`float64`/`float16` and under `float16`/`bfloat16` autocast: zero-init equals frozen base, merged equals unmerged output, base weights stay frozen, gradients reach every trainable parameter (including `shared_a` for Kronecker), `expected_params == n_trainable`, and `tt_svd` exact reconstruction for 1-, 2-, and 3-core factorizations.
- **v2.19.1 BUG-123 (`ops_static.py` `rpow`)**: verified `StaticExpr` `rpow` in `float32`, `float64`, and `float16`.
- **Grammar search (`space.population`, `space.offspring`) and `cost.estimate`**: verified across `vec`, `seq`, `ser`, `graph`, `ids`, `pointset`, `text`, and `hsi_diffusion` families.

## Not reproduced

- **Unregistered index tensors on CUDA in `PairDots` (`ops_graph.py:293`) and `FMInteraction` (`ops_vec.py:100`)**: both store `self.i, self.j = torch.triu_indices(...)` as plain Python attributes rather than `register_buffer(..., persistent=False)` (unlike `BilinearInteraction` in `ops_more_fields.py:114`). On CPU/meta this did not crash; on CUDA it leaves index tensors on CPU (forcing host-to-device copies or breaking strict device-consistency tools), which cannot be reproduced without a GPU.
- **`GatedDeltaNet` `A_log` initialization (`ops_seq2.py:106`)**: `torch.log(torch.empty(heads).uniform_(0, 16))` has theoretical probability ~`2^-24` per element of drawing `0.0` and yielding `-inf` (unlike `Mamba2` and `KDA`, which use `uniform_(1, 16)`), not reproduced in normal runs.

## Not covered

- CUDA GPU execution and CUDA-specific `torch.autocast("cuda", dtype=torch.float16)` / `channels_last` paths (container is CPU-only).
- Vision and HSI zoo files (`ops_cnn.py`, `ops_img.py`, `ops_more_img.py`, `ops_next_mobile.py`, `ops_sr.py`, `ops_deepinv.py`, `ops_inn.py`, `ops_hsi*.py`, `families_hsi.py`, image portions of `families_vision.py`), covered by hunter `a1-zoo-vision`.
- Numerical equivalence against external third-party libraries (`torch_geometric`, `fla`, `mamba_ssm`, `timm`, `tltorch`), which are not installed in `localhost/dlnet-dev` and are verified in dedicated CI workflows (`scripts/verify_*.py`).
