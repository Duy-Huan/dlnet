# DLNet 2.19.1 Bug Hunt — `a3-paper`

Area: Paper import (`dlnet/paper/`, `dlnet/paper_import/`), vendoring (`dlnet/vendor/`), toolbox (`dlnet/toolbox/`), and figures (`dlnet/diagram.py`, `dlnet/latex.py`).
Base commit: `92a8715` (`v2.19.1`).

Failing test suite: `qa/reports/2.19.1/hunt/test_a3-paper.py`

```text
python -m pytest -q qa/reports/2.19.1/hunt/test_a3-paper.py --tb=line
19 failed, 4 warnings in 2.63s
```

Severity summary: **4 critical, 8 high, 7 medium, 0 low** (19 findings total).

---

## a3-paper-01: `hsi.fcls` greedy active-set solver returns silently suboptimal abundance vectors
Severity: critical
Affected: `dlnet/toolbox/hsi/unmixing.py` (`_solve_fcls_pixel`), lines 88–115
Impact: Linear spectral unmixing silently returns wrong abundance fractions on realistic multi-endmember scenes (5 of 50 random 5-endmember problems), completely dropping endmembers that carry >50% of the true optimal abundance while producing a strictly worse L2 reconstruction residual.
Reproduction:
```python
import numpy as np
from scipy.optimize import minimize
from dlnet.toolbox import hsi

rng = np.random.default_rng(121)
em = rng.uniform(0.0, 1.0, size=(5, 8))
em[1] = 0.7 * em[0] + 0.3 * rng.uniform(0.0, 1.0, size=8)
em[2] = 0.5 * em[0] + 0.5 * em[3] + 0.05 * rng.normal(size=8)
y = rng.uniform(0.0, 1.5, size=(1, 1, 8))

a_fcls = hsi.fcls(y, em)[0, 0]
loss_fcls = float(np.sum((em.T @ a_fcls - y[0, 0]) ** 2))
sol = minimize(
    lambda a: float(np.sum((em.T @ a - y[0, 0]) ** 2)),
    np.full(5, 0.2),
    bounds=[(0.0, 1.0)] * 5,
    constraints={"type": "eq", "fun": lambda a: np.sum(a) - 1.0},
    method="SLSQP",
    options={"ftol": 1e-14},
)
print(loss_fcls, sol.fun, np.round(a_fcls, 4), np.round(sol.x, 4))
```
Actual:
```text
fcls_loss=1.562338 vs opt_loss=1.538049
a_fcls = [0.     0.6652 0.3348 0.     0.    ]
a_opt  = [0.5926 0.1864 0.221  0.     0.    ]
```
Expected: The global minimum of the strictly/weakly convex QP `min ||E^T a - y||_2^2 s.t. a >= 0, sum(a) = 1` (Heinz & Chang, 2001, cited in the docstring).
Root cause: `_solve_fcls_pixel` starts with all endmembers active and greedily removes `argmin(sol)` whenever any entry is negative, never checking KKT dual multipliers (Lagrange multipliers) to re-enter a prematurely dropped variable. Removing one variable can turn a previously negative variable positive in the true optimum, so monotonic elimination stalls at a suboptimal face of the simplex.
Suggested fix: Replace `_solve_fcls_pixel` with a proper KKT-verified active-set solver (Lawson-Hanson NNLS / Heinz-Chang FCLS with dual-variable re-entry) or projected gradient / Dykstra / simplex-constrained QP, and verify optimality via KKT stationarity in tests.

---

## a3-paper-02: `paper_import` silently drops operator arguments (`alpha`, `dilation`, `divisor_override`, `antialias`) and misparses positional `std`/`var` `unbiased`
Severity: critical
Affected: `dlnet/paper_import/graph.py` (`_arith` lines 536–544, `_reduce_ops` lines 751–794)
Impact: Importing PyTorch models that use `torch.add(a, b, alpha=...)`, `torch.sub(a, b, alpha=...)`, `F.max_pool2d(..., dilation=2)`, `F.avg_pool2d(..., divisor_override=...)`, `F.interpolate(..., antialias=True)`, or positional `x.std(1, False)` / `x.std(1, True)` / `x.var(1, False, True)` succeeds without raising `ImportUnsupported` and silently emits a network with matching parameter counts that computes completely wrong outputs.
Reproduction:
```python
import torch, torch.nn as nn, torch.nn.functional as F
from dlnet.paper_import import rebuild_check


class AddAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.head = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 3)

    def forward(self, x):
        return self.head(torch.add(self.l1(x), self.l2(x), alpha=0.5))


print(rebuild_check(AddAlpha().eval(), "vec", [8], classes=3))
```
Actual:
```text
AddAlpha:            level=C diff=0.4795 params=612vs612
DilatedMaxPoolValid: level=C diff=0.1184 params=260vs260
AvgPoolDivisor:      level=C diff=0.0429 params=260vs260
InterpolateAntialias:level=C diff=0.0112 params=260vs260
StdPositionalFalse:  level=C diff=0.0947 params=36vs36
StdPositionalTrue:   level=C diff=None (unmatched tensors, params=36vs8 because unbiased=True was read as keepdim=True!)
```
Expected: Each call either preserves the argument faithfully (e.g. `dilation` and `divisor` are already supported by `ops_prim.py`'s `pooling` op; `layers.py` already handles `divisor_override` for `nn.AvgPool*`) or raises `ImportUnsupported` when an option has no card equivalent (such as `antialias=True` in `nn.Upsample`).
Root cause:
- `_arith` ignores `n.kwargs.get("alpha")` on `add`/`sub`/`rsub`/`iadd`/`isub` (same in `dlnet/paper_import/static.py` lines 258–267).
- `_reduce_ops` omits `"dilation": _arg(n, 4, "dilation", 1)` for `max_pool*` and `"divisor": _arg(n, 6, "divisor_override")` for `avg_pool*`.
- `_reduce_ops` drops `antialias` on `F.interpolate`.
- `_reduce_ops` reads `keepdim` from positional arg 2 (`_arg(n, 2, "keepdim", False)`) for `std`/`var`, whereas `Tensor.std(dim, unbiased=True, keepdim=False)` puts `unbiased` at positional index 2 and `keepdim` at positional index 3.
Suggested fix: Pass `dilation` and `divisor` into `pooling` args; scale the second operand by `alpha` (or refuse `alpha != 1`) in both `graph.py` and `static.py`; support or refuse `antialias=True` on `interpolate`; and handle `(dim, unbiased, keepdim)` positional arguments properly for `std` and `var`.

---

## a3-paper-03: `paper_import` silently computes outer-product indexing instead of paired fancy indexing on `x[:, idx1, idx2]`
Severity: critical
Affected: `dlnet/paper_import/static.py` (`_getitem_tensor`), lines 407–410
Impact: Indexing a tensor with two integer sequences (e.g. `x[:, [0, 1, 2, 3], [3, 2, 1, 0]]`) silently compiles to two sequential `index_axis` nodes producing shape `(B, 4, 4)` instead of PyTorch's paired `(B, 4)`. When followed by a `cls` head, global average pooling collapses the extra axis so even the output shape matches `(B, classes)`, silently yielding wrong logits.
Reproduction:
```python
import torch, torch.nn as nn
from dlnet.paper_import import rebuild_check


class PairedIndexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(4, 4)

    def forward(self, x):
        return self.head(x[:, [0, 1, 2, 3], [3, 2, 1, 0]])


torch.manual_seed(0)
print(rebuild_check(PairedIndexNet().eval(), "seq", [8, 8], classes=4))
```
Actual:
```text
{'nodes': 2, 'params_official': 20, 'params_card': 20, 'unmatched_official': [], 'unmatched_card': [], 'level': 'C', 'max_abs_diff': 0.8001571297645569}
```
Expected: Either exact paired indexing (or raising `ImportUnsupported` when more than one sequence index appears in a single `__getitem__` tuple), never silent outer-product semantics.
Root cause: `_getitem_tensor` loops over `idx` independently and emits one `index_axis` (`torch.index_select`) per integer list/tuple without checking whether multiple fancy indices appear in the same indexing expression.
Suggested fix: In `_getitem_tensor`, count sequence indices in `idx`; if more than one is present, raise `ImportUnsupported` (or add a dedicated paired-gather primitive).

---

## a3-paper-04: `hsi.nfindr` fails on small-scale cubes (absolute `1e-12` determinant threshold) and stalls on degenerate initial simplices
Severity: critical
Affected: `dlnet/toolbox/hsi/unmixing.py` (`nfindr`), lines 59–74
Impact: Simplex volume scales as `scale^(p - 1)`. On a clean noiseless synthetic cube with reflectance scaled by `1e-3` and `p = 6` endmembers (or reflectance in `[0, 0.2]` with `p >= 12`), `nfindr` stops immediately and returns random initial pixels (`1/6` endmembers found), whereas multiplying the exact same cube by `1000` finds `6/6`. Similarly, on cubes with repeated background spectra, any initial sample containing duplicate vertices produces identically zero cofactors for every column, so `nfindr` exits with `0/4` pure endmembers.
Reproduction:
```python
import numpy as np
from dlnet.toolbox import hsi

rng = np.random.default_rng(0)
em_true = np.eye(6, 8) * 1e-3
w = rng.dirichlet(np.ones(6), size=(10, 10))
for i in range(6):
    w[0, i] = np.eye(6)[i]
cube = w @ em_true
_, coords_small = hsi.nfindr(cube, n_endmembers=6, seed=0)
_, coords_unit = hsi.nfindr(cube * 1000.0, n_endmembers=6, seed=0)
print("scale=1e-3:", sum(r == 0 and c < 6 for r, c in coords_small), "/ 6")
print("scale=1.0: ", sum(r == 0 and c < 6 for r, c in coords_unit), "/ 6")
```
Actual:
```text
scale=1e-3: 1 / 6
scale=1.0:  6 / 6
N-FINDR with 96% zero background (degenerate init): found 0/4 pure endmembers
```
Expected: N-FINDR is mathematically scale-invariant (scaling the cube scales all simplex volumes equally and must produce identical endmember coordinates) and should initialize a non-degenerate simplex when linearly independent pixels exist.
Root cause: Line 70 tests `float(vols[best_j]) > best_vol + 1e-12` with an absolute tolerance `1e-12` instead of relative tolerance (or normalizing PCA scores before computing determinants), and lines 59–61 draw `p` random pixels without verifying that the initial simplex is non-singular (`det != 0`).
Suggested fix: Standardize/normalize `red_flat` (e.g. divide by `max(np.max(np.abs(red_flat)), 1e-300)`) before forming `aug`, use a relative improvement check `vols[best_j] > best_vol * (1.0 + 1e-12)`, and initialize vertices greedily (farthest-point / QR pivoting) or resample when `best_vol == 0`.

---

## a3-paper-05: `paper.build` crashes on every card containing a `static` node (`standalone.Unsupported: a relative import inside a definition`)
Severity: high
Affected: `dlnet/zoo/ops_static.py` (`_activation_table`, lines 13–17), surfaced via `dlnet/paper/package.py` (`_write_model_py`, line 168) and `dlnet/standalone.py` (line 181)
Impact: `dlnet paper build` crashes with `dlnet.standalone.Unsupported` on every card that contains any `static` node — including every imported model with a constant tensor, index table, or computed weight expression.
Reproduction:
```python
import tempfile
from pathlib import Path
import torch, torch.nn as nn
from dlnet import paper
from dlnet.paper_import import card_of, to_yaml


class ConstNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.const = torch.ones(1, 4)
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x + self.const)


with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "tiny.yaml"
    p.write_text(to_yaml(card_of(ConstNet().eval(), "vec", [4], 2, "Tiny")), encoding="utf-8")
    paper.build(paper.load(p), out=Path(td) / "out", log=lambda *_: None)
```
Actual:
```text
dlnet.standalone.Unsupported: a relative import inside a definition
```
Expected: `paper.build` writes a standalone `model.py` package for cards with `static` nodes.
Root cause: When `ops_static.py` was split out of `ops_prim.py`, `_activation_table()` was added with `from .ops_prim import ACT` inside the function body. `StaticExpr.__init__` references `_activation_table`, so `dlnet/standalone.py` walks `_activation_table`, hits `ast.ImportFrom` with `level > 0` inside a function, and raises `Unsupported`.
Suggested fix: Move `ACT` into a shared leaf module (or into `ops_static.py` / a small `ops_act.py` imported at module level by both `ops_prim.py` and `ops_static.py`) so `_activation_table` has no function-local relative import. Also check whether `paper.build` should copy `<card>.constants.npz` into `pkg` when present.

---

## a3-paper-06: `diagram.svg` crashes on `graph` specs with `share`, `param`, `static`, or merge ops other than `concat`/`add`/`mul`
Severity: high
Affected: `dlnet/diagram.py` (`_graph`), lines 361–398
Impact: `diagram.svg()` and `diagram.write()` (called by `dlnet paper build`) crash with `ValueError` on almost every imported PyTorch paper card: any card with shared weights (`share`), learned parameters/buffers (`param`), constants (`static`), or merges (`sub`, `div`, `matmul`, `stack`, `einsum`, `mha`, `attention`, `where`, `compare`, `maximum`, `minimum`, `pow2`, `complex`, `linear_fn`, `conv_fn`).
Reproduction:
```python
import torch, torch.nn as nn
from dlnet import diagram, paper
from dlnet.paper_import import card_of


class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.randn(1, 8))
        self.fc = nn.Linear(8, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(self.fc(self.fc(x + self.p)) - x)


arch = paper.to_arch(card_of(M().eval(), "vec", [8], 4, "M"), 4)
diagram.svg(arch, title="M")
```
Actual:
```text
ValueError: unknown op 'param'
# Also reproduced individually:
# shared_linear -> ValueError: linear: unknown parameter(s) ['share']
# sub_merge     -> ValueError: unknown op 'sub'
# einsum_merge  -> ValueError: unknown op 'einsum'
# mha_merge     -> ValueError: unknown op 'mha'
```
Expected: `diagram.svg` renders a valid SVG for every valid `graph` spec that `dlnet.zoo.core.check` accepts.
Root cause: `_graph` only strips `("id", "from")` (forgetting `"share"`), only special-cases `("concat", "add", "mul")` instead of all `ops_prim.MERGES`, and passes `"param"`, `"static"`, and all other merge ops to `layout()` -> `core.check()`, which rejects them as unknown leaf ops (and indexes `src[0]` even when `src` is empty for `param`/`static`).
Suggested fix: Strip `"share"` from `body`, handle `body.get("op") in ("param", "static")` and all ops in `ops_prim.MERGES` directly as labelled blocks using `(k2, d2)` from the already-computed prefix graph `_out(...)`, and guard `src` being empty.

---

## a3-paper-07: `paper_import` breaks weight sharing for functional layers (`F.linear`/`F.conv2d`), `nn.MultiheadAttention`, and layers reused as the final head
Severity: high
Affected: `dlnet/paper_import/graph.py` (`add` line 333, `_finish` lines 916–936) and `dlnet/zoo/core.py` (`_graph` lines 255–302)
Impact: Importing models with shared `F.linear`/`F.conv2d`/`F.layer_norm`, shared `nn.MultiheadAttention`, or a `nn.Linear` reused as both hidden layer and final classifier silently creates unshared duplicate parameters (doubling parameter counts, failing `rebuild_check`/`verify` as level C, and training untied weights).
Reproduction:
```python
import torch, torch.nn as nn, torch.nn.functional as F
from dlnet.paper_import import rebuild_check


class SharedFuncLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(8, 8) * 0.1)
        self.b = nn.Parameter(torch.zeros(8))
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        x = F.relu(F.linear(x, self.w, self.b))
        x = F.relu(F.linear(x, self.w, self.b))
        return self.head(x)


print(rebuild_check(SharedFuncLinear().eval(), "vec", [8], classes=4))
```
Actual:
```text
SharedFuncLinear: level=C, params_official=108, params_card=180
SharedMHA:        level=C, params_official=1156, params_card=2244
SharedHead:       level=C, params_official=72, params_card=144
```
Expected: `params_card == params_official` and `level == "B"`, with shared weights tied to the same underlying `nn.Module` instance.
Root cause:
1. `graph.py` line 333 restricts weight sharing to `isinstance(ref, str)`, excluding functional layers whose `ref` is a `list` of parameter names (e.g. `["w", "b"]`).
2. `dlnet/zoo/core.py` handles `mha` inside `if how in MERGES: ... continue` (lines 255–285), bypassing the `if n.get("share") is not None:` block at line 298.
3. `graph.py` `_finish` pops the last `linear` node to become the external `head` even when `"share" in last`, severing weight tying with the earlier node.
Suggested fix: Allow tuple/list `ref` in `graph.py` line 333 (`isinstance(ref, str | list)` with `tuple(ref)` key); support `n.get("share")` inside `core.py`'s `MERGES` branch for `mha`; and in `_finish`, do not strip a `linear` node into a separate `head` if `"share" in last` (or if its `id` is referenced by another node's `share`).

---

## a3-paper-08: `paper_import` crashes on models with optional `None` forward arguments (`def forward(self, x, mask=None): if mask is not None: ...`)
Severity: high
Affected: `dlnet/paper_import/graph.py` (`_trace`, lines 36–46)
Impact: Common PyTorch architectures with optional arguments like `mask=None` or `key_padding_mask=None` crash with an unhandled `TypeError` during `nodes_of`/`card_of`/`draft` instead of importing cleanly.
Reproduction:
```python
import torch.nn as nn, torch.nn.functional as F
from dlnet.paper_import import rebuild_check


class OptionalMaskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, 8), nn.Linear(8, 4)

    def forward(self, x, mask=None):
        h = F.relu(self.fc1(x))
        if mask is not None:
            h = h * mask
        return self.fc2(h)


rebuild_check(OptionalMaskNet().eval(), "vec", [8], classes=4)
```
Actual:
```text
TypeError: unsupported operand type(s) for *: 'Tensor' and 'NoneType'
While executing %mul : [num_users=1] = call_function[target=operator.mul](args = (%relu, %mask), kwargs = {})
```
Expected: `OptionalMaskNet` imports cleanly and passes `rebuild_check` at level `B`, matching `_ConcreteTracer.trace()`'s documented behavior (`# forward(x, mask=None, ...): the other arguments keep their defaults`).
Root cause: `_ConcreteTracer.trace()` extracts default keyword arguments into `concrete_args` (`tracing.py` lines 107–111), but plain `_Tracer().trace(model)` in `_trace()` (`graph.py` line 39) is called without `concrete_args`. Because a `torch.fx.Proxy` is not `None`, `if mask is not None:` silently evaluates to `True` during plain tracing without raising an exception, so `_ConcreteTracer` is never invoked and `_Values(gm).run(x)` crashes executing the dead branch with `mask=None`.
Suggested fix: Pass the same default-argument `concrete_args` dictionary to `_Tracer().trace(model, concrete_args)` (or put that logic in `_Tracer.trace` so both `_Tracer` and `_ConcreteTracer` inherit it).

---

## a3-paper-09: `OFFICIAL_MODEL_PY` (v2.19.1 BUG-125 fix) omits `__getattr__` on `stub_modules`, crashing on `from <stub> import ...`, and `draft()` drops `official.method`
Severity: high
Affected: `dlnet/paper/package.py` (`OFFICIAL_MODEL_PY`, lines 68–72) and `dlnet/paper_import/card.py` (`draft`, lines 59–61)
Impact: Exported level-A packages built with `dlnet paper build` for official repos that use `stub_modules` crash with `ImportError` whenever the authors' file does `from <stub> import Symbol` (the main reason `stub_modules` exists), even though `dlnet paper verify` / `official_model` succeeds on the exact same card. Additionally, `paper_import.draft()` omits `official.method` when writing the card YAML.
Reproduction:
```python
# Model file m.py contains: `from fake_opt_pkg import UnusedSymbol`
# Card has: `official: {..., stub_modules: [fake_opt_pkg], method: predict}`
# `paper.official_model(card, off_dir)` succeeds,
# `paper.build(card, out=out)` -> importing `pkg/model.py` and calling `build_model()` crashes.
# `paper_import.draft(card["official"], off_dir, ...)` omits `method: predict`.
```
Actual:
```text
ImportError: cannot import name 'UnusedSymbol' from 'fake_opt_pkg' (unknown location)
draft has method?: False
```
Expected: `OFFICIAL_MODEL_PY` matches `dlnet/paper/official.py` (`_stub_attr`), allowing attribute and `from <stub> import ...` lookups on stubbed modules while raising `AttributeError` on dunders; and `draft()` serializes `method` alongside `sys_path`/`stub_modules`/`input_ops`/`output_ops`.
Root cause: The v2.19.1 BUG-125 fix added bare `sys.modules[stub] = _types.ModuleType(stub)` to `OFFICIAL_MODEL_PY` without attaching `__getattr__ = _stub_attr` as `dlnet/paper/official.py` lines 16–39 do, and did not add `"method"` to `card.py` line 60.
Suggested fix: Attach the same non-dunder `__getattr__` callable stub helper to each stub module in `OFFICIAL_MODEL_PY`, and add `"method"` (and `"ignore_params"`, `"compare"` if present) to the serialized `official` keys in `dlnet/paper_import/card.py` (`draft`). Also quote `official['repo']`, `official['commit']`, `official['entry']`, and `head_ref` with `_flow(...)` in `draft()` as `to_yaml()` already does.

---

## a3-paper-10: `dlnet vendor add` fails on core zoo ops `nn.conv`, `nn.maxpool`, and `nn.avgpool`
Severity: high
Affected: `dlnet/zoo/ops_paper.py` (lines 24, 51, 60), surfaced via `dlnet/vendor/closure.py` (`_check_local_imports`, line 365)
Impact: Vendoring three of the most fundamental neural network ops (`dlnet vendor add nn.conv`, `nn.maxpool`, `nn.avgpool`) fails with `VendorError`, whereas 269/272 other zoo ops vendor and import cleanly without `dlnet`.
Reproduction:
```python
import tempfile
from dlnet import vendor

with tempfile.TemporaryDirectory() as td:
    vendor.add(td, ["nn.conv", "nn.maxpool", "nn.avgpool"])
```
Actual:
```text
dlnet.vendor.common.VendorError: dlnet.zoo.ops_paper._conv has a relative import inside its body
```
Expected: `nn.conv`, `nn.maxpool`, and `nn.avgpool` vendor cleanly into `lib/nn` and pass `vendor.check()`.
Root cause: `_conv`, `_maxpool`, and `_avgpool` in `dlnet/zoo/ops_paper.py` contain function-local relative imports (`from .ops_prim import nd_of, tup` on line 24, `from .ops_basic import MAXP` on line 51, `from .ops_basic import AVGP` on line 60) even though line 14 already imports `CONV` from `.ops_basic` at module top level.
Suggested fix: Move `MAXP`, `AVGP`, `nd_of`, and `tup` to top-level imports in `dlnet/zoo/ops_paper.py` (no circular import exists with `ops_basic` or `ops_prim`).

---

## a3-paper-11: `hsi.pca`, `hsi.pansharpen_pca`, and `hsi.slic` crash when pixel count `H * W < n_components`
Severity: high
Affected: `dlnet/toolbox/hsi/transform.py` (`pca`, lines 36–47), cascading to `dlnet/toolbox/hsi/enhance.py` (`pansharpen_pca`, line 154) and `dlnet/toolbox/hsi/segment.py` (`slic`, line 48)
Impact: Running `hsi.pca(cube)` (default `n_components=None` -> `B` components) or `pansharpen_pca` on any small HSI patch where `H * W < B` (e.g. a `2 x 2 x 10` or `5 x 5 x 200` hyperspectral patch), or `hsi.slic` on a `2 x 1 x 5` strip, crashes with `ValueError: cannot reshape array of size ...`.
Reproduction:
```python
import numpy as np
from dlnet.toolbox import hsi

patch = np.random.default_rng(0).normal(size=(2, 2, 10))
hsi.pca(patch)
```
Actual:
```text
ValueError: cannot reshape array of size 16 into shape (2,2,10)
```
Expected: Either full `(B, B)` orthonormal components with zero-padded explained variance ratios (via `full_matrices=True` so `scores` is `(H, W, k)`, `comps` is `(k, B)`, `evr` is `(k,)`), or a clear `ValueError` naming `min(H * W, B)` (and updating `pansharpen_pca` / `slic` to request at most `min(H * W, B)`).
Root cause: `pca` validates `k <= b` instead of `k <= min(h * w, b)`, then calls `np.linalg.svd(centered, full_matrices=False)` which returns only `min(h * w, b)` rows in `vt` and `s`, causing `(centered @ comps.T).reshape(h, w, k)` to fail.
Suggested fix: Use `full_matrices=True` in `np.linalg.svd` (padding `eigvals` to length `b` with zeros) so `pca(cube)` works for any `1 <= k <= b` including `H * W < B` and `pansharpen_pca` stays lossless, or cap/pad components cleanly in `pca`.

---

## a3-paper-12: `paper_import` crashes with `KeyError` on static parameter ops using shape sizes (`self.p / x.shape[1]`) and misclassifies constants of leading size 2 as batch-sized
Severity: high
Affected: `dlnet/paper_import/static.py` (`_static_program` lines 258–267, `_static_nodes` lines 55–57)
Impact:
1. Any static expression combining a learned parameter/buffer with a shape-derived scalar (e.g. `self.p / x.shape[1]` or `self.p * x.shape[2]`) crashes with an unhandled `KeyError: 'getitem'`.
2. Because `example_input()` defaults to `batch = 2`, any model creating a constant tensor whose first dimension happens to equal `2` (such as `torch.ones(2, 8)` or `torch.arange(2)`) is misclassified as batch-dependent, causing `torch.ones(2, 8).unsqueeze(0)` to crash with `ValueError: unsqueeze cannot insert before the batch axis` and `torch.arange(2)` to fail with `ImportUnsupported`.
Reproduction:
```python
import torch, torch.nn as nn
from dlnet.paper_import import rebuild_check


class ParamDivSize(nn.Module):
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.rand(1, 8) + 0.5)
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(x + self.p / x.shape[1])


class ConstDim0Is2(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        w = torch.ones(2, 8, device=x.device)
        return self.head((x * w.unsqueeze(0)).sum(dim=1))


rebuild_check(ParamDivSize().eval(), "vec", [8], classes=3)
rebuild_check(ConstDim0Is2().eval(), "seq", [2, 8], classes=3)
```
Actual:
```text
ParamDivSize:  KeyError: 'getitem'
ConstDim0Is2:  ValueError: graph node 'unsqueeze': unsqueeze cannot insert before the batch axis
```
Expected: Both models import cleanly and pass `rebuild_check` at level `B`.
Root cause:
1. `_static_program` skips non-tensor nodes in `visit()`, so size nodes are absent from `pos`, yet lines 260–267 check `isinstance(b, torch.fx.Node)` without checking `_has_tensor(vals.get(b.name))` or resolving scalars with `c()` (same pattern in `permute`, `transpose`, `unsqueeze`, `flatten`, `clamp`, `softmax`, `cat`/`stack`, `sum`/`mean`/`amax`/`amin` inside `_static_program`).
2. `_static_nodes` line 56 checks `v.shape[0] != batch` for zero-tensor-dep ops (`torch.ones(2, 8)`), without checking whether any argument actually depends on `x.shape[0]` (the batch placeholder).
Suggested fix: In `_static_program`, resolve non-tensor FX nodes via `c()` before checking `isinstance(..., torch.fx.Node)` across all binary/shape/reduction steps; in `_static_nodes`, track whether a non-tensor size node descends from `placeholder.shape[0]` (or trace with a prime/larger example batch or check dependency on the batch-size node) instead of comparing `v.shape[0] == batch` on unrelated constants.

---

## a3-paper-13: `latex.write` un-escapes `%`, `#`, `$`, `&`, `{`, `}` in `\label{...}`, `latex.table` crashes on `val: None` references, and `NaN` test scores suppress `\textbf`
Severity: medium
Affected: `dlnet/latex.py` (`write` line 116, `rows` line 50, `table` line 67)
Impact:
1. Run folder names containing `%`, `#`, `$`, `&`, `{`, `}`, `~`, or `^` (e.g. `run_50%_split`) produce broken LaTeX (`\label{tab:run_50%_split}`, where `%` comments out the closing brace and fails LaTeX compilation).
2. A `leaderboard.json` containing a failed reference with `"val": None` crashes `latex.table`/`latex.write` with `TypeError`.
3. When the first model in `top_k` has a `NaN` test score, `max(...)` returns `NaN`, so `r["test"] == best` is False for every row and no model is bolded.
Reproduction:
```python
import json, tempfile
from pathlib import Path
from dlnet import latex

with tempfile.TemporaryDirectory() as td:
    run = Path(td) / "run_50%_#1"
    run.mkdir()
    (run / "leaderboard.json").write_text(
        json.dumps(
            {
                "metric": "accuracy",
                "top_k": [
                    {
                        "name": "top1_div",
                        "params": 1000,
                        "val_mean": 0.9,
                        "val_std": 0.0,
                        "test": {"score": float("nan")},
                        "test_std": 0.0,
                        "n_runs": 1,
                    },
                    {
                        "name": "top2_ok",
                        "params": 1000,
                        "val_mean": 0.85,
                        "val_std": 0.0,
                        "test": {"score": 0.85},
                        "test_std": 0.0,
                        "n_runs": 1,
                    },
                ],
                "reference": [
                    {"name": "SVM", "val": 0.80, "test": {"score": 0.79}},
                    {"name": "RF", "val": None, "test": {"score": 0.75}},
                ],
            }
        ),
        encoding="utf-8",
    )
    latex.write(run)
```
Actual:
```text
latex.write('run_50%_split') -> \label{tab:run_50%_split}
latex.write('run~a^b')       -> \label{tab:runtextasciitilde{}atextasciicircum{}b}
latex ref val=None           -> TypeError: '>' not supported between instances of 'NoneType' and 'float'
latex with NaN test first    -> has \textbf? False
```
Expected: `\label{...}` contains only safe label characters (`[A-Za-z0-9_:-]`), `val: None` references are treated as `-inf` (or skipped), and `best` ignores non-finite scores so the best finite test score is bolded.
Root cause: `write()` runs `esc(run.name).replace("\\", "")`, which strips the backslash from `\%`, `\#`, `\$`, `\&`, `\{`, `\}`, leaving raw active TeX characters; `rows()` uses `x.get("val", float("-inf"))` which returns `None` when the key exists with value `None`; `table()` takes `max` over `r["test"] is not None` without filtering `math.isfinite`.
Suggested fix: Sanitize labels with `re.sub(r"[^A-Za-z0-9_:-]+", "_", run.name).strip("_") or "run"`; in `rows()`, use `x.get("val") if x.get("val") is not None else float("-inf")` (same pattern in `dlnet/toolbox/plot/run_data.py` line 121); in `table()`, filter `r["test"] is not None and math.isfinite(r["test"])`.

---

## a3-paper-14: `dlnet/toolbox/plot/diagnostics.py` crashes on NumPy `ndarray` and `float32` arrays, and `run_data.render_from_run` crashes on `val: None` references
Severity: medium
Affected: `dlnet/toolbox/plot/diagnostics.py` (`_build_confusion` line 39, `_normalize_scores_2d` lines 409–411, `calibration_curve` lines 650–656) and `dlnet/toolbox/plot/run_data.py` (`render_from_run` line 121)
Impact: Passing NumPy arrays (explicitly encouraged by `run_data.py`'s message `"call it from Python with prediction arrays"`) to `confusion_matrix`, `per_class_metrics`, `oa_aa_kappa`, `roc_curve`, `pr_curve`, or `calibration_curve` crashes with `ValueError: The truth value of an array with more than one element is ambiguous`, and passing PyTorch's default `float32` probability array crashes `roc_curve`/`pr_curve`/`calibration_curve` with `TypeError: 'numpy.float32' object is not iterable`. Additionally, `render_from_run("paired_difference", ...)` crashes when any reference entry has `val: None`.
Reproduction:
```python
import numpy as np
from dlnet.toolbox import plot

y_true = np.array([0, 1, 0, 1, 1, 0])
y_pred = np.array([0, 1, 1, 1, 0, 0])
y_prob = np.array([0.1, 0.9, 0.6, 0.8, 0.4, 0.2], dtype=np.float32)
plot.confusion_matrix(y_true, y_pred)
plot.roc_curve(y_true.tolist(), y_prob)
```
Actual:
```text
confusion_matrix(ndarray):                ValueError: The truth value of an array with more than one element is ambiguous
roc_curve(list, float32_ndarray):         TypeError: 'numpy.float32' object is not iterable
pr_curve(list, float32_ndarray):          TypeError: 'numpy.float32' object is not iterable
calibration_curve(list, float32_ndarray): TypeError: 'numpy.float32' object is not iterable
render_from_run paired_difference val=None: TypeError: float() argument must be a string or a real number, not 'NoneType'
```
Expected: All diagnostic plot functions accept standard Python sequences and NumPy arrays (including `float32`), and `render_from_run` skips references whose `val` is `None`.
Root cause: `if not y_true:` evaluates boolean truthiness on an `ndarray` instead of `len(y_true) == 0`; `isinstance(y_score[0], (int, float))` is `False` for `np.float32` (unlike `np.float64`), so `isinstance(..., numbers.Real)` is needed; and `run_data.py` line 121 calls `float(x["val"])` on references without filtering `x.get("val") is not None`.
Suggested fix: Replace `if not y_true` with `if len(y_true) == 0`; use `isinstance(y_score[0], numbers.Real)` (or `not hasattr(y_score[0], "__len__")`) in `_normalize_scores_2d` and `calibration_curve`; and filter `[x for x in refs if x.get("val") is not None]` in `run_data.py`.

---

## a3-paper-15: `hsi.resample_bands` returns all-`NaN` on 1-band cubes or distant Gaussian targets; single `NaN` pixel zeros out `hsi.colorize` and `hsi.band_selection(method='mutual_info')`
Severity: medium
Affected: `dlnet/toolbox/hsi/io.py` (`resample_bands` lines 284–300, `colorize` lines 217–225) and `dlnet/toolbox/hsi/enhance.py` (`_mutual_information` lines 16–20)
Impact:
1. `resample_bands` on a 1-band cube silently produces all `NaN` for both `method="linear"` and `method="gaussian"` (default `fwhm=None`), and produces all `NaN` when Gaussian weights underflow to `0` for out-of-range destination wavelengths.
2. A single `NaN` (no-data/border pixel, routine in remote sensing cubes) turns the entire `colorize()` RGB image completely black (`all 0.0`) and causes `band_selection(..., method="mutual_info")` to silently assign score `0.0` to a perfectly predictive band.
Reproduction:
```python
import numpy as np
from dlnet.toolbox import hsi

print(hsi.resample_bands(np.full((2, 2, 1), 5.0), [500.0], [500.0], method="linear").ravel())
print(
    hsi.resample_bands(
        np.full((2, 2, 3), 5.0), [400.0, 500.0, 600.0], [2000.0], method="gaussian", fwhm=10.0
    ).ravel()
)

rng = np.random.default_rng(0)
cube = rng.uniform(0.1, 1.0, size=(10, 10, 4))
labels = (cube[:, :, 0] > 0.5).astype(int)
cube[0, 0, :] = np.nan
print("colorize max:", np.nanmax(hsi.colorize(cube)))
print(
    "band_selection MI band 0:",
    hsi.band_selection(cube, 2, method="mutual_info", labels=labels)[1][0],
)
```
Actual:
```text
resample_bands 1-band linear:    [nan nan nan nan]
resample_bands 1-band gaussian:  [nan nan nan nan]
resample_bands distant gaussian: [nan nan nan nan]
colorize with 1 NaN pixel:       max = 0.0 (all zero)
band_selection MI band 0:        0.0000 (clean: 0.6881)
```
Expected: `resample_bands` handles 1-band cubes (or rejects `< 2` bands explicitly for linear / requires `fwhm` for 1-band gaussian) and avoids `0 / 0` on underflowed Gaussian weights; `colorize` ignores `NaN` pixels when computing stretch bounds; and `_mutual_information` excludes `NaN` pixels (or raises/propagates `NaN` explicitly rather than returning `0.0`).
Root cause: In `resample_bands`, `src.shape[0] - 2 == -1` makes `idx == -1` and `x1 - x0 == 0`, `np.median(np.diff(src))` on empty diff is `NaN`, and `weights /= weights.sum(...)` divides by `0.0`. In `colorize`, `np.percentile` / `.min()` / `.max()` return `NaN` when any pixel is `NaN`, failing `hi > lo`. In `_mutual_information`, `lo, hi = x.min(), x.max()` become `NaN`, making `hi > lo` False so all pixels land in bin 0 (MI = `0.0`).
Suggested fix: In `resample_bands`, handle `src.shape[0] == 1` cleanly (constant broadcast for linear, require explicit `fwhm` for gaussian) and use log-sum-exp stabilization (`w = exp(z - max(z))`) for Gaussian weights so distant wavelengths fall back to nearest band instead of `0/0`. In `colorize`, use `np.nanmin`/`np.nanmax`/`np.nanpercentile` and replace `NaN` output pixels with `0.0`. In `_mutual_information`, mask `finite = np.isfinite(x)` before computing `lo, hi` and histogram counts.

---

## a3-paper-16: `hsi.mnf` crashes on `2 x 1 x B` cubes (`NaN` covariance) and `hsi.spectral_index` skips `wavelengths` length validation
Severity: medium
Affected: `dlnet/toolbox/hsi/transform.py` (`mnf`, lines 82–99) and `dlnet/toolbox/hsi/spectral.py` (`spectral_index`, lines 124–129)
Impact:
1. `hsi.mnf` explicitly accepts `2 x 1 x B` cubes (`if h < 2 and w < 2:`), yet crashes inside `scipy.linalg.eigh` with `ValueError: array must not contain infs or NaNs`.
2. `hsi.spectral_index` does not validate `wavelengths` shape/length (unlike `colorize`, `select_bands`, `resample_bands`), crashing with raw `IndexError` when `len(wavelengths) > B` or silently selecting wrong bands when `len(wavelengths) < B`.
Reproduction:
```python
import numpy as np
from dlnet.toolbox import hsi

hsi.mnf(np.random.default_rng(0).normal(size=(2, 1, 4)))
hsi.spectral_index(np.ones((2, 2, 3)), "ndvi", wavelengths=[400, 500, 600, 700, 850])
```
Actual:
```text
mnf 2x1:                    ValueError: array must not contain infs or NaNs
spectral_index wrong wl len: IndexError: index 4 is out of bounds for axis 2 with size 3
```
Expected: `mnf` either computes zero-mean shift-difference covariance `noise_samples.T @ noise_samples / len(noise_samples)` (which is valid even for 1 shift sample since spatial differences already have theoretical zero mean) or validates that at least 2 noise samples exist (`h * w >= 3`); `spectral_index` validates `wls.ndim == 1 and wls.shape[0] == n_bands` and raises `ValueError`.
Root cause: On a `2 x 1` cube, `noise_samples` has shape `(1, B)`, so `np.cov(..., ddof=1)` divides by `1 - 1 = 0` yielding `NaN`. In `spectral_index`, lines 125–128 convert `wavelengths` without checking `wls.ndim` or `wls.shape[0] == n_bands`.
Suggested fix: In `mnf`, compute `ncov = (noise_samples.T @ noise_samples) / noise_samples.shape[0]` (or validate `noise_samples.shape[0] >= 2` and `reg >= 0`); in `spectral_index`, add the same `wls.ndim != 1 or wls.shape[0] != n_bands` check used in `colorize` and `select_bands`.

---

## a3-paper-17: `paper_import` crashes with `TypeError` on `torch.swapaxes(axis0=..., axis1=...)` and `RuntimeError` on 0-D `nn.Parameter` in `torch.stack`
Severity: medium
Affected: `dlnet/paper_import/graph.py` (`_shape_ops` line 673, `_node` line 378)
Impact:
1. Calling `torch.swapaxes(x, axis0=1, axis1=2)` with keyword arguments crashes `nodes_of` with an unhandled `TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'`.
2. Promoting 0-D `nn.Parameter(torch.tensor(0.5))` to shape `[1]` breaks operations sensitive to tensor rank such as `torch.stack([self.a, self.b])` (producing `(2, 1)` instead of `(2,)` and crashing at runtime on `(B, 2) * (2, 1)`).
Reproduction:
```python
import torch, torch.nn as nn
from dlnet.paper_import import rebuild_check


class SwapKwargs(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(6, 3)

    def forward(self, x):
        return self.head(torch.swapaxes(x, axis0=1, axis1=2).mean(dim=1))


class Stack0DParam(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(0.5))
        self.b = nn.Parameter(torch.tensor(-0.3))
        self.head = nn.Linear(2, 3)

    def forward(self, x):
        return self.head(x * torch.stack([self.a, self.b]))


rebuild_check(SwapKwargs().eval(), "seq", [6, 8], classes=3)
rebuild_check(Stack0DParam().eval(), "vec", [2], classes=3)
```
Actual:
```text
SwapKwargs:   TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType'
Stack0DParam: RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 0
```
Expected: `torch.swapaxes` reads `axis0`/`axis1` kwargs as well as `dim0`/`dim1`; 0-D parameters inside static expressions preserve their 0-D shape (e.g. reshaped/squeezed back to `()` inside `_static_program`) so `torch.stack` yields shape `(2,)`.
Root cause: Line 673 uses `_arg(n, 1, "dim0")` and `_arg(n, 2, "dim1")` for both `transpose` and `swapaxes`, ignoring PyTorch's `axis0`/`axis1` parameter names on `swapaxes`. For 0-D params, line 378 forces `shape: [1]`, so `_static_program` receives `(1,)` inputs instead of `()` scalars.
Suggested fix: In `_shape_ops`, pass `"axis0"` / `"axis1"` when `f == "swapaxes"`; in `_static_program`, insert a `reshape` to `[]` (or `squeeze(0)`) for any input `get_attr` whose original `vals[n.name].dim() == 0`.

---

## a3-paper-18: `vendor.check` fails to detect broken relative imports of function-local variables
Severity: medium
Affected: `dlnet/vendor/ops.py` (`_bound_names`), lines 217–226
Impact: `dlnet vendor check` reports no errors when a vendored file does `from .target import local_var` where `local_var` only exists as a local variable inside a function in `target.py`, letting a runtime `ImportError` pass verification undetected.
Reproduction:
```python
import tempfile
from pathlib import Path
from dlnet import vendor

with tempfile.TemporaryDirectory() as td:
    vendor.add(td, ["hsi.pca"])
    (Path(td) / "lib" / "hsi" / "broken.py").write_text(
        "from .transform import flat\n", encoding="utf-8"
    )
    print(vendor.check(td))
```
Actual:
```text
[]  # no VENDOR_BROKEN_IMPORT reported even though `flat` is only a local variable inside `pca()`
```
Expected: `vendor.check` reports `Problem(code="VENDOR_BROKEN_IMPORT", severity="error", ...)` because `flat` is not bound at module scope in `lib/hsi/transform.py`.
Root cause: `_bound_names` uses `ast.walk(tree)` across the entire AST (including inside function and method bodies) instead of scanning only module-level statements (and top-level `if`/`try` blocks).
Suggested fix: Replace `ast.walk(tree)` in `_bound_names` with a top-level statement walker (matching `_Module._scan` in `dlnet/vendor/closure.py` lines 214–229) that does not descend into `FunctionDef`, `AsyncFunctionDef`, or `ClassDef` bodies.

---

## a3-paper-19: `hsi.isodata` indexes pre-split cluster `counts` during the post-split merge step, skewing merged centroids
Severity: medium
Affected: `dlnet/toolbox/hsi/detect.py` (`isodata`), lines 129–146
Impact: When both `split_std` and `merge_dist` are set and a split occurs in the same iteration as a merge, `isodata` weights the merged centroids using `counts[ci]` and `counts[cj]` from *before* the split (shifted indices, or fallback weight `1` for indices beyond the old array), producing a skewed centroid (e.g. a perfectly symmetric cluster centered at `0.0` shifts to `-0.087`).
Reproduction:
```python
import numpy as np
from dlnet.toolbox import hsi

pts = np.zeros((100, 2))
pts[:40, 0] = np.linspace(-0.8, 0.8, 40)
pts[40:42] = [20.0, 0.0]
pts[42:] = [20.0, 5.0]
pts[0], pts[85] = pts[85].copy(), pts[0].copy()
_, cen = hsi.isodata(
    pts.reshape(10, 10, 2),
    n_clusters=3,
    max_iter=1,
    min_samples=2,
    split_std=0.3,
    merge_dist=6.0,
    seed=0,
)
print(cen)
```
Actual:
```text
[[20.          5.        ]
 [20.          0.        ]
 [-0.08698321  0.        ]]
```
Expected: The symmetric cluster centered at `0.0` (split into `-std` and `+std` and re-merged with equal weights) remains centered at `0.0` (or merge only uses up-to-date post-split cluster counts).
Root cause: Lines 114–127 rebuild `centroids` via `np.vstack(expanded)` (changing its length and shifting indices after any split), but `counts` is not recomputed or updated before lines 139–141 compute `wi = counts[ci]`, `wj = counts[cj]`.
Suggested fix: Either skip the merge step in iterations where a split occurred (standard ISODATA alternates split on odd iterations and merge on even iterations), or reassign labels and recompute `counts` after the split step before merging.

---

## Checked and fine

- **v2.19.1 patch review (`git diff v2.19.0..v2.19.1`)**:
  - `dlnet/paper_import/static.py` (`rpow`): Verified `scalar ** param` and `torch.rsub(p1, p2)` both pass `rebuild_check` at level B (`diff = 0.0`).
  - `dlnet/paper_import/card.py` (`_flow` on `name` and `meta`): Verified `_flow` properly quotes YAML 1.1 keywords and strings containing `: `; `to_yaml` round-trips cleanly. (Remaining gap in `draft()` for `method` reported in `a3-paper-09`.)
- **`dlnet/paper_import/` — 25+ PyTorch model suite**: Verified exact level-B rebuild (`max_abs_diff <= 3e-8`) on parallel Inception-style branches + concat + residual, loops over `nn.ModuleList`, functional layers (`F.conv2d`, `F.group_norm`, `F.linear`, `F.batch_norm`), 1-input/2-input/param `torch.einsum`, basic slicing (step, negative, ellipsis, `None`, single list index), window-partition `reshape` with computed sizes merging and unmerging batch, shared `nn.Linear` and shared `nn.Parameter`, `nn.LSTM(batch_first=False)` time-major handling, float/int/0-D/unused buffers with static index tables, constants on both sides of `+`, `-`, `*`, `/`, `**`, comparisons, `F.scaled_dot_product_attention` with `unbind(0)` + `torch.where` + `torch.addcmul`, and in-place `relu_()`/`add_()` with `.clone()`.
- **`dlnet/vendor/`**:
  - All 23 non-`nn` toolbox functions (`hsi.*`) vendor cleanly via `vendor.add`, pass `vendor.check`, and import in an isolated subprocess with `dlnet` blocked on `sys.meta_path`.
  - 269 of 272 zoo ops (`nn.*`) vendor individually and together into one `lib/nn`, pass `vendor.check`, and import cleanly with `dlnet` blocked. (The 3 failures are reported in `a3-paper-10`.)
  - Verified `zoo.se` + `nn.se` coexistence, `vendor.sync` on `import lib.hsi` + `from lib.nn import se`, `lib/LICENSES/README.md` third-party attribution, and multi-model `model:a/model.py` + `model:b/model.py` vendoring.
- **`dlnet/toolbox/hsi/` numeric cross-checks**:
  - `hsi.pca` matches `sklearn.decomposition.PCA` (`evr` diff `1.25e-16`, reconstruction diff `2.82e-14`) when `H * W >= n_components`.
  - `hsi.rx_detector` matches `scipy.spatial.distance.mahalanobis**2` (`5.33e-15`).
  - `hsi.sam` matches `arccos(1 - scipy.spatial.distance.cosine)` (`1.33e-15`).
  - `hsi.sid` matches `scipy.stats.entropy(p, q) + entropy(q, p)` (`1.11e-16`).
  - `hsi.matched_filter`, `hsi.cem`, `hsi.ace` match their closed-form definitions (`0.0` diff on MF; ACE stays in `[0, 1]`).
  - All 23 `hsi.*` functions handle `uint16` integer cubes with a constant band cleanly without crashing or producing `NaN`.
- **`dlnet/toolbox/plot/` numeric cross-checks and SVG XML**:
  - `confusion_matrix`, `per_class_metrics`, `oa_aa_kappa`, `roc_curve` (including ties), `pr_curve` (including ties) match `scikit-learn` to `< 1e-15`.
  - `cd_diagram` Friedman $\chi^2_F$ matches `scipy.stats.friedmanchisquare` to `7.1e-15`.
  - Special characters (`<`, `>`, `&`, `'`, `"`) in titles, labels, and metrics produce valid XML SVGs in both `diagram.py` and `toolbox/plot/`.
- **`dlnet/latex.py`**:
  - Empty board `latex.table({})` produces valid LaTeX without crashing; body cells properly escape `& % $ # _ { } ~ ^ \`; higher-is-better `max()` aligns with DLNet's unified higher-is-better `score` convention (`neg_rmse`, `-mse`, `accuracy`, `psnr`).

## Not reproduced

- `torch.gt(0.5, x)` (constant first in functional comparison): PyTorch itself raises `TypeError: gt() received an invalid combination of arguments - got (float, Tensor)` before `paper_import` is reached, so `graph.py` line 552's assumption that the constant is never first in `gt`/`lt`/`ge`/`le`/`eq`/`ne` holds in practice.
- `nn.MultiheadAttention(batch_first=False)` on a time-major tensor raises `ImportUnsupported` cleanly (not a silent wrong result or unhandled crash); noted as a limitation rather than a bug.
- `paper.build()` copying `<card>.constants.npz` next to `pkg/card.yaml`: blocked from direct end-to-end reproduction by `a3-paper-05` (`paper.build` crashes earlier inside `standalone.write_package` on every `static` node), though inspection of `dlnet/paper/package.py` line 207 shows only `card.yaml` is copied and not `.constants.npz`.

## Not covered

- `dlnet/paper/compare.py` full multi-seed training runs (`compare()` with `authors_recipe=True`), which depend on full `design` run artifacts.
- `dlnet/toolbox/crosscheck.py` against external modified `THIRD_PARTY.md` files beyond reading its parser logic.
- `dlnet/toolbox/cli.py`, `dlnet/toolbox/plot/cli.py`, and `dlnet/vendor/cli.py` interactive/CLI argument formatting beyond direct Python API calls.
- `dlnet/paper/package.py` live `git clone` path (`DLNET_ALLOW_OFFICIAL_CLONE=1`, requires network access).
