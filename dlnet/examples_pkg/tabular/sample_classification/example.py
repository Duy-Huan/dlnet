# %%
# dlnet:bootstrap
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

EXAMPLE_ID = "tabular/sample_classification"
SEED = 0
OUT_DIR = Path.cwd()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
np.random.seed(SEED)
torch.manual_seed(SEED)

# %% [markdown]
# # Tabular Sample Classification
#
# This tiny runnable example demonstrates the full DLNet notebook workflow on the built-in
# synthetic tabular dataset: loading data, profiling with an honest split, evaluating a
# standard baseline, designing a new network with DLNet, loading the designed model as a
# benchmark row, and reporting a multi-seed statistical verdict.

# %% [markdown]
# ## 1. Load and visualize
#
# Generate the deterministic built-in tabular sample locally (no network download) and inspect
# its shape and class counts.

# %%
import pandas as pd

from dlnet import samples

data_dir = OUT_DIR / "data"
data_dir.mkdir(parents=True, exist_ok=True)
sample = samples.make("tabular", data_dir)
df = pd.read_csv(sample.path)
print(f"Loaded {sample.path.name}: {df.shape[0]} rows, {df.shape[1] - 1} features")
print("Class counts:", df[sample.target].value_counts().to_dict())

# %% [markdown]
# ## 2. Profile and honest split
#
# Use the DLNet `tabular` plugin to build a stratified 60/20/20 train/validation/test split
# standardized with training statistics only, and verify zero split leakage with `dlnet.leakage`.

# %%
from dlnet import leakage, plugins

plugin = plugins.get_plugin("tabular")
ns = types.SimpleNamespace(
    data=str(sample.path),
    target=sample.target,
    task="classification",
    seed=SEED,
)
prepared = plugin.prepare(ns)
profile = plugin.profile(prepared)
leakage_report = leakage.check(prepared)
assert not leakage_report.get("warnings"), f"Leakage detected: {leakage_report['warnings']}"
np.savez(
    OUT_DIR / "split.npz",
    Xtr=prepared["Xtr"].numpy(),
    Xva=prepared["Xva"].numpy(),
    Xte=prepared["Xte"].numpy(),
)
print(
    "Profile:", {k: profile[k] for k in ("n_train", "n_val", "n_test", "classes") if k in profile}
)

# %% [markdown]
# ## 3. Standard baselines
#
# Evaluate standard classical baselines (Logistic Regression and Random Forest) across three
# random seeds on the exact same train/test split.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

SEEDS = [0, 1, 2]
Xtr_np, ytr_np = prepared["Xtr"].numpy(), prepared["ytr"].numpy()
Xte_np, yte_np = prepared["Xte"].numpy(), prepared["yte"].numpy()

baseline_scores: dict[str, list[float]] = {"logistic_regression": [], "random_forest": []}
for s in SEEDS:
    lr = LogisticRegression(max_iter=200, random_state=s).fit(Xtr_np, ytr_np)
    baseline_scores["logistic_regression"].append(float(accuracy_score(yte_np, lr.predict(Xte_np))))
    rf = RandomForestClassifier(n_estimators=25, random_state=s).fit(Xtr_np, ytr_np)
    baseline_scores["random_forest"].append(float(accuracy_score(yte_np, rf.predict(Xte_np))))
print("Standard baselines (test accuracy):", baseline_scores)

# %% [markdown]
# ## 4. Design a new network with DLNet
#
# Run `dlnet design` with a small CPU budget to search and export a standalone PyTorch baseline.

# %%
from dlnet import cli

design_out = OUT_DIR / "design_run"
rc = cli.main(
    [
        "design",
        "--data",
        str(sample.path),
        "--target",
        str(sample.target),
        "--budget",
        "15s",
        "--topk",
        "1",
        "--per-family",
        "1",
        "--zoo",
        "2",
        "--evolve",
        "0",
        "--seeds",
        "1",
        "--threads",
        "1",
        "--out",
        str(design_out),
    ]
)
assert rc == 0, f"dlnet design exited with code {rc}"
top1_pkg = next(design_out.glob("top1_*"))
print("Designed package:", top1_pkg.name)

# %% [markdown]
# ## 5. Load the designed model as a baseline row
#
# Load the exported `model.py` from the designed package and evaluate it across the same three
# seeds so it sits in the same benchmark table as the standard baselines.


# %%
def _load_package_model(pkg_dir: Path, in_dim: int, out_dim: int):
    cfg = json.loads((pkg_dir / "config.yaml").read_text(encoding="utf-8"))
    sys.path.insert(0, str(pkg_dir))
    try:
        spec = importlib.util.spec_from_file_location("designed_model", pkg_dir / "model.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.build_model(cfg["arch"], in_dim, out_dim)
    finally:
        if str(pkg_dir) in sys.path:
            sys.path.remove(str(pkg_dir))


designed_scores: list[float] = []
Xtr_t, ytr_t = prepared["Xtr"], prepared["ytr"]
Xte_t, yte_t = prepared["Xte"], prepared["yte"]
for s in SEEDS:
    torch.manual_seed(s)
    model = _load_package_model(top1_pkg, prepared["in_dim"], prepared["out_dim"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(30):
        opt.zero_grad()
        loss_fn(model(Xtr_t), ytr_t).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(Xte_t).argmax(dim=1).numpy()
    designed_scores.append(float(accuracy_score(yte_np, preds)))
print("Designed model (test accuracy):", designed_scores)

# %% [markdown]
# ## 6. Benchmark
#
# Compare the designed network against the standard baselines using `dlnet.stats`
# (paired t-test with Holm step-down correction).

# %%
from dlnet.notebook.template import benchmark_verdict, format_results_sentence

benchmark = benchmark_verdict(designed_scores, baseline_scores, metric="accuracy")
print(json.dumps(benchmark, indent=2))

# %% [markdown]
# ## 7. Results
#
# Generate the results sentence directly from the computed benchmark numbers and save `results.json`.

# %%
sentence = format_results_sentence(benchmark)
print(sentence)
results_payload = {
    "example_id": EXAMPLE_ID,
    "metrics": {"accuracy": benchmark["designed_mean"]},
    "benchmark": benchmark,
    "sentence": sentence,
}
(OUT_DIR / "results.json").write_text(
    json.dumps(results_payload, indent=2) + "\n", encoding="utf-8"
)

# %% [markdown]
# ## 8. References
#
# - Student (1908). *The Probable Error of a Mean*. Biometrika, 6(1), 1-25.
# - Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics, 6(2), 65-70.
