"""The data facts every plugin's profile must carry for the ProblemSpec (upgrade/v2.8.0.md).

The ProblemSpec, the meta-recommender and the exploration agent decide from the profile, so each
plugin's profile holds the same four answers under `profile["problem_spec"]`:

- `independent_unit`: what one split keeps whole (the plugin's `split_unit`);
- `size`: samples in train / validation / test;
- `structure`: the modality (the plugin) and the shape of one sample;
- `noise_estimate`: the standard error of ONE validation score caused by the finite validation
  set, before any model was trained (`search.sampling_noise`, the same formula the ranking uses).

Plain numbers and strings only: a profile never holds raw data.
"""

from __future__ import annotations

ABSOLUTE = ("accuracy", "balanced_accuracy", "miou", "kappa")  # binomial: worst case at p = 0.5
RELATIVE = ("rmse", "neg_rmse", "mse", "neg_mse")  # a fraction of the score itself


def _noise(metric: str, n_val: int) -> dict:
    from .search import sampling_noise

    if metric in ABSOLUTE:
        return {
            "val_sampling_noise": round(sampling_noise(0.5, "accuracy", n_val), 5),
            "basis": "binomial standard error of one validation score, worst case p = 0.5",
        }
    if metric in RELATIVE:
        key = "neg_rmse" if "rmse" in metric else "neg_mse"
        return {
            "val_sampling_noise": round(sampling_noise(1.0, key, n_val), 5),
            "basis": "standard error as a fraction of the score (delta method)",
        }
    if metric == "psnr":
        return {
            "val_sampling_noise": round(sampling_noise(0.0, "psnr", n_val), 5),
            "basis": "standard error in dB of one validation score (delta method)",
        }
    return {"val_sampling_noise": None, "basis": f"no noise formula for the metric {metric!r}"}


def fields(plugin, data: dict, prof: dict) -> dict:
    """The `problem_spec` block of `prof` for `plugin` on the prepared `data`."""
    size = {
        f"n_{k}": len(data[f"y{s}"]) for k, s in (("train", "tr"), ("val", "va"), ("test", "te"))
    }
    shape = prof.get("shape") or [int(prof["n_features"])]
    metric = str(prof.get("primary_metric", "")).split()[0]
    return {
        "independent_unit": plugin.split_unit,
        "size": size,
        "structure": {"modality": plugin.name, "shape": [int(v) for v in shape]},
        "noise_estimate": {**_noise(metric, size["n_val"]), "n_val": size["n_val"]},
    }
