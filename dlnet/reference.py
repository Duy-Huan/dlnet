"""Reference baselines on the same split (classical ML), used for the acceptance rule."""

from __future__ import annotations

import time

import numpy as np

from . import threads
from .core import compute_metrics, samples_from


class Persistence:
    """Forecast baseline: the last observed value of each channel, repeated over the horizon.

    Reads the standardised windows `Xnp` (N, C * L) and returns raw target units, like the
    other references, so it is scored by the same `compute_metrics` call."""

    def __init__(self, mean, std, horizon: int):
        self.mean, self.std, self.horizon = np.asarray(mean), np.asarray(std), int(horizon)

    def fit(self, X, y):
        return self

    def predict(self, X):
        c = len(self.mean)
        last = np.asarray(X).reshape(len(X), c, -1)[:, :, -1] * self.std + self.mean
        return np.tile(last, (1, self.horizon))  # (H, C) row-major, like the targets


def run_models(data: dict, models: dict) -> list[dict]:
    """Fit each model on the training split, score it on validation and test, best validation first.
    `samples`: what it did on every sample, for the paired comparison with a network."""
    out = []
    for name, m in models.items():
        t0 = time.time()
        m.fit(data["Xnp"]["tr"], data["y_raw"]["tr"])
        res: dict = {"name": name, "seconds": round(time.time() - t0, 1), "samples": {}}
        for sp in ("va", "te"):
            pred = np.asarray(m.predict(data["Xnp"][sp]))
            res[sp] = compute_metrics(data["y_raw"][sp], pred, data["task"], data["primary"])
            res["samples"][sp] = samples_from(data, sp, pred)
        out.append(res)
    out.sort(key=lambda r: -r["va"]["score"])
    return out


def run_reference(data: dict) -> list[dict]:
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,
        HistGradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.multiclass import OneVsRestClassifier

    multilabel = data["task"] == "multilabel"
    clf = data["task"] == "classification" or multilabel
    models = (
        {
            "logistic_regression": OneVsRestClassifier(LogisticRegression(max_iter=3000))
            if multilabel
            else LogisticRegression(max_iter=3000),
            "random_forest": RandomForestClassifier(300, n_jobs=threads.current(), random_state=0),
            "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=0),
        }
        if clf
        else {
            "ridge": Ridge(),
            "random_forest": RandomForestRegressor(300, n_jobs=threads.current(), random_state=0),
            "hist_gradient_boosting": HistGradientBoostingRegressor(random_state=0),
        }
    )
    if multilabel or (not clf and np.ndim(data["y_raw"]["tr"]) == 2):
        models.pop("hist_gradient_boosting")  # fits one output only
    return run_models(data, models)
