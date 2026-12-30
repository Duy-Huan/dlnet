"""PSNR (mean over the bands, peak 1), SSIM, SAM (degrees) and ERGAS. The definitions are those of
DLNet (`lib/sr_metrics.py`, copied), so the numbers compare with `dlnet design --plugin hsi_sr`."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .lib.sr_metrics import sr_metrics

NAMES = ("psnr", "ssim", "sam", "ergas")


def scores(truth: np.ndarray, estimate: np.ndarray, scale: int) -> dict[str, float]:
    """The four numbers over all tiles together, (n, bands, rows, cols) each."""
    found = sr_metrics(truth, estimate, scale)
    return {k: float(found[k]) for k in NAMES}


def per_tile(
    truth: np.ndarray, estimate: np.ndarray, scale: int, units: np.ndarray, at: np.ndarray
) -> dict[str, Any]:
    """What a method did on every tile, in the layout of DLNet's `samples.npz`: `se` is the squared
    error (tiles, bands), `units` the independent unit of every tile, `truth` a digest of the targets
    (only results on the same targets are paired). `psnr`, `ssim`, `sam`, `ergas`: the scores of
    each tile alone; `at`: its cube, row and column."""
    alone = [scores(t[None], e[None], scale) for t, e in zip(truth, estimate, strict=True)]
    return {
        "kind": "psnr",
        "se": ((truth.astype("float64") - estimate) ** 2).mean(axis=(2, 3)).astype("float32"),
        "truth": hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest()[:16],
        "units": units,
        "unit": "region tile",
        "clustered": True,
        "at": at,
        **{k: np.array([s[k] for s in alone]) for k in NAMES},
    }


def save_samples(path: Any, parts: dict[str, dict[str, Any]]) -> None:
    """`{"va": per_tile(...), "te": ...}` as one .npz with arrays named `va.se`, `te.psnr`, ..."""
    arrays = {f"{part}.{k}": np.asarray(v) for part, st in parts.items() for k, v in st.items()}
    np.savez_compressed(path, **arrays)
