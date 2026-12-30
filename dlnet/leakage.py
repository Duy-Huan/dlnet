"""Samples shared across the split: the leaks every plugin's `prepare` is checked for.

A copy of a training sample in validation or test is answered from memory, and so is a window that
overlaps a training window of the same recording, so the score is optimistic. The fix belongs to
the data (deduplicate before splitting, or split by the unit that owns the copies), so the split
only reports it: `check` adds warnings to the data dict that `export` prints in the leaderboard.

Three detectors, all cheap and none of them a proof of absence:
- exact duplicates (same bytes);
- near-duplicates (equal after rounding to `NEAR_DECIMALS` decimals: float noise, re-encoding);
- overlapping windows (an evaluation window starts with samples found inside a training window,
  i.e. sliding windows of one recording split at random). Only for (N, C, T) inputs and training
  sets up to `MAX_WINDOW_SAMPLES` values, so a huge set is not scanned.
"""

from __future__ import annotations

import math

import numpy as np

MIN_SHARE = 0.01  # natural repeats (categorical rows) below 1 % of the evaluation rows stay silent
NEAR_DECIMALS = 3  # on standardised inputs
WINDOW_K = 8  # samples that must match in a row
WINDOW_DECIMALS = 4
MAX_WINDOW_SAMPLES = 4_000_000


def _rows(a, decimals: int | None = None) -> set[bytes]:
    a = np.ascontiguousarray(np.asarray(a))
    if not len(a):
        return set()
    flat = a.reshape(len(a), -1)
    if decimals is not None:
        flat = np.ascontiguousarray(np.round(flat, decimals) + 0.0)  # + 0.0: -0.0 equals 0.0
    return {r.tobytes() for r in flat}


def _split_inputs(data: dict) -> dict | None:
    if all(k in data for k in ("Xtr", "Xva", "Xte")):
        return {"tr": data["Xtr"], "va": data["Xva"], "te": data["Xte"]}
    xnp = data.get("Xnp")
    return xnp if xnp and all(k in xnp for k in ("tr", "va", "te")) else None


def _overlap(data: dict, decimals: int | None) -> tuple[int, int]:
    parts = _split_inputs(data)
    if parts is None:
        return 0, 0
    train = _rows(parts["tr"], decimals)
    shared = total = 0
    for k in ("va", "te"):
        ev = np.ascontiguousarray(np.asarray(parts[k]))
        total += len(ev)
        if len(ev):
            flat = ev.reshape(len(ev), -1)
            if decimals is not None:
                flat = np.ascontiguousarray(np.round(flat, decimals) + 0.0)
            shared += sum(r.tobytes() in train for r in flat)
    return shared, total


def duplicate_overlap(data: dict) -> tuple[int, int]:
    """(evaluation rows that are exact copies of a training row, evaluation rows)."""
    return _overlap(data, None)


def near_duplicate_overlap(data: dict) -> tuple[int, int]:
    """(evaluation rows equal to a training row after rounding, evaluation rows)."""
    return _overlap(data, NEAR_DECIMALS)


def _grams(row: np.ndarray, k: int) -> set[bytes]:
    wins = np.lib.stride_tricks.sliding_window_view(row, k)
    return {w.tobytes() for w in np.ascontiguousarray(np.round(wins, WINDOW_DECIMALS) + 0.0)}


def window_overlap(data: dict) -> tuple[int, int]:
    """(evaluation windows whose first samples sit inside a training window, evaluation windows).

    Windows that start with (almost) constant samples (silence, padding, a signal of a few levels)
    never count: they match everywhere."""
    parts = _split_inputs(data)
    if parts is None:
        return 0, 0
    tr = np.asarray(parts["tr"])
    if tr.ndim != 3 or tr.shape[-1] < 2 * WINDOW_K or tr.size > MAX_WINDOW_SAMPLES:
        return 0, 0
    seen: set[bytes] = set()
    for row in tr[:, 0, :].astype(np.float64):
        seen |= _grams(row, WINDOW_K)
    shared = total = 0
    for k in ("va", "te"):
        ev = np.asarray(parts[k])
        total += len(ev)
        for row in ev[:, 0, :].astype(np.float64) if len(ev) else []:
            head = np.round(row[:WINDOW_K], WINDOW_DECIMALS) + 0.0
            # few levels (a binary signal) repeat by chance: as many differing samples as not
            shared += bool(len(np.unique(head)) > WINDOW_K // 2 and head.tobytes() in seen)
    return shared, total


def classes_outside(data: dict) -> dict[str, tuple[int, ...]]:
    """`{class: samples in (train, validation, test)}` of the classes that a part of the split lacks."""
    parts = [np.asarray(data[k]) for k in ("ytr", "yva", "yte") if k in data]
    if data.get("task") != "classification" or len(parts) != 3 or any(p.ndim != 1 for p in parts):
        return {}
    names = data.get("classes")
    names = range(max(int(p.max(initial=0)) for p in parts) + 1) if names is None else names
    counts = np.array([np.bincount(p, minlength=len(names)) for p in parts]).T
    return {str(names[i]): tuple(int(n) for n in c) for i, c in enumerate(counts) if not c.all()}


def _warn(data: dict, shared: int, total: int, msg: str) -> None:
    if shared and shared >= max(1, math.ceil(MIN_SHARE * total)):
        warnings = data.setdefault("warnings", [])
        if msg not in warnings:
            warnings.append(msg)


def check(data: dict) -> dict:
    """Add the leak warnings to `data["warnings"]` (each once) and return `data`."""
    shared, total = duplicate_overlap(data)
    _warn(
        data, shared, total,
        f"{shared} of {total} validation/test samples are exact duplicates of training "
        "samples (the same data was split into train and evaluation): scores are optimistic. "
        "Deduplicate the data, or give one row per independent unit.",
    )  # fmt: skip
    near, total = near_duplicate_overlap(data)
    if near > shared:  # the exact ones are already reported above
        _warn(
            data, near, total,
            f"{near} of {total} validation/test samples are near-duplicates of training samples "
            f"(equal to {NEAR_DECIMALS} decimals after standardising): scores are optimistic. "
            "Deduplicate the data, or split by the unit that owns the copies.",
        )  # fmt: skip
    lapped, total = window_overlap(data)
    _warn(
        data, lapped, total,
        f"{lapped} of {total} validation/test windows start inside a training window "
        "(overlapping windows of one recording?): scores are optimistic. Split by recording, "
        "not by window.",
    )  # fmt: skip
    if out := classes_outside(data):
        hint = {  # hyperspectral: whole blocks / groups of pixels go to one part
            "block": "Try --split disjoint, a smaller --block-size or another --seed",
            "disjoint": "Try a smaller --patch",
        }.get(data.get("split_mode", ""), "Collect more of them")
        some = ", ".join(f"{name} {'/'.join(map(str, n))}" for name, n in list(out.items())[:8])
        _warn(
            data, 1, 1,
            f"{len(out)} class(es) are not in every part of the split (samples in train/validation/test: "
            f"{some}): a class without training samples is never predicted, and the scores say nothing "
            f"about one without evaluation samples. {hint}, or merge or leave out the class.",
        )  # fmt: skip
    return data
