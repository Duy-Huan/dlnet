"""Duplicate samples across the split: the leak every plugin's `prepare` is checked for.

An exact copy of a training sample in validation or test is answered from memory, so the score
is optimistic. The fix belongs to the data (deduplicate before splitting, or split by the unit that
owns the copies), so the split only reports it: `check` adds one warning to the data dict that
`export` prints in the leaderboard.
"""

from __future__ import annotations

import math

import numpy as np

MIN_SHARE = 0.01  # natural repeats (categorical rows) below 1 % of the evaluation rows stay silent


def _rows(a) -> set[bytes]:
    a = np.ascontiguousarray(np.asarray(a))
    return {r.tobytes() for r in a.reshape(len(a), -1)} if len(a) else set()


def _split_inputs(data: dict) -> dict | None:
    if all(k in data for k in ("Xtr", "Xva", "Xte")):
        return {"tr": data["Xtr"], "va": data["Xva"], "te": data["Xte"]}
    xnp = data.get("Xnp")
    return xnp if xnp and all(k in xnp for k in ("tr", "va", "te")) else None


def duplicate_overlap(data: dict) -> tuple[int, int]:
    """(evaluation rows that are exact copies of a training row, evaluation rows)."""
    parts = _split_inputs(data)
    if parts is None:
        return 0, 0
    train = _rows(parts["tr"])
    shared = total = 0
    for k in ("va", "te"):
        ev = np.ascontiguousarray(np.asarray(parts[k]))
        total += len(ev)
        shared += sum(r.tobytes() in train for r in ev.reshape(len(ev), -1)) if len(ev) else 0
    return shared, total


def check(data: dict) -> dict:
    """Add the duplicate warning to `data["warnings"]` (once) and return `data`."""
    shared, total = duplicate_overlap(data)
    if shared and shared >= max(1, math.ceil(MIN_SHARE * total)):
        msg = (
            f"{shared} of {total} validation/test samples are exact duplicates of training "
            "samples (the same data was split into train and evaluation): scores are optimistic. "
            "Deduplicate the data, or give one row per independent unit."
        )
        warnings = data.setdefault("warnings", [])
        if msg not in warnings:
            warnings.append(msg)
    return data
