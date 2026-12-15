"""Audio plugin: waveform windows, split by RECORDING (upgrade/v2.8.0.md, Tier 1).

File: `.npz` with `wave` (N, T) or (N, T, C) windows, `y` (N) labels and `recording` (N) ids of the
recording each window was cut from (optional `sr`, the sample rate, is kept in the profile). The
independent unit is the recording: windows of one recording are strongly correlated, so a split by
window would let a model recognise the recording instead of the sound (the leak this plugin
exists to prevent). A waveform is the zoo's `ser` kind, so every time-series family applies.
"""

from __future__ import annotations

import argparse

import numpy as np

from .. import array_data, core
from ..zoo import families as recipes
from .arrays import ArrayPlugin


class AudioPlugin(ArrayPlugin):
    """Audio classification or regression on waveform windows, split by recording."""

    name = kind = "audio"
    domain = "timeseries"  # the recipes of the series families
    families = recipes.TIMESERIES
    split_unit = "recording"
    group_key = "recording"

    def add_arguments(self, parser):
        super().add_arguments(parser)
        try:
            parser.add_argument(
                "--group-key", help="[audio] array naming the recording of each window (recording)"
            )
        except argparse.ArgumentError:
            pass

    def zoo_input(self, data):
        return "ser", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            with np.load(path) as z:
                ok = {"wave", "y"} <= set(z.files) and z["wave"].ndim in (2, 3)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if ok else 0.0

    def prepare(self, args):
        x_key = getattr(args, "x_key", None) or "wave"
        y_key = getattr(args, "y_key", None)
        asked_key = getattr(args, "group_key", None)  # an explicit key must exist
        g_key = asked_key or self.group_key
        X, y = array_data.load(args.data, x_key, y_key)
        with np.load(args.data) as z:
            has_default = g_key in z.files
        groups = array_data.load_groups(args.data, g_key) if (asked_key or has_default) else None
        warns = []
        if groups is None:
            warns.append(
                f"no `{g_key}` array in the file: every window is treated as its own recording, "
                "so windows of one recording may straddle train and test and the scores are "
                "optimistic. Give the recording id of each window."
            )
            g_key = None
        asked = getattr(args, "task", "auto")
        task = core.detect_task(y, labels=True) if asked == "auto" else asked
        d = array_data.build(X, y, self.kind, task, seed=args.seed, groups=groups)
        d["warnings"] = warns
        d["keys"] = {"x_key": x_key, "y_key": y_key or "y", "group_key": g_key}
        return d

    def data_config(self, data):
        return {"kind": self.kind, "shape": data["shape"], **data["keys"]}

    def profile(self, data):
        p = super().profile(data)
        groups = data.get("groups")  # absent: every window is its own recording
        p["n_recordings"] = (
            int(sum(len(np.unique(g)) for g in groups.values())) if groups else p["n_train"]
        )
        return p
