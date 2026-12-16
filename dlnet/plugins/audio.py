"""Audio plugin: waveform windows, split by RECORDING (upgrade/v2.8.0.md, Tier 1).

File: `.npz` with `wave` (N, T) or (N, T, C) windows, `y` (N) labels and `recording` (N) ids of the
recording each window was cut from (optional `sr`, the sample rate). The independent unit is the
recording: windows of one recording are strongly correlated, so a split by window would let a model
recognise the recording instead of the sound. A waveform is the zoo's `ser` kind, so every
time-series family applies.
"""

from __future__ import annotations

from ..zoo import families as recipes
from .grouped import GroupedPlugin


class AudioPlugin(GroupedPlugin):
    """Audio classification or regression on waveform windows, split by recording."""

    name = kind = "audio"
    domain = "timeseries"  # the recipes of the series families
    families = recipes.TIMESERIES
    split_unit = "recording"
    x_key, group_key, unit = "wave", "recording", "recording"

    def zoo_input(self, data):
        return "ser", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            files, ndim = self._files(path)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if {"wave", "y"} <= files and ndim["wave"] in (2, 3) else 0.0

    def data_config(self, data):
        return {"kind": self.kind, "shape": data["shape"], **data["keys"]}
