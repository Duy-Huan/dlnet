"""Array plugins whose split must keep an independent unit whole (audio: recording; volume: subject).

Samples cut from one recording or one subject are strongly correlated, so a split by sample would
let a model recognise the recording or the person instead of the sound or the finding. These
plugins read an array naming the unit of each sample and split the UNITS 60/20/20
(`array_data.split_by_groups`); the exported train.py and the notebook rebuild the same split from
the file and `--group-key`.
"""

from __future__ import annotations

import argparse

import numpy as np

from .. import array_data
from . import pick_task
from .arrays import ArrayPlugin


class GroupedPlugin(ArrayPlugin):
    """Base of the plugins that split by an independent unit. Subclasses set `x_key`, `group_key`,
    `unit` (the word used in messages) and the usual array-plugin attributes."""

    x_key = "X"
    group_key = ""
    unit = ""

    def add_arguments(self, parser):
        super().add_arguments(parser)
        try:
            parser.add_argument(
                "--group-key",
                help="[arrays] array naming the group (recording, patient, ...) of each sample: the split "
                "keeps every group whole",
            )
        except argparse.ArgumentError:
            pass  # registered by the other grouped plugin: one option for both

    def _files(self, path):
        with np.load(path) as z:
            return set(z.files), {k: z[k].ndim for k in z.files}

    def prepare(self, args):
        x_key = getattr(args, "x_key", None) or self.x_key
        y_key = getattr(args, "y_key", None)
        asked_key = getattr(args, "group_key", None)  # an explicit key must exist
        g_key = asked_key or self.group_key
        X, y = array_data.load(args.data, x_key, y_key)
        has_default = g_key in self._files(args.data)[0]
        groups = array_data.load_groups(args.data, g_key) if (asked_key or has_default) else None
        warns = []
        if groups is None:
            warns.append(
                f"no `{g_key}` array in the file: every sample is treated as its own {self.unit}, "
                f"so samples of one {self.unit} may straddle train and test and the scores are "
                f"optimistic. Give the {self.unit} id of each sample."
            )
            g_key = None
        task, notes = pick_task(y, args, labels=True)
        d = array_data.build_any(X, y, self.kind, task, seed=args.seed, groups=groups)
        d["warnings"] = warns + notes
        d["keys"] = {"x_key": x_key, "y_key": y_key or "y", "group_key": g_key}
        return d

    def profile(self, data):
        p = super().profile(data)
        groups = data.get("groups")  # absent: every sample is its own unit
        p[f"n_{self.unit}s"] = (
            int(sum(len(np.unique(g)) for g in groups.values())) if groups else p["n_train"]
        )
        return p
