"""Pointset plugin: point clouds and unordered sets, split by OBJECT (upgrade/v2.8.0.md, Tier 2).

File: `.npz` with `points` (N, P, D) (N sets of P points with D coordinates or features), `y` (N)
and optionally `object` (N): the object each set was sampled from (several scans of one object are
strongly correlated, so the split keeps every object whole). The zoo reads a set as a `seq` of P
tokens and every family aggregates them symmetrically (Deep Sets, PointNet pooling, Set
Transformer), so the output does not depend on the order of the points.
"""

from __future__ import annotations

from ..zoo import families as recipes
from .grouped import GroupedPlugin


class PointsetPlugin(GroupedPlugin):
    """Classification or regression of sets of points, split by object."""

    name = kind = "pointset"
    domain = "pointset"
    families = recipes.POINTSET
    split_unit = "object"
    x_key, group_key, unit = "points", "object", "object"

    def zoo_input(self, data):
        return "seq", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            files, ndim = self._files(path)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if {"points", "y"} <= files and ndim["points"] == 3 else 0.0

    def data_config(self, data):
        return {"kind": self.kind, "shape": data["shape"], **data["keys"]}
