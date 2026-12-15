"""Volume plugin: 3D images (CT/MRI-like cubes), split by SUBJECT (upgrade/v2.8.0.md, Tier 1).

File: `.npz` with `vol` (N, D, H, W) or (N, D, H, W, C) volumes, `y` (N) labels (class or number) and
`subject` (N) ids of the person or scene each volume came from. Volumes of one subject are strongly
correlated, so the split keeps every subject whole. The zoo's `vol` kind (3D convolutions) applies.
Classification and regression; per-voxel segmentation of volumes is not part of this plugin.
"""

from __future__ import annotations

from ..zoo import families as recipes
from .grouped import GroupedPlugin


class VolumePlugin(GroupedPlugin):
    """Classification or regression of 3D volumes, split by subject."""

    name = kind = "volume"
    domain = "volume"
    families = recipes.VOLUME
    split_unit = "subject"
    x_key, group_key, unit = "vol", "subject", "subject"

    def zoo_input(self, data):
        return "vol", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            files, ndim = self._files(path)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if {"vol", "y"} <= files and ndim["vol"] in (4, 5) else 0.0

    def data_config(self, data):
        return {"kind": self.kind, "shape": data["shape"], **data["keys"]}
