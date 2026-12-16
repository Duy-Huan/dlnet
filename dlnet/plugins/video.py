"""Video plugin: clips of T frames, split by VIDEO (upgrade/v2.8.0.md, Tier 2).

File: `.npz` with `clip` (N, T, H, W) or (N, T, H, W, C) clips, `y` (N) labels and `video` (N): the
video each clip was cut from. Clips of one video share scene, camera and people, so a split by
clip would let a model recognise the video instead of the action; the split keeps every video
whole. A clip is the zoo's `vol` kind with time as the depth axis (same layout and families as
`volume`: 3D convolutions), and the training recipe applies no flip or shift to it.
"""

from __future__ import annotations

from .volume import VolumePlugin


class VideoPlugin(VolumePlugin):
    """Classification or regression of video clips, split by video."""

    name = kind = "video"
    split_unit = "video"
    x_key, group_key, unit = "clip", "video", "video"

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            files, ndim = self._files(path)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if {"clip", "y"} <= files and ndim["clip"] in (4, 5) else 0.0
