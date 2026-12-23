"""`dlnet vendor`: copy the DLNet code a project uses into the project's own `lib/`.

A clean `git clone` of such a project runs with only torch/numpy (and whatever extras the copied
functions import): nothing under `lib/` imports `dlnet`. See `closure.py` (what gets copied),
`ops.py` (add / sync / check / update), `manifest.py` (MANIFEST.json, licence note, requirements)
and `bootstrap.py` (the notebook cells). EXPERIMENTAL: DLNet is UNLICENSED.

    from dlnet import vendor
    vendor.add(project, ["hsi.pca", "se"])
    problems = vendor.check(project)        # list[Problem]; `dlnet project check` uses it
"""

from __future__ import annotations

from .bootstrap import bootstrap_cells, bootstrap_percent
from .common import Problem, VendorError
from .ops import add, check, sync, update

__all__ = [
    "Problem",
    "VendorError",
    "add",
    "bootstrap_cells",
    "bootstrap_percent",
    "check",
    "sync",
    "update",
]
