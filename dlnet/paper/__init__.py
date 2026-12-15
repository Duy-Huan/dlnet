"""Paper cards: a published network written down once (YAML), rebuilt as a DLNet baseline.

    python -m dlnet paper check  papers/resnet20.yaml
    python -m dlnet paper build  papers/resnet20.yaml --out pkgs            # or --into dlnet_out
    python -m dlnet paper verify papers/ssftt.yaml --official-root /path/to/the/authors/repo

A card has four parts (doc/user-guide.md, "Networks from papers"):

    paper:        name, title, venue, url, code, reported: [{dataset, metric, value, protocol}, {params: N}]
    official:     repo, commit, entry "file.py:Class", init_args  (the authors' code: the reference)
    input / head / classes
    architecture: [{id, from, module, repeats, args}, ...]   one entry per box of the paper's figure
    blocks:       {name: [nodes]}                            blocks the paper defines, reused by name
    training:     optimizer, lr, weight_decay, epochs, batch (the authors' recipe)

`from` names the node(s) whose output a node reads (default: the node above; "input" = the input
of the network or of the block); `module` is a zoo op, a block of `blocks`, or `concat` / `add`.

How faithful the rebuilt network is, is MEASURED, never assumed (fidelity level):

    A  the authors' own class is used (no architecture in the card): identical by construction
    B  the card's network, with the weights of the authors' model copied in, gives the same
       outputs (`paper verify`, run where the authors' code can run: GitHub Actions)
    C  written from the paper only: checked for shapes and the reported number of parameters

Modules: `card` (load, validate, to_arch, check), `official` (the authors' class, verify),
`package` (build), `compare` (train cards inside a design run, table).
"""

from __future__ import annotations

from .card import (
    CardError,
    check,
    fidelity,
    fidelity_path,
    level,
    load,
    reported,
    slug,
    to_arch,
    validate,
)
from .compare import compare, table
from .official import _official_class, official_model, verify
from .package import build

__all__ = [
    "CardError",
    "_official_class",
    "build",
    "check",
    "compare",
    "fidelity",
    "fidelity_path",
    "level",
    "load",
    "official_model",
    "reported",
    "slug",
    "table",
    "to_arch",
    "validate",
    "verify",
]
