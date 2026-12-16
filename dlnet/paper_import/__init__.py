"""Draft a paper card from the AUTHORS' code (`dlnet paper import`), so nobody copies a figure by hand.

    python -m dlnet paper import --official-root <checkout> --repo URL --commit C \\
        --entry path/file.py:Class --init-args '{"num_classes": 10}' --kind map --dims 3,32,32 \\
        --name "Some Net" --out papers/some_net.yaml

The authors' model is traced with torch.fx (the layers of torch.nn are the leaves), and every node
of the traced graph becomes a node of the card: Conv -> conv, BatchNorm -> norm, Linear -> linear,
activations -> act, x + y -> add, x * y -> mul, torch.cat -> concat, global average pooling -> gap.
A last Linear onto the classes becomes the card's head. Anything else (a custom tensor operation,
attention written with einsum, ...) stops the import with the name of the node: such a network
is either written by hand with a zoo block, or used as it is (a card without `architecture`,
fidelity level A).

The draft is a claim, not a proof: `dlnet paper verify` then compares it with the same code.
"""

from __future__ import annotations

from .card import (
    card_of,
    copy_weights,
    draft,
    example_input,
    externalize_constants,
    rebuild_check,
    to_yaml,
)
from .errors import ImportUnsupported
from .graph import nodes_of
from .tracing import is_leaf

__all__ = [
    "ImportUnsupported",
    "card_of",
    "copy_weights",
    "draft",
    "example_input",
    "externalize_constants",
    "is_leaf",
    "nodes_of",
    "rebuild_check",
    "to_yaml",
]
