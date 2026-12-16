"""Token embedding for the text plugin (kind `ids`: one field per token position).

`embed_tokens` is the stem of every text family: ONE shared lookup table for all positions (a text
of L tokens is L integer fields of the same vocabulary V, so `dims` = (V,) * L) plus learned
position embeddings (Vaswani et al. 2017, sec. 3.5; the shared table is the standard word
embedding, torch.nn.Embedding), padding id 0 kept at zero. Paper axis: how a token sequence enters
a network (`embed_fields` would give every position its own table, L times the parameters).
"""

from __future__ import annotations

import torch
from torch import nn

from .core import op


class EmbedTokens(nn.Module):
    """(B, L) integer ids -> (B, L, dim): shared word table + learned position embedding."""

    def __init__(self, vocab, length, dim):
        super().__init__()
        self.tok = nn.Embedding(int(vocab), int(dim), padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, int(length), int(dim)))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.02)
        with torch.no_grad():
            self.tok.weight[0].zero_()

    def forward(self, ids):
        return self.tok(ids.long()) + self.pos


@op("embed_tokens", "ids", "seq", space={"dim": [16, 32, 64, 128]}, tags={"stem"},
    source="torch.nn.Embedding + learned positions (Vaswani et al., arXiv:1706.03762, sec. 3.5)")  # fmt: skip
def _embed_tokens(dims, kind, dim):
    return EmbedTokens(max(dims), len(dims), dim)  # the shared table covers every field's range
