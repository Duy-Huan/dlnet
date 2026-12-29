"""Small numeric helpers shared by the zoo ops, for networks that run in float16.

A constant that is safe in float32 is not always safe under autocast: 1e-12 and 1e-8 are 0 in
float16 (0 / (0 + eps) is NaN) and -1e9 does not exist there. These helpers follow the dtype of
their input; for float32 and float64 they compute what the plain constant did.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def safe_eps(x: torch.Tensor, eps: float = 1e-12) -> float:
    """`eps`, or the smallest normal number of the dtype of `x` when `eps` is below it."""
    return max(eps, torch.finfo(x.dtype).tiny)


def normalize(x: torch.Tensor, p: float = 2.0, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """`torch.nn.functional.normalize` with an epsilon that is not 0 in the dtype of `x`."""
    return F.normalize(x, p=p, dim=dim, eps=safe_eps(x, eps))


def at_least_float32(x: torch.Tensor) -> torch.Tensor:
    """float16 and bfloat16 as float32; float32 and float64 as they are."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def masked_softmax(e: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    """Softmax over the entries where `mask` is True; a row without any entry gives zeros."""
    some = mask.any(dim=dim, keepdim=True)
    e = torch.where(some, e.masked_fill(~mask, float("-inf")), torch.zeros_like(e))
    return torch.softmax(e, dim=dim) * mask
