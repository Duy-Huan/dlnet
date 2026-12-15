"""Helpers shared by the scripts/verify_*.py comparisons with the authors' reference code."""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import Any

import torch


def load(path: str, name: str) -> types.ModuleType:
    """Import a reference source file under `name` without installing the reference repository."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def module(name: str, **attrs: Any) -> types.ModuleType:
    """Register a stand-in package `name` (with `attrs`) so reference files can import it."""
    m = types.ModuleType(name)
    m.__path__ = []
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


def report(name: str, ref: torch.Tensor, out: torch.Tensor, tol: float = 1e-5) -> bool:
    """Print the largest absolute difference and return whether it is within `tol` (relative)."""
    err = (ref - out).abs().max().item()
    ok = err < tol * max(1.0, ref.abs().max().item())
    print(f"{name:<52} max|diff| = {err:.2e}  {'OK' if ok else 'MISMATCH'}")
    return ok
