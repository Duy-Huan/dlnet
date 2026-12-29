"""The authors' own model class, and `paper verify` against it."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

from ..cli_util import CliError
from .card import CardError, fidelity_path, slug, to_arch


class _Stub:
    """A name of a package that is not installed (`official.stub_modules`). While the authors' file
    is imported it can decorate a function or give a value nobody reads. Afterwards using it raises
    an error with its name: the model does need the package."""

    loading = False

    def __init__(self, path):
        self.path = path

    def __getattr__(self, attr):
        if attr.startswith("__"):  # code that walks sys.modules reads __file__ / __spec__
            raise AttributeError(attr)
        path = f"{self.path}.{attr}"
        return type(f"stub of {path}", (_Stub,), {})(path)  # a TypeError then names it as well

    def __call__(self, *args, **kwargs):
        if not _Stub.loading:
            raise RuntimeError(
                f"the model uses {self.path}, and that package is only a stub here: "
                "install it and take it out of `official.stub_modules`"
            )
        return args[0] if len(args) == 1 and not kwargs and callable(args[0]) else self

    def __instancecheck__(self, _obj):
        return bool(self())


def _stub_module(name):
    module = types.ModuleType(name)
    module.__getattr__ = _Stub(name).__getattr__
    return module


def _official_class(card, root):
    """The authors' model class, imported from a checkout of their repository at `root`."""
    off = card["official"]
    file, cls = off["entry"].split(":")
    root = Path(root)
    path = root / file
    if not path.exists():
        raise CliError(
            f"{path} not found: --official-root must be a checkout of {off['repo']} at {off['commit']}",
            error_id="E-PAPER-OFFICIAL-ROOT",
        )
    for name in off.get("stub_modules") or []:  # imports the model file does not need to run
        if name not in sys.modules:
            sys.modules[name] = _stub_module(name)
    for p in [path.parent, *(root / x for x in off.get("sys_path") or [])]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(f"official_{slug(card)}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    _Stub.loading = True
    try:
        spec.loader.exec_module(mod)
    finally:
        _Stub.loading = False
    return getattr(mod, cls)


def official_model(card, root):
    """(model, adapt): the authors' network and the function mapping DLNet's input to theirs."""
    off = card["official"]
    model = _official_class(card, root)(**(off.get("init_args") or {}))
    call = getattr(model, off["method"]) if off.get("method") else model

    def run(x):
        return _apply(call(_apply(x, off.get("input_ops"))), off.get("output_ops"))

    return model, run


TENSOR_OPS = ("unsqueeze", "squeeze", "flatten", "mean", "transpose", "permute", "reshape", "index")


def _apply(x, ops):
    """`[[name, arg, ...], ...]` applied in order: the few tensor methods that adapt DLNet's
    input / output convention to the authors' (e.g. [[unsqueeze, 1]]; index picks y[i])."""
    for name, *args in ops or []:
        if name not in TENSOR_OPS:
            raise CardError(f"official.input_ops / output_ops: {name!r} is not one of {TENSOR_OPS}")
        x = x[args[0]] if name == "index" else getattr(x, name)(*args)
    return x


def verify(card: dict, official_root, tol: float = 1e-5, seed: int = 0) -> dict:
    """Compare the card's network with the authors' model: the same number of parameters, and,
    with the authors' (randomly perturbed) weights copied in, the same outputs. Writes
    <card>.fidelity.json and returns it."""
    import torch

    from .. import zoo

    torch.manual_seed(seed)
    ref, run = official_model(card, official_root)
    ref.eval()
    with torch.no_grad():
        for p in ref.parameters():  # perturb: zero-initialised layers must not hide a difference
            p.add_(torch.randn_like(p) * 0.05)
    off = card["official"]
    features = off.get("compare", "output") == "features"  # the network without its classifier
    arch = to_arch(card)
    mine = zoo.build_model({**arch, "head": "none"} if features else arch).eval()
    ignore = tuple(off.get("ignore_params") or ())  # tensors the authors' forward pass never uses
    a = {k: v for k, v in ref.state_dict().items()
         if not k.endswith("num_batches_tracked") and not k.startswith(ignore)}  # fmt: skip
    b = {k: v for k, v in mine.state_dict().items() if not k.endswith("num_batches_tracked")}
    n_ref = sum(p.numel() for k, p in ref.named_parameters() if not k.startswith(ignore))
    n_mine = sum(p.numel() for p in mine.parameters())
    res = {"paper": card["paper"]["name"], "official": {k: card["official"][k] for k in ("repo", "commit", "entry")},
           "compared": "features (without the classifier)" if features else "the whole network",
        "ignored_official_params": list(ignore),
        "params_official": n_ref, "params_card": n_mine, "params_match": n_ref == n_mine}  # fmt: skip
    from ..paper_import import copy_weights

    if any("ref" in n for n in card.get("architecture") or []):
        # imported card: every node names the authors' layer it was written from -> copied by name
        got = copy_weights(ref, mine, card, ignore)
        unmatched = got["unmatched_official"]
        free = got["unmatched_card"]
    else:  # hand-written card: the first unused tensor of the same shape, in order
        free, mapping, unmatched = list(b), {}, []
        for k, v in a.items():
            hit = next((m for m in free if b[m].shape == v.shape), None)
            if hit is None:
                unmatched.append(k)
            else:
                mapping[hit] = v
                free.remove(hit)
        if not unmatched and not free:
            mine.load_state_dict({**mine.state_dict(), **mapping})
    res["unmatched_official"], res["unmatched_card"] = unmatched[:10], free[:10]
    if unmatched or free:
        res.update(level="C", max_abs_diff=None,
                   note="the two networks do not hold the same tensors; see unmatched_*")  # fmt: skip
    else:
        kind, dims = card["input"]["kind"], tuple(card["input"]["dims"])
        x = (
            torch.stack([torch.randint(0, c, (4,)) for c in dims], 1)
            if kind == "ids"
            else torch.randn(4, *dims)
        )
        with torch.no_grad():
            ya, yb = run(x), mine(x)
        if ya.shape != yb.shape:
            res.update(
                level="C",
                max_abs_diff=None,
                note=f"output shapes differ: {tuple(ya.shape)} vs {tuple(yb.shape)}",
            )
        else:
            diff = float((ya - yb).abs().max())
            scale = max(1.0, float(ya.abs().max()))
            res.update(
                max_abs_diff=diff, level="B" if diff <= tol * scale and n_ref == n_mine else "C"
            )
    res["torch"] = torch.__version__
    fidelity_path(card).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res
