"""model.py of a benchmark package: the user's own network, built from `user_model.py`.

`dlnet benchmark` copies THIS file into the package of every network of yours as `model.py`, and
your file next to it as `user_model.py` (its sha256 is in config.yaml, arch.user). The package is
then like any other: `train.py` calls `build_model(arch, in_dim, out_dim)` and trains the result
with the one Trainer of DLNet. Self-contained on purpose (PyTorch only, no `dlnet` import): it runs
inside the trial process, with the rights of the user.

The network is called `Net(in_dim, out_dim)` (two positional arguments), or with the keyword
arguments it declares: `in_dim`, `out_dim`, `input_shape` (the shape of ONE sample, a tuple),
`scale` (super-resolution: the factor of the data), `base` (super-resolution: the module that makes the
image to start from) and whatever `--model-arg key=value` gave. `dlnet_preflight` checks one forward and one backward pass on a
real batch and says, for everything that can go wrong, what the file must change.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import traceback
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
SHAPE_HINT = (
    "forward() gets a batch of the shape in the first line, the same for every network; change the layers (or the reshape at the "
    "start of forward) to take it"
)


def _user() -> dict:
    """What the benchmark recorded about your file: file (its name as you wrote it), callable, args, sha256."""
    return json.loads((HERE / "config.yaml").read_text(encoding="utf-8"))["arch"]["user"]


def _scale() -> dict:
    """`{"scale": factor}` for super-resolution data, else {}."""
    data = json.loads((HERE / "config.yaml").read_text(encoding="utf-8")).get("data") or {}
    return {"scale": data["scale"]} if "scale" in data else {}


def _base():
    """The module whose output a super-resolution network starts from, or None (other data)."""
    if not (HERE / "sr_base.py").exists():
        return None
    from sr_base import BackProjection  # type: ignore[import-not-found]

    b = json.loads((HERE / "config.yaml").read_text(encoding="utf-8"))["arch"].get("base")
    how = (b["steps"], b["degradation"], b["blur"] or None) if b else ()
    return BackProjection(_scale()["scale"], *how)


def _callable() -> str:
    return _user()["callable"]


def _name() -> str:
    return _user()["file"]


class UserError(Exception):
    """A problem of the user's file; the text says what to change."""


def _where(exc: BaseException) -> str:
    """The innermost line of the user's own file in the traceback of `exc`, or ''."""
    hit = [
        f for f in traceback.extract_tb(exc.__traceback__) if f.filename.endswith("user_model.py")
    ]
    if not hit:
        return ""
    f = hit[-1]
    return f"\n  your file, line {f.lineno}: {(f.line or '').strip()}"


def _load():
    spec = importlib.util.spec_from_file_location("user_model", HERE / "user_model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["user_model"] = mod
    # a helper file may import your file by its own name (it is copied as user_model.py): the same
    # module, unless that name is another module already (a file called model.py)
    own = Path(_name()).stem
    if getattr(sys.modules.get(own, mod), "__file__", None) == mod.__file__:
        sys.modules[own] = mod
    if str(HERE) not in sys.path:  # the files next to your network are copied beside it
        sys.path.insert(0, str(HERE))
    try:
        spec.loader.exec_module(mod)
    except SyntaxError as e:
        raise UserError(f"{_name()} has a syntax error at line {e.lineno}: {e.msg}") from e
    except ModuleNotFoundError as e:
        raise UserError(
            f"importing {_name()} needs the module {e.name!r}, which is not a file next to your "
            f"network and is not installed in the training environment{_where(e)}\n  put its file "
            "in the folder of your network, or install the package"
        ) from e
    except Exception as e:
        raise UserError(
            f"importing {_name()} raised {type(e).__name__}: {e}{_where(e)}\n  fix it, or move the "
            "code that fails into the network's __init__"
        ) from e
    return mod


def _arguments(obj, in_dim: int, out_dim: int, shape) -> tuple[list, dict]:
    """The arguments `obj` is called with, from what it declares."""
    params = inspect.signature(obj).parameters
    given = dict(_user().get("args") or {})
    known = {"in_dim": in_dim, "out_dim": out_dim, "input_shape": tuple(shape)}
    if "scale" in params:
        known.update(_scale())
    # another default than None is an argument of your own that has this name
    if "base" in params and params["base"].default in (None, inspect.Parameter.empty):
        known.update({"base": b} if (b := _base()) is not None else {})
    has_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
    unknown = [k for k in given if k not in params and not has_kw]
    if unknown:
        raise UserError(
            f"{_callable()} declares no parameter {unknown[0]!r} (--model-arg): it declares "
            f"{[p for p in params if p not in ('self',)]}"
        )
    kwargs = {k: v for k, v in known.items() if k in params}
    kwargs.update(given)
    positional = []
    if "in_dim" not in params and "out_dim" not in params:
        free = [
            p
            for p in params.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name not in kwargs
        ]
        if len(free) >= 2:
            if all(p.kind is p.POSITIONAL_OR_KEYWORD for p in free[:2]):
                kwargs[free[0].name] = in_dim
                kwargs[free[1].name] = out_dim
            else:
                positional = [in_dim, out_dim]
    missing = [
        p.name for p in params.values()
        if p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name not in kwargs and p.name not in [q.name for q in list(params.values())[: len(positional)]]
    ]  # fmt: skip
    if missing:
        raise UserError(
            f"{_callable()} needs an argument `{missing[0]}` that DLNet cannot know: give it a "
            f"default value, or pass it with --model-arg {missing[0]}=VALUE. DLNet passes in_dim, "
            "out_dim and input_shape when the signature names them, else the first two positional "
            "arguments are in_dim and out_dim"
        )
    return positional, kwargs


def build_model(arch=None, in_dim=None, out_dim=None, input_shape=None) -> nn.Module:
    """Your network, built; raises UserError (with what to change) when it cannot be."""
    mod = _load()
    obj = getattr(mod, _user()["callable"], None)
    if obj is None:
        defined = [n for n, v in vars(mod).items() if not n.startswith("_") and callable(v)]
        raise UserError(f"{_name()} has no `{_callable()}`; it defines {defined}")
    if input_shape is None:
        input_shape = ((arch or {}).get("input") or {}).get("dims") or ()
    positional, kwargs = _arguments(obj, in_dim, out_dim, input_shape)
    try:
        net = obj(*positional, **kwargs)
    except Exception as e:
        raise UserError(
            f"building {_callable()}(*{positional}, **{kwargs}) raised {type(e).__name__}: {e}{_where(e)}"
        ) from e
    if not isinstance(net, nn.Module):
        raise UserError(
            f"{_callable()} returned {type(net).__name__}, not a torch.nn.Module: it must be a "
            "class that derives from nn.Module, or a function that returns an instance of one"
        )
    if any(isinstance(p, nn.parameter.UninitializedParameter) for p in net.parameters()):
        shape = [2, *(tuple(input_shape) or (in_dim,))]
        try:  # nn.LazyLinear and the like take their size from the first batch
            with torch.no_grad():
                net.eval()(torch.zeros(shape))
        except Exception as e:
            raise UserError(
                f"{_callable()} has lazy layers (nn.Lazy...), which get their size from a first batch, "
                f"and failed on one of shape {shape}: {type(e).__name__}: {e}{_where(e)}\n  give "
                "these layers their size"
            ) from e
        net.train()
    if not any(True for _ in net.parameters()):
        raise UserError(
            f"{_callable()} has no parameters to train: build layers (nn.Linear, nn.Conv2d, ...) or "
            "nn.Parameter tensors in __init__; layers kept in a plain Python list are not seen (use nn.ModuleList)"
        )
    net.dlnet_preflight = lambda tr: preflight(net, tr)  # type: ignore[assignment]
    return net


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _fail(message: str, **extra) -> dict:
    return {"ok": False, "message": message, **extra}


def preflight(net: nn.Module, tr) -> dict:
    """One forward and backward pass on a real batch; `{ok, ...}` with `message` when not ok."""
    n = min(tr.batch, len(tr.data["Xtr"]))
    if n < 2:
        return _fail(f"the training split has {n} sample(s): a network cannot be trained on that")
    xb = tr.batch_of(tr.split("Xtr"), torch.arange(n))
    yb = tr.batch_of(tr.split("ytr"), torch.arange(n))
    shape = list(xb.shape)
    task, out_dim = tr.data["task"], tr.data.get("out_dim")
    net.train()
    try:
        with torch.no_grad():
            out = net(xb)
    except Exception as e:  # noqa: BLE001 - your code may raise anything; the message says what
        return _fail(
            f"your network failed on a batch of shape {shape} ({xb.dtype}): {type(e).__name__}: "
            f"{e}{_where(e)}\n  {SHAPE_HINT}", batch_shape=shape)  # fmt: skip
    if not isinstance(out, torch.Tensor):
        return _fail(
            f"forward() returned {type(out).__name__}, not one tensor: return only the logits "
            "(e.g. `return logits` instead of `return logits, features`)", batch_shape=shape)  # fmt: skip
    if task == "classification" and out.dim() == 2:
        if out.shape[1] != out_dim:
            return _fail(
                f"forward() returned shape {list(out.shape)} for a batch of {n}: the data has "
                f"{out_dim} classes, so the last layer must have {out_dim} outputs", batch_shape=shape)  # fmt: skip
        if bool((out >= 0).all()) and float((out.sum(1) - 1).abs().max()) < 1e-3:
            return _fail(
                "forward() ends in softmax (every row is positive and sums to 1): training applies "
                "cross-entropy to the raw scores itself, so a softmax there is applied twice. Return "
                "the logits and delete the last softmax", batch_shape=shape)  # fmt: skip
    if task == "super_resolution" and out.shape != yb.shape:
        return _fail(
            f"forward() returned shape {list(out.shape)} for a batch of shape {shape}: the high-resolution "
            f"tiles are {list(yb.shape)} (batch, bands, height, width). Upsample by the factor `scale`, which "
            "DLNet passes to a network that declares it", batch_shape=shape)  # fmt: skip
    try:
        loss = tr._batch_loss(xb, yb)
    except Exception as e:  # noqa: BLE001 - your code may raise anything; the message says what
        return _fail(
            f"the loss could not be computed from the output {list(out.shape)} and the target "
            f"{list(yb.shape)} ({task}): {type(e).__name__}: {e}{_where(e)}\n  forward() must return "
            "one row of scores per sample", batch_shape=shape)  # fmt: skip
    if not bool(torch.isfinite(loss)):
        return _fail(f"the loss of the first batch is {float(loss.detach())}: check the initialisation and the input scale", batch_shape=shape)  # fmt: skip
    params = [p for p in net.parameters() if p.requires_grad]
    if not params:
        return _fail("every parameter is frozen (requires_grad=False): nothing can be trained", batch_shape=shape)  # fmt: skip
    try:
        loss.backward()
    except RuntimeError as e:
        return _fail(
            f"no gradient could be computed: {e}. The output must be made of differentiable torch "
            "operations on the input (no .detach(), .item(), numpy, argmax or torch.no_grad() "
            "inside forward)", batch_shape=shape)  # fmt: skip
    got = [p for p in params if p.grad is not None]
    if not got:
        return _fail(
            "no gradient reaches the parameters: the output does not depend on them. Look for "
            ".detach(), .item(), numpy, argmax, or torch.no_grad() inside forward(), and for layers kept "
            "in a plain Python list (use nn.ModuleList)", batch_shape=shape)  # fmt: skip
    warnings = []
    if len(got) < len(params):
        warnings.append(
            f"{len(params) - len(got)} of {len(params)} parameter tensors get no gradient "
            "(layers defined in __init__ that forward() never uses)"
        )
    net.eval()
    try:
        with torch.no_grad():
            net(xb[:1])
    except Exception as e:  # noqa: BLE001 - your code may raise anything; the message says what
        return _fail(
            f"your network works on a batch of {n} but fails on ONE sample in evaluation: "
            f"{type(e).__name__}: {e}{_where(e)}\n  do not rely on the batch size in forward() "
            "(a fixed view/reshape of the batch, BatchNorm over a batch of one in train mode...)", batch_shape=shape)  # fmt: skip
    return {"ok": True, "batch_shape": shape, "out_shape": list(out.shape), "warnings": warnings}
