"""Value-following torch.fx tracing: which layers are leaves, and the run that records every value."""

from __future__ import annotations

import operator

import torch
from torch import nn

from .layers import ACT_MODULES, LIB_LEAVES, SKIP_MODULES, TUPLE_MODULES
from .tables import _has_tensor

LEAF_TYPES = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear,
    nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d,
    nn.InstanceNorm2d, nn.InstanceNorm3d, nn.RMSNorm, nn.LocalResponseNorm, nn.GELU, nn.PReLU, *ACT_MODULES,
    *SKIP_MODULES, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.LPPool1d,
    nn.LPPool2d, nn.LPPool3d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.AdaptiveMaxPool1d,
    nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d, nn.Flatten, nn.Unflatten, nn.Upsample, nn.PixelShuffle,
    nn.PixelUnshuffle, nn.ChannelShuffle, nn.ZeroPad1d, nn.ZeroPad2d, nn.ZeroPad3d, nn.ConstantPad1d,
    nn.ConstantPad2d, nn.ConstantPad3d, nn.ReflectionPad1d, nn.ReflectionPad2d, nn.ReflectionPad3d,
    nn.ReplicationPad1d, nn.ReplicationPad2d, nn.ReplicationPad3d, nn.CircularPad1d, nn.CircularPad2d,
    nn.CircularPad3d, nn.Embedding, nn.Unfold, nn.Fold, *TUPLE_MODULES,
)  # fmt: skip


def _defaults(root) -> dict:
    """forward(x, mask=None, ...): the arguments that have a default keep it in the trace."""
    import inspect

    return {p.name: p.default for p in list(inspect.signature(root.forward).parameters.values())[1:]
            if p.default is not inspect.Parameter.empty}  # fmt: skip


class _Tracer(torch.fx.Tracer):
    """torch.nn layers the card can write are leaves; everything else is traced into."""

    def trace(self, root, concrete_args=None):
        # a proxy is never None: `if mask is not None` would record the branch the run does not take
        return super().trace(root, _defaults(root) if concrete_args is None else concrete_args)

    def is_leaf_module(self, m, qualname):
        return is_leaf(m)


class _no_proxies_left:
    """Tracing runs forward, which may cache a value on the model (self.rel_indices = ...): a proxy
    left there is taken back afterwards (a real tensor stays, as after a first forward call)."""

    def __init__(self, root):
        self.root = root

    def __enter__(self):
        self.saved = [
            (m, dict(m.__dict__), dict(m._buffers), dict(m._parameters))
            for m in self.root.modules()
        ]
        return self

    def __exit__(self, *exc):
        for m, *before in self.saved:
            for now, old in zip((m.__dict__, m._buffers, m._parameters), before, strict=True):
                for k in [k for k, v in now.items() if isinstance(v, torch.fx.Proxy)]:
                    if k in old:
                        now[k] = old[k]
                    else:
                        del now[k]
            for v in m.__dict__.values():  # a cache dict (EfficientViT's attention_bias_cache)
                if isinstance(v, dict) and not isinstance(v, nn.Module):
                    for k in [k for k, x in v.items() if isinstance(x, torch.fx.Proxy)]:
                        del v[k]
        return False


class _Concrete:
    """What a proxy of the concrete trace knows: its value in the import run. `if`, len(), int(),
    range() and iteration on sizes use that value (the card is written for one input size anyway)."""

    def _v(self):
        return self.tracer.values[self.node]

    def __len__(self):
        return len(self._v())

    def __int__(self):
        return int(self._v())

    def __index__(self):
        return int(self._v())

    def __float__(self):
        return float(self._v())

    def __getattr__(self, k):
        if k in ("device", "dtype", "is_cuda", "requires_grad", "layout"):  # read, not computed
            return getattr(self._v(), k)
        return _ConcreteAttribute(self, k)  # x.shape, x.view(...): a proxy that knows its value too

    def __setitem__(self, key, value):  # t[..., 2] = v on a tensor made in forward
        return self.tracer.create_proxy("call_function", operator.setitem, (self, key, value), {})


class _ConcreteProxy(_Concrete, torch.fx.Proxy):
    pass


class _ConcreteAttribute(_Concrete, torch.fx.proxy.Attribute):
    pass


class _ConcreteTracer(_Tracer):
    """torch.fx tracing that runs every operation on the example input as it is recorded, so the
    Python control flow of a model (if H % p, for i in range(n), len(x), int(H / 2)) follows the
    values of the import run instead of failing. Used when plain tracing fails."""

    def __init__(self, x):
        super().__init__()
        self.x, self.values, self.root_, self.concrete = x, {}, None, {}

    def trace(self, root, concrete_args=None):
        self.root_ = root
        concrete_args = _defaults(root) if concrete_args is None else concrete_args
        self.concrete = dict(concrete_args)
        # forward may cache tensors on the model (self.rel_indices = ...): a value computed from the
        # trace (a proxy) is taken back after; a real tensor stays, as after a first forward call
        try:
            with _no_proxies_left(root):
                return super().trace(root, concrete_args)
        finally:
            self.values.clear()

    def proxy(self, node):
        return _ConcreteProxy(node, self)

    def _attr(self, target):
        v = self.root_
        for part in target.split("."):
            v = getattr(v, part)
        return v

    def to_bool(self, obj):
        return bool(self.values[obj.node])

    def iter(self, obj):
        return iter(self.values[obj.node])

    def keys(self, obj):
        return self.values[obj.node].keys()

    def create_proxy(
        self, kind, target, args, kwargs, name=None, type_expr=None, proxy_factory_fn=None
    ):
        p = super().create_proxy(kind, target, args, kwargs, name, type_expr, proxy_factory_fn)

        def get(t):
            if (
                t not in self.values and t.op == "get_attr"
            ):  # a constant tensor fx attached to the root
                self.values[t] = self._attr(t.target)
            return self.values[t]

        def val(a):
            return torch.fx.node.map_aggregate(
                a, lambda t: get(t) if isinstance(t, torch.fx.Node) else t
            )

        a, kw = val(p.node.args), val(p.node.kwargs)
        import contextlib

        from torch.fx import _symbolic_trace as st

        unpatched = getattr(
            st, "_maybe_revert_all_patches", contextlib.nullcontext
        )  # plain torch while computing
        with torch.no_grad(), unpatched():
            if kind == "placeholder":  # the input; another argument keeps its default (a None mask)
                name = (
                    target if target in self.concrete else target.rsplit("_", 1)[0]
                )  # fx names it mask_1
                v = self.concrete.get(name, self.x)
            elif kind == "get_attr":
                v = self._attr(target)
            elif kind == "call_function":
                v = target(*a, **kw)
            elif kind == "call_method":
                v = getattr(a[0], target)(*a[1:], **kw)
            else:  # call_module
                v = self.root_.get_submodule(target)(*a, **kw)
        self.values[p.node] = v
        return p


def is_leaf(m) -> bool:
    """A torch.nn layer the card can write: its own class, or a subclass that keeps its forward
    (a subclass with another forward, like torchvision's LayerNorm2d, is traced into)."""
    if type(m).__name__ in ("DropPath", "StochasticDepth", *LIB_LEAVES):
        return True
    return any(isinstance(m, t) and type(m).forward is t.forward for t in LEAF_TYPES)


class _Values(torch.fx.Interpreter):
    """Runs the traced graph once and keeps every node's value (shapes, constants)."""

    KEEP = 4096  # activations larger than this are kept as their shape only (device "meta")

    def __init__(self, gm):
        super().__init__(gm)
        self.values = {}
        self.from_input = set()

    def run_node(self, n):
        v = super().run_node(n)
        deps: list = []
        torch.fx.node.map_arg((n.args, n.kwargs), deps.append)
        if n.op == "placeholder" or any(
            d.name in self.from_input and _has_tensor(self.values.get(d.name)) for d in deps
        ):
            self.from_input.add(n.name)
            if isinstance(v, torch.Tensor) and v.numel() > self.KEEP:
                # an activation: only its shape and dtype are read by the import (memory: a large
                # network keeps hundreds of them)
                self.values[n.name] = torch.empty(v.shape, dtype=v.dtype, device="meta")
                return v
        self.values[n.name] = v
        return v
