"""Static (constant) sub-programs, indexing and functional layers of the traced graph."""

from __future__ import annotations

import torch
from torch import nn

from .errors import ImportUnsupported
from .layers import ACT_MODULES, SKIP_MODULES, _module
from .tables import _arg, _bind, _const, _fname, _has_tensor


class _Resolved:
    """A traced node whose non-tensor arguments (sizes computed from shapes, paddings, ...) are
    replaced by their values in the import run; tensor arguments stay nodes."""

    def __init__(self, n, vals):
        self.node, self.name, self.op, self.target = n, n.name, n.op, n.target

        def val(a):
            v = vals.get(a.name)
            if isinstance(v, torch.Tensor) or (
                isinstance(v, tuple | list) and any(isinstance(x, torch.Tensor) for x in v)
            ):
                return a
            return a if a.op == "get_attr" else v

        self.args = torch.fx.node.map_arg(n.args, val)
        self.kwargs = torch.fx.node.map_arg(n.kwargs, val)

    def __repr__(self):
        return f"<{self.name}>"


def _static_nodes(graph, vals=None, batch=None, grown=None) -> set:
    """Nodes computed from the network's own tensors and constants only (no path from the input's
    values). Sizes read from the input's shape do not count as a path: the card is written for the
    input size of the import run. A tensor made from sizes alone (arange, a grid, ...) is static
    unless its first axis is the batch (zeros(B, ...) is filled per batch by the card).

    `grown`: {node: first size} of a run with one more sample. It tells torch.ones(2, 8) from
    torch.ones(B, 8) when B is 2; without it, a first axis as long as the batch is the batch."""
    vals, grown = vals or {}, grown or {}

    def is_t(d):
        return _has_tensor(vals.get(d.name))

    out = set()
    for n in graph.nodes:
        if n.op == "get_attr":
            out.add(n.name)
        elif n.op in ("call_function", "call_method", "call_module"):
            deps: list = []
            torch.fx.node.map_arg((n.args, n.kwargs), deps.append)
            tdeps = [d for d in deps if d.op == "get_attr" or not vals or is_t(d)]
            v = vals.get(n.name)
            batch_sized = isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == batch
            if n.name in grown:
                batch_sized = batch_sized and grown[n.name] != batch
            elif (
                tdeps
            ):  # cls_token.expand(B, -1, -1): a size read from the input makes it per batch
                batch_sized = batch_sized and len(tdeps) < len(deps)
            if tdeps and all(d.name in out for d in tdeps) and not batch_sized:
                out.add(n.name)
            elif (vals and n.op != "call_module" and not tdeps and isinstance(v, torch.Tensor)
                  and not batch_sized):  # fmt: skip
                out.add(n.name)  # a constant made from sizes
    return out


def _static_program(node, mods, vals, params, buffers, src_fn, learned=None):
    """The `static` card node (ops_prim.StaticExpr) computing `node` from the network's tensors."""
    order, seen, consts = [], set(), []

    def visit(n):
        if n.name in seen:
            return
        seen.add(n.name)
        if n.op != "get_attr" and not _has_tensor(vals.get(n.name)):
            return  # a size read from a shape: its value is used, it is not computed
        if n is not node and n.op != "get_attr" and learned is not None and n.name not in learned:
            consts.append(n)  # computed from sizes and constants only: its value is written
            return
        torch.fx.node.map_arg((n.args, n.kwargs), visit)
        order.append(n)

    visit(node)
    attrs = [n for n in order if n.op == "get_attr"]
    weights = [
        n for n in attrs if n.target in params or n.target in buffers
    ]  # read as graph inputs (shared)
    inline = [
        n for n in attrs if n.target not in params and n.target not in buffers
    ] + consts  # plain tensor attributes, constants made from sizes
    pos, tensors, inputs = {}, [], []
    for n in weights:
        pos[n.name] = len(inputs)
        inputs.append(src_fn(n))
    for n in inline:  # (their size was checked where the main loop read them)
        t = vals[n.name]
        pos[n.name] = len(inputs) + len(tensors)
        entry = {
            "shape": list(t.shape),
            "learned": False,
            "value": _const(t),
        }  # written into the card
        if t.dtype != torch.float32:
            entry["dtype"] = str(t.dtype).replace("torch.", "")
        tensors.append(entry)
    base = len(inputs) + len(tensors)
    program, layers, layer_refs = [], [], []

    def ref_of(a):
        return pos[a.name]

    def step(n, op_, ins, **kw):
        if any(isinstance(v, torch.fx.Node) for v in kw.values()):
            raise ImportUnsupported(f"{n.name}: {op_} with a tensor as an option on the weights")
        program.append({"op": op_, "in": [ref_of(a) for a in ins], **kw})
        pos[n.name] = base + len(program) - 1

    for n in weights:
        if vals[n.name].dim() == 0:  # written with shape [1] (a param needs an axis): read as ()
            step(n, "item", [n], index=[0])
    for n in order:
        if n.op == "get_attr":
            continue
        n = _Resolved(n, vals)  # sizes computed in the graph -> their values in the import run
        if n.op != "call_module":
            _bind(n, vals)
        f = _fname(n)
        v = vals[n.name]  # (sizes, devices and dtypes read from a tensor are not in `order`)
        a0 = n.args[0] if n.args else None
        if n.op == "call_module":
            m = mods[n.target]
            if isinstance(m, SKIP_MODULES) or type(m).__name__ in ("DropPath", "StochasticDepth"):
                pos[n.name] = ref_of(a0)  # nothing at inference
                continue
            if isinstance(m, nn.Linear):
                layers.append(
                    {
                        "op": "linear",
                        "in": m.in_features,
                        "out": m.out_features,
                        "bias": m.bias is not None,
                    }
                )
                layer_refs.append(n.target)
            elif isinstance(m, nn.Conv1d | nn.Conv2d | nn.Conv3d) and m.padding_mode == "zeros":
                layers.append({"op": "conv", "dims": int(type(m).__name__[-2]), "in": m.in_channels,
                               "out": m.out_channels, "kernel": list(m.kernel_size), "stride": list(m.stride),
                               "padding": m.padding if isinstance(m.padding, str) else list(m.padding),
                               "dilation": list(m.dilation), "groups": m.groups, "bias": m.bias is not None})  # fmt: skip
                layer_refs.append(n.target)
            elif type(m) in ACT_MODULES or isinstance(m, nn.GELU):
                got = _module(m, n.target, tuple(vals[a0.name].shape))
                layers.append({"op": "activation", **got[1]})
            else:
                raise ImportUnsupported(
                    f"{n.target}: {type(m).__name__} inside a computation on the weights"
                )
            step(n, "layer", [a0], layer=len(layers) - 1)
        elif f == "getitem":
            idx = n.args[1]
            if isinstance(idx, torch.fx.Node):
                step(n, "index", [a0, idx])
            else:
                idx = idx if isinstance(idx, tuple) else (idx,)
                if any(isinstance(i, list | tuple | bool) for i in idx):
                    raise ImportUnsupported(f"{n.name}: index {list(idx)} on the weights")
                tens_ix = [i for i in idx if isinstance(i, torch.fx.Node)]
                spec = [{"t": 1 + tens_ix.index(i)} if isinstance(i, torch.fx.Node) else None if i is None
                        else "..." if i is Ellipsis else [i.start, i.stop, i.step] if isinstance(i, slice)
                        else int(i) for i in idx]  # fmt: skip
                step(n, "item", [a0, *tens_ix], index=spec)
        elif (
            f == "get_relative_position_bias"
        ):  # torchvision's wrapped helper: table[index] -> (1, heads, N, N)
            table, index, window = n.args[:3]
            nn_ = int(window[0]) * int(window[1])
            step(n, "index", [table, index])
            program.append({"op": "reshape", "in": [pos[n.name]], "shape": [nn_, nn_, -1]})
            program.append({"op": "permute", "in": [base + len(program) - 1], "order": [2, 0, 1]})
            program.append({"op": "unsqueeze", "in": [base + len(program) - 1], "axis": 0})
            pos[n.name] = base + len(program) - 1
        elif f in ("view", "reshape", "view_as", "reshape_as"):
            step(n, "reshape", [a0], shape=list(v.shape))
        elif f == "permute":
            order_ = (
                n.args[1]
                if len(n.args) == 2 and isinstance(n.args[1], tuple | list)
                else n.args[1:] or n.kwargs["dims"]
            )
            step(n, "permute", [a0], order=[int(d) for d in order_])
        elif f in ("transpose", "swapaxes"):
            step(n, "transpose", [a0], a=int(n.args[1]), b=int(n.args[2]))
        elif f == "unsqueeze":
            step(n, "unsqueeze", [a0], axis=int(_arg(n, 1, "dim")))
        elif f == "squeeze":
            step(n, "reshape", [a0], shape=list(v.shape))
        elif f == "flatten":
            step(
                n,
                "flatten",
                [a0],
                start=int(_arg(n, 1, "start_dim", 0)),
                end=int(_arg(n, 2, "end_dim", -1)),
            )
        elif f in ("expand", "expand_as"):
            step(n, "expand", [a0], shape=list(v.shape))
        elif f in ("repeat", "tile"):
            reps = [int(r) for r in (n.args[1] if len(n.args) == 2 and isinstance(n.args[1], tuple | list)
                                        else n.args[1:])]  # fmt: skip
            src_rank = vals[a0.name].dim()
            reps = [1] * (src_rank - len(reps)) + reps if f == "tile" else reps
            step(n, "tile", [a0], reps=reps)
        elif f == "repeat_interleave":
            reps, d = _arg(n, 1, "repeats"), _arg(n, 2, "dim")
            if not isinstance(reps, int) or d is None:
                raise ImportUnsupported(
                    f"{n.name}: repeat_interleave with tensor repeats or without dim"
                )
            step(n, "repeat_interleave", [a0], repeats=reps, dim=int(d))
        elif f in ("chunk", "split", "unbind"):
            d = int(_arg(n, 2 if f != "unbind" else 1, "dim", 0))
            if f == "chunk":
                step(n, "chunk", [a0], chunks=int(_arg(n, 1, "chunks")), dim=d)
            elif f == "split":
                sz = _arg(n, 1, "split_size_or_sections")
                step(
                    n,
                    "split",
                    [a0],
                    size=int(sz) if isinstance(sz, int) else [int(q) for q in sz],
                    dim=d,
                )
            else:
                step(n, "unbind", [a0], dim=d)
        elif f in ("interpolate", "upsample"):
            size, sf = _arg(n, 1, "size"), _arg(n, 2, "scale_factor")
            if _arg(n, 5, "recompute_scale_factor"):
                sf = None  # torch resizes to the computed size then
            step(n, "interpolate", [a0], size=list(v.shape[2:]), mode=_arg(n, 3, "mode", "nearest"),
                 align_corners=_arg(n, 4, "align_corners"), antialias=bool(_arg(n, 6, "antialias", False)),
                 **({"scale_factor": sf} if size is None and sf is not None else {}))  # fmt: skip
        elif f == "pad":
            if _arg(n, 2, "mode", "constant") != "constant":
                raise ImportUnsupported(f"{n.name}: pad mode {_arg(n, 2, 'mode')!r} on the weights")
            step(n, "pad", [a0], pad=[int(q) for q in _arg(n, 1, "pad")],
                 value=float(_arg(n, 3, "value", 0.0) or 0.0))  # fmt: skip
        elif (
            f == "batch_norm"
            and _arg(n, 5, "training", False)
            and _arg(n, 1, "running_mean") is None
        ):
            w, b = _arg(n, 3, "weight"), _arg(n, 4, "bias")
            step(n, "batch_norm", [a0, *[t for t in (w, b) if t is not None]], eps=float(_arg(n, 7, "eps", 1e-5)),
                 affine=[w is not None, b is not None])  # fmt: skip
        elif f in ("contiguous", "float", "clone", "detach", "to"):
            if v.dtype == vals[a0.name].dtype:
                pos[n.name] = ref_of(a0)
            elif v.dtype in (torch.float32, torch.int64):
                step(n, "float" if v.dtype == torch.float32 else "long", [a0])
            else:
                raise ImportUnsupported(f"{n.name}: {f}({v.dtype}) on the weights")
        elif f in ("long", "int"):
            step(n, "long", [a0])
        elif f in ("add", "sub", "mul", "truediv", "div", "pow", "iadd", "imul", "rsub", "matmul"):
            g = {"truediv": "div", "iadd": "add", "imul": "mul"}.get(f, f)
            a, b = n.args[:2]
            if n.kwargs.get("rounding_mode"):
                raise ImportUnsupported(f"{n.name}: division with rounding_mode")
            if n.kwargs.get("alpha", 1) != 1:
                raise ImportUnsupported(f"{n.name}: {f} with alpha on the weights")
            if isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node):
                step(n, g, [a, b])
            elif isinstance(a, torch.fx.Node):
                step(n, g, [a], value=b)
            else:
                step(n, {"sub": "rsub", "div": "rdiv", "pow": "rpow"}.get(g, g), [b], value=a)
        elif f in ("dropout", "identity"):
            pos[n.name] = ref_of(a0)
        elif f in (
            "exp",
            "sigmoid",
            "log",
            "log2",
            "sign",
            "abs",
            "sqrt",
            "neg",
            "tanh",
            "relu",
            "sin",
            "cos",
        ):
            step(n, f, [a0])
        elif f in ("clamp", "clip"):
            step(n, "clamp", [a0], min=_arg(n, 1, "min"), max=_arg(n, 2, "max"))
        elif f == "softmax":
            step(n, "softmax", [a0], dim=int(_arg(n, 1, "dim")))
        elif f in ("cat", "concat", "stack"):
            step(
                n,
                "stack" if f == "stack" else "cat",
                list(n.args[0]),
                dim=int(_arg(n, 1, "dim", 0)),
            )
        elif f in ("zeros_like", "ones_like"):
            step(n, f, [a0])
        elif f in ("sum", "mean", "amax", "amin") and _arg(n, 1, "dim") is not None:
            d = _arg(n, 1, "dim")
            step(n, "reduce", [a0], fn=f, dim=[int(d)] if isinstance(d, int) else [int(x) for x in d],
                 keepdim=bool(_arg(n, 2, "keepdim", False)))  # fmt: skip
        else:
            raise ImportUnsupported(
                f"{n.name}: operation {f!r} on the weights has no static equivalent"
            )
    # (the node is always the last value: its program holds its own ancestors only)
    return (
        {"tensors": tensors, "program": program} | ({"layers": layers} if layers else {}),
        layer_refs,
        inputs,
    )


def _getitem_tuple(n, base, idx, tuples, mods, vals, add, src, axis, shape):
    """`chunk(...)[i]`, `split(...)[i]`, `unbind(...)[i]`, `lstm(x)[0]`, `mha(q, k, v)[0]`."""
    b = tuples[base.name]
    if b.op == "call_module":
        m = mods[b.target]
        if idx != 0:
            raise ImportUnsupported(
                f"{b.target}: only the output ([0]) of {type(m).__name__} is supported"
            )
        if isinstance(m, nn.MultiheadAttention):
            q, k, v = (b.args + (None, None, None))[:3]
            q, k, v = (
                a or b.kwargs.get(key) for a, key in ((q, "query"), (k, "key"), (v, "value"))
            )
            for i, key in ((3, "key_padding_mask"), (5, "attn_mask")):
                if _arg(b, i, key) is not None:
                    raise ImportUnsupported(f"{b.target}: {key}: attention masks are not supported")
            args = {
                "heads": m.num_heads,
                "bias": m.in_proj_bias is not None,
                "batch_first": m.batch_first,
            }
            if m.add_zero_attn or m.bias_k is not None:
                args.update(add_bias_kv=m.bias_k is not None, add_zero_attn=m.add_zero_attn)
            if not m._qkv_same_embed_dim:
                args.update(kdim=m.kdim, vdim=m.vdim)
            add(n, "mha", [src(q), src(k), src(v)], args, ref=b.target)
            return
        _module(m, b.target, shape(b.args[0]))  # refuses it (e.g. max pooling with return_indices)
        raise ImportUnsupported(f"{b.target}: {type(m).__name__} returns a tuple")
    f = _fname(b)
    x0 = b.args[0]
    if f == "chunk":
        add(
            n,
            "chunk_part",
            [src(x0)],
            {"chunks": _arg(b, 1, "chunks"), "axis": axis(x0, _arg(b, 2, "dim", 0)), "i": idx},
        )
    elif f == "split":
        sz = _arg(b, 1, "split_size_or_sections")
        add(n, "split_part", [src(x0)], {"sizes": list(sz) if isinstance(sz, tuple | list) else sz,
                                         "axis": axis(x0, _arg(b, 2, "dim", 0)), "i": idx})  # fmt: skip
    elif f == "unbind":
        add(n, "select", [src(x0)], {"axis": axis(x0, _arg(b, 1, "dim", 0)), "index": idx})
    elif f in ("max", "min", "sort", "topk"):
        if f in ("max", "min") and idx == 0:
            add(n, "reduce", [src(x0)], {"fn": "amax" if f == "max" else "amin", "axes": [axis(x0, _arg(b, 1, "dim"))],
                                         "keepdim": bool(_arg(b, 2, "keepdim", False))})  # fmt: skip
        else:
            raise ImportUnsupported(f"{n.name}: {f}(...)[{idx}] (indices) has no card equivalent")
    else:
        raise ImportUnsupported(f"{n.name}: item {idx} of {f!r} has no card equivalent")


def _getitem_tensor(n, base, idx, add, src, axis, rank, shape, vals):
    """x[:, 0], x[..., :k], x[:, None]: a chain of select / slice / unsqueeze nodes."""
    idx = idx if isinstance(idx, tuple) else (idx,)
    if any(isinstance(i, torch.fx.Node) for i in idx):
        raise ImportUnsupported(f"{n.name}: indexing with a tensor has no card equivalent")
    r = rank(base)
    if Ellipsis in idx:
        k = idx.index(Ellipsis)
        fill = r - (len([i for i in idx if i is not None]) - 1)
        idx = idx[:k] + (slice(None),) * fill + idx[k + 1 :]
    lists = [i for i in idx if isinstance(i, list | tuple)]
    if len(lists) > 1:  # x[:, [0, 1], [2, 3]] pairs the positions: (B, 2), not (B, 2, 2)
        raise ImportUnsupported(f"{n.name}: index lists on several axes, {lists}")
    if any(type(j) is not int for i in lists for j in i):  # a list of bools is a mask
        raise ImportUnsupported(f"{n.name}: index {lists[0]}")
    cur, ax, out_rank, steps = src(base), 0, r, []
    for i in idx:
        if isinstance(i, bool):  # x[:, True] adds an axis in torch: not an item (a bool is an int)
            raise ImportUnsupported(f"{n.name}: index {i!r}")
        if i is None:
            steps.append(("unsqueeze", {"axis": ax}))
            ax += 1
            out_rank += 1
        elif isinstance(i, list | tuple):
            if ax == 0:
                raise ImportUnsupported(f"{n.name}: indexing the batch axis")
            steps.append(("index_axis", {"axis": ax, "index": list(i)}))
            ax += 1
        elif isinstance(i, int):
            if ax == 0:
                raise ImportUnsupported(f"{n.name}: indexing the batch axis")
            steps.append(("select", {"axis": ax, "index": i}))
            out_rank -= 1
        else:  # a slice (torch refused any other index in the run before)
            if ax == 0 and i != slice(None):
                raise ImportUnsupported(f"{n.name}: slicing the batch axis")
            if i != slice(None):
                steps.append(
                    (
                        "slice",
                        {"axis": ax, "start": i.start or 0, "stop": i.stop, "step": i.step or 1},
                    )
                )
            ax += 1
    if not steps:
        return add(n, "as_kind", [cur], {"to": "nd"})
    for k, (op_, args) in enumerate(steps):
        name = n.name if k == len(steps) - 1 else f"{n.name}_{k}"
        cur = add(name, op_, [cur], args)
    return cur


def _functional_layer(n, f, add, src, shape, vals, params=None):
    """F.layer_norm / F.linear / F.conv2d / F.batch_norm / F.group_norm with the module's own
    parameters (get_attr): the card's layer, its weights taken from those names."""
    x0 = n.args[0]

    def name(a):
        if a is None:
            return None
        if not isinstance(a, torch.fx.Node) or a.op != "get_attr":
            raise ImportUnsupported(f"{n.name}: {f} with weights that are computed, not stored")
        return a.target

    w_args = [
        a
        for a in (*n.args[1:3], n.kwargs.get("weight"), n.kwargs.get("bias"))
        if isinstance(a, torch.fx.Node)
    ]
    call = getattr(n, "node", n)

    def other_use(a):
        """The weight is also read by a call that is not this layer again (another stride, a
        transpose): two layer nodes would hold two copies of it, so it becomes an input."""
        return any((_fname(u), u.args[1:], u.kwargs) != (_fname(call), call.args[1:], call.kwargs)
                   for u in a.users)  # fmt: skip

    # stored = the layer's own learned parameters; a buffer (a fixed filter) or a computed tensor is an input
    stored = all(a.op == "get_attr" and (params is None or a.target in params) for a in w_args)
    is_layer = f in ("linear", "conv1d", "conv2d", "conv3d")
    if is_layer and (not stored or any(other_use(a) for a in w_args)):
        # weights computed from parameters, or shared with another operation
        w, b = _arg(n, 1, "weight"), _arg(n, 2, "bias")
        ins = [src(x0), src(w)] + ([src(b)] if isinstance(b, torch.fx.Node) else [])
        if f == "linear":
            add(n, "linear_fn", ins)
        else:
            add(n, "conv_fn", ins, {"stride": _arg(n, 3, "stride", 1), "padding": _arg(n, 4, "padding", 0),
                                    "dilation": _arg(n, 5, "dilation", 1), "groups": int(_arg(n, 6, "groups", 1))})  # fmt: skip
        return
    if f == "layer_norm":
        ns = _arg(n, 1, "normalized_shape")
        w, b = name(_arg(n, 2, "weight")), name(_arg(n, 3, "bias"))
        if b is not None and w is None:
            raise ImportUnsupported(f"{n.name}: {f} with a bias and no weight")
        add(n, "layer_norm", [src(x0)], {"axes": len(ns), "eps": float(_arg(n, 4, "eps", 1e-5)), "affine": w is not None,
                                         "bias": b is not None}, ref=[r for r in (w, b) if r])  # fmt: skip
    elif f == "rms_norm":
        ns = _arg(n, 1, "normalized_shape")
        w = name(_arg(n, 2, "weight"))
        eps = _arg(n, 3, "eps")
        add(n, "rms_norm", [src(x0)], {"axes": len(ns), "eps": None if eps is None else float(eps),
                                       "affine": w is not None}, ref=[w] if w else None)  # fmt: skip
    elif f == "linear":
        w, b = name(_arg(n, 1, "weight")), name(_arg(n, 2, "bias"))
        out = vals[n.name].shape[-1]
        add(
            n,
            "linear",
            [src(x0)],
            {"out": int(out)} | ({} if b else {"bias": False}),
            ref=[r for r in (w, b) if r],
        )
    elif f in ("conv1d", "conv2d", "conv3d"):
        wt = vals[_arg(n, 1, "weight").name]
        w, b = name(_arg(n, 1, "weight")), name(_arg(n, 2, "bias"))
        k = list(wt.shape[2:])
        nd = len(k)

        def ax(v):
            v = tuple(v) if isinstance(v, tuple | list) else (v,) * nd
            return v[0] if len(set(v)) == 1 else list(v)

        pad = _arg(n, 4, "padding", 0)
        if isinstance(pad, str):
            raise ImportUnsupported(f"{n.name}: functional conv with padding={pad!r}")
        g = int(_arg(n, 6, "groups", 1))
        args = {"out": int(wt.shape[0]), "k": ax(k), "s": ax(_arg(n, 3, "stride", 1)), "pad": ax(pad),
                "dilation": ax(_arg(n, 5, "dilation", 1)), "groups": g, "bias": b is not None}  # fmt: skip
        add(n, "conv", [src(x0)], args, ref=[r for r in (w, b) if r])
    elif f == "batch_norm":
        rm, rv = name(_arg(n, 1, "running_mean")), name(_arg(n, 2, "running_var"))
        w, b = name(_arg(n, 3, "weight")), name(_arg(n, 4, "bias"))
        if _arg(n, 5, "training", False):
            raise ImportUnsupported(f"{n.name}: batch_norm in training mode")
        if (w is None) != (b is None):
            raise ImportUnsupported(f"{n.name}: {f} with only one of weight and bias")
        mom = _arg(n, 6, "momentum", 0.1)
        add(n, "batch_norm", [src(x0)], {"eps": float(_arg(n, 7, "eps", 1e-5)), "affine": w is not None, "track": rm is not None,
                                         **({} if mom == 0.1 else {"momentum": mom})},
            ref=[r for r in (w, b, rm, rv) if r])  # fmt: skip
    else:  # group_norm: the caller passes only the five functional layers handled here
        w, b = name(_arg(n, 2, "weight")), name(_arg(n, 3, "bias"))
        if (w is None) != (b is None):
            raise ImportUnsupported(f"{n.name}: {f} with only one of weight and bias")
        add(n, "group_norm", [src(x0)], {"groups": int(_arg(n, 1, "num_groups")), "eps": float(_arg(n, 4, "eps", 1e-5)),
                                         "affine": w is not None}, ref=[r for r in (w, b) if r])  # fmt: skip
