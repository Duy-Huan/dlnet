"""The traced graph -> card nodes (`nodes_of`)."""

from __future__ import annotations

import torch
from torch import nn

from .errors import ImportUnsupported
from .layers import _module
from .static import (
    _functional_layer,
    _getitem_tensor,
    _getitem_tuple,
    _Resolved,
    _static_nodes,
    _static_program,
)
from .tables import (
    ALIAS_F,
    CAST_F,
    FUNC_ACT,
    INLINE_MAX,
    MERGE_USERS,
    NON_TENSOR,
    OPTIONS,
    UNARY_F,
    _arg,
    _bind,
    _const,
    _fname,
    _has_tensor,
)
from .tracing import _ConcreteTracer, _no_proxies_left, _Tracer, _Values


def _trace(model: nn.Module, x) -> torch.fx.GraphModule:
    """Trace with plain torch.fx; when that fails, follow the values of the run on `x`."""
    try:
        with _no_proxies_left(model):
            return torch.fx.GraphModule(model, _Tracer().trace(model))
    except ImportUnsupported:
        raise
    except Exception as e:  # noqa: BLE001  control flow on sizes, len(), int(): follow the values of this run
        try:
            return torch.fx.GraphModule(model, _ConcreteTracer(x).trace(model))
        except Exception as e2:  # einops, data-dependent control flow, ...
            raise ImportUnsupported(
                f"torch.fx cannot trace this model ({type(e).__name__}: {str(e)[:120]}; with the values of "
                f"the run: {type(e2).__name__}: {str(e2)[:120]}): write the card by hand"
            ) from e2


def _learned_nodes(gm, vals, mods, params) -> set:
    """Nodes whose value depends on a learned parameter (not only on its device / shape)."""
    learned: set = set()
    for g in gm.graph.nodes:
        if g.op == "get_attr":
            if g.target in params:
                learned.add(g.name)
            continue
        if not _has_tensor(vals.get(g.name)):
            continue
        if g.op == "call_module" and any(True for _ in mods[g.target].parameters()):
            learned.add(g.name)
            continue
        gd: list = []
        torch.fx.node.map_arg((g.args, g.kwargs), gd.append)
        if any(d.name in learned for d in gd):
            learned.add(g.name)
    return learned


def nodes_of(model: nn.Module, classes: int | None = None, x=None):
    """(card nodes, whether the model's last Linear became the head, the head's layer name).

    `x`: an example input (batch included). Every node of the traced graph is mapped on its
    concrete value: shapes, sizes and constants come from one run on `x`."""
    if x is None:
        raise ImportUnsupported("an example input is needed to read the shapes")
    gm = _trace(model, x)
    run = _Values(gm)
    with torch.no_grad():
        run.run(x)
    grown = {}
    if any(isinstance(v, torch.Tensor) and v.dim() > 0 and v.shape[0] == x.shape[0]
           and k not in run.from_input for k, v in run.values.items()):  # fmt: skip
        grown = _leading_sizes(model, torch.cat([x, x[:1]]))
    return _Importer(model, gm, run.values, x, grown).run(classes)


def _leading_sizes(model, x) -> dict:
    """{node: size of its first axis} in a run on `x` ({} for a model that refuses this batch size)."""
    try:
        run = _Values(_trace(model, x))
        with torch.no_grad():
            run.run(x)
    except Exception:  # noqa: BLE001  a batch size written into forward: the caller has a fallback
        return {}
    return {k: v.shape[0] for k, v in run.values.items() if isinstance(v, torch.Tensor) and v.dim()}


class _Importer:
    """One walk over the traced graph that writes the card nodes.

    The state is what the walk has to remember between nodes: which tensors are still waiting to
    be written as parameters, which are time-major, which permutes moved the batch axis, and
    which layers were already written (a layer called again shares its weights)."""

    def __init__(self, model: nn.Module, gm, vals: dict, x, grown=None) -> None:
        self.gm, self.vals, self.x = gm, vals, x
        self.mods = dict(model.named_modules())
        self.params = dict(model.named_parameters())
        self.buffers = dict(model.named_buffers())
        self.static = _static_nodes(gm.graph, vals, x.shape[0], grown)
        self.learned = _learned_nodes(gm, vals, self.mods, self.params)
        self.alias: dict = {}
        self.nodes: list = []
        self.tuples: dict = {}
        self.out = None
        self.pending: dict = {}  # get_attr tensors: a param node is written where one is first used as data
        self.done_static: set = set()
        self.first_use: dict = {}  # (layer name, op, args) -> the first node written from it
        self.tmajor: set = (
            set()
        )  # tensors that are (L, B, ...) in the original; the card keeps them (B, L, ...)
        self.tm_ok = {
            "v": False
        }  # set while an operation that understands time-major tensors reads one
        self.lead: set = (
            set()
        )  # stack(xs, dim=0) only reduced over dim 0: stacked on axis 1 in the card
        self.moved: dict = {}  # permutes that move the batch axis: written as select + permute where they are indexed

    def _is_zeros(self, a) -> bool:
        """zeros(...), also moved to a device: the initial state a recurrent layer has anyway."""
        if a.op == "get_attr":  # a tensor made in forward; a learned or stored state is not one
            stored = a.target in self.params or a.target in self.buffers
            return not stored and not bool(self.vals[a.name].any())
        f = _fname(a)
        return f in ("zeros", "zeros_like", "new_zeros") or (
            f in (*ALIAS_F, *CAST_F) and self._is_zeros(a.args[0])
        )

    def is_t(self, a):
        vals = self.vals
        return isinstance(a, torch.fx.Node) and isinstance(vals.get(a.name), torch.Tensor)

    def shape(self, a):
        vals = self.vals
        return tuple(vals[a.name].shape)

    def from_moved(self, n, p_node, i):
        """permute(order)[i] == select(order[0], i) then a permute of the other axes."""
        add = self.add
        moved = self.moved
        src = self.src
        x, order = moved[p_node.name]
        j = order[0]
        rest = [a if a < j else a - 1 for a in order[1:]]
        if rest[0] != 0:
            raise ImportUnsupported(
                f"{n.name}: the batch axis does not come back first after indexing"
            )
        name = getattr(n, "name", n)
        if rest == list(range(len(rest))):
            return add(n, "select", [src(x)], {"axis": j, "index": int(i)})
        sel = add(f"{name}_sel", "select", [src(x)], {"axis": j, "index": int(i)})
        return add(n, "permute", [sel], {"order": rest})

    def src(self, a):
        add = self.add
        alias = self.alias
        buffers = self.buffers
        done_static = self.done_static
        learned = self.learned
        mods = self.mods
        moved = self.moved
        params = self.params
        pending = self.pending
        src = self.src
        static = self.static
        tm_ok = self.tm_ok
        tmajor = self.tmajor
        vals = self.vals
        if a.name in moved:
            raise ImportUnsupported(
                f"{a.name}: a permute that moves the batch axis is used other than by [i] / unbind(0)"
            )
        if a.name in tmajor and not tm_ok["v"]:
            raise ImportUnsupported(f"{a.name}: a time-major tensor (batch on axis 1) is used by an operation other "
                                    "than a recurrent layer, a transpose back to batch first, or indexing")  # fmt: skip
        if a.name in pending:
            args, ref = pending.pop(a.name)
            add(a, "param", [], args, ref=ref)
        elif (
            a.name in static
            and a.op != "get_attr"
            and a.name not in done_static
            and a.name not in learned
        ):
            # computed from sizes, constants and buffers only: its value in this run is a constant
            t = vals[a.name]
            if t.numel() > INLINE_MAX:
                raise ImportUnsupported(f"{a.name}: a constant tensor of {t.numel():,} values")
            entry = {
                "shape": list(t.shape) or [1],
                "learned": False,
                "value": _const(t.reshape(t.shape or (1,))),
            }
            if t.dtype != torch.float32:
                entry["dtype"] = str(t.dtype).replace("torch.", "")
            add(a, "static", [], {"tensors": [entry], "program": []})
            done_static.add(a.name)
        elif a.name in static and a.op != "get_attr" and a.name not in done_static:
            args, refs, ins = _static_program(a, mods, vals, params, buffers, src, learned)
            add(a, "static", ins, args, ref=refs or None)
            done_static.add(a.name)
        return alias.get(a.name, a.name)

    def rank(self, a):
        shape = self.shape
        return len(shape(a))

    def axis(self, a, d):
        rank = self.rank
        d = int(d)
        return d + rank(a) if d < 0 else d

    def add(self, n, module, sources, args=None, ref=None):
        first_use = self.first_use
        nodes = self.nodes
        node = {"id": getattr(n, "name", n), "module": module}
        for k, v in (args or {}).items():
            if isinstance(v, torch.fx.Node):
                raise ImportUnsupported(f"{node['id']}: {module} with a tensor as its {k}")
        prev = nodes[-1]["id"] if nodes else "input"
        if module == "static" and sources:
            node["from"] = sources
        elif module in ("param", "static"):
            pass
        elif len(sources) > 1 or module in ("mha",):
            node["from"] = sources
        elif sources[0] != prev:
            node["from"] = sources[0]
        if args:
            node["args"] = args
        if ref:
            node["ref"] = ref
            key = (str(ref), module, str(args))
            if key in first_use and module != "static":  # a layer called again: shared weights
                node["share"] = first_use[key]
            else:
                first_use.setdefault(key, node["id"])
        nodes.append(node)
        return node["id"]

    def scalar_or_merge(self, n, fn, a, b, rev_fn=None):
        _num = self._num
        add = self.add
        is_t = self.is_t
        src = self.src
        if is_t(a) and is_t(b):
            add(n, {"truediv": "div", "floordiv": "div"}.get(fn, fn), [src(a), src(b)])
        elif is_t(a):
            add(n, "scalar", [src(a)], {"fn": fn, "value": _num(b)})
        else:  # (arithmetic on sizes only never reaches here: its value is not a tensor)
            add(n, "scalar", [src(b)], {"fn": rev_fn or fn, "value": _num(a)})

    def _times(self, n, b, value):
        """alpha * b as a node of its own; on the weights that is a `static` node."""
        b_id, name = self.src(b), f"{n.name}_alpha"
        if b.op == "get_attr" or b.name in self.static:
            step = {"op": "mul", "in": [0], "value": value}
            return self.add(name, "static", [b_id], {"tensors": [], "program": [step]})
        return self.add(name, "scalar", [b_id], {"fn": "mul", "value": value})

    def _num(self, v):  # a number (sizes computed from shapes are already values: _Resolved)
        return float(v) if isinstance(v, float) else v

    def run(self, classes):
        """Write every node, then decide whether the last Linear is the head."""
        vals = self.vals
        for n in self.gm.graph.nodes:
            if n.op == "placeholder":
                self.alias[n.name] = "input"
            elif n.op == "output":
                self._output(n)
            else:
                self._node(n, vals.get(n.name))
        return self._finish(classes)

    def _output(self, n):
        src = self.src
        outv = n.args[0]
        if isinstance(outv, tuple | list):
            raise ImportUnsupported(
                "the model returns several outputs (an auxiliary head?): give the module that returns one"
            )
        if isinstance(outv, dict):
            raise ImportUnsupported(
                "the model returns a dict: give the module that returns the tensor"
            )
        self.out = src(outv)

    def _node(self, n, v):
        add = self.add
        alias = self.alias
        buffers = self.buffers
        mods = self.mods
        params = self.params
        pending = self.pending
        shape = self.shape
        src = self.src
        static = self.static
        tuples = self.tuples
        vals = self.vals
        if n.op in ("call_function", "call_method", "call_module"):
            n = _Resolved(n, vals)  # sizes computed from shapes -> their values in this run
        if n.name in static and n.op != "get_attr":
            return  # computed from the network's own tensors only: a static node, written where it is used
        if n.op == "get_attr":
            t = n.target
            if t in params:
                pending[n.name] = ({"shape": list(params[t].shape) or [1]}, t)
            elif t in buffers:
                b = buffers[t]
                bargs = {"shape": list(b.shape) or [1], "learned": False}
                if b.dtype != torch.float32:
                    bargs["dtype"] = str(b.dtype).replace(
                        "torch.", ""
                    )  # e.g. an integer index table
                pending[n.name] = (bargs, t)
            else:  # a plain tensor attribute (not a weight): its values go into the card
                if v.numel() > INLINE_MAX:
                    raise ImportUnsupported(
                        f"{t}: a constant tensor of {v.numel():,} values used as data"
                    )
                entry = {"shape": list(v.shape), "learned": False, "value": _const(v)}
                if v.dtype != torch.float32:
                    entry["dtype"] = str(v.dtype).replace("torch.", "")
                add(n, "static", [], {"tensors": [entry], "program": []})
            return
        if not isinstance(v, torch.Tensor):
            if isinstance(v, tuple | list) and any(isinstance(x_, torch.Tensor) for x_ in v):
                if n.op != "call_module":
                    _bind(n, vals)
                tuples[n.name] = n
                return
            if isinstance(v, NON_TENSOR) or (
                isinstance(v, tuple | list) and all(isinstance(x_, NON_TENSOR) for x_ in v)
            ):
                alias[n.name] = (
                    None  # sizes, shapes, dims: read from the values, never computed by the card
                )
                return
            raise ImportUnsupported(f"{n.name}: produces {type(v).__name__}, not a tensor")
        if n.op == "call_module":
            m = mods[n.target]
            x0, *more = [a for a in (*n.args, *n.kwargs.values()) if a is not None]
            if more:  # e.g. the output_size of a transposed convolution
                raise ImportUnsupported(
                    f"{n.target}: {type(m).__name__} called with {len(more) + 1} arguments"
                )
            got = _module(m, n.target, shape(x0))
            if got is None:
                alias[n.name] = src(x0)
                return
            add(n, got[0], [src(x0)], got[1], ref=n.target)
            if getattr(m, "inplace", False):
                alias[x0.name] = n.name  # later reads of x0 see the new values
            return
        _bind(n, vals)
        self._function(n, v)

    def _function(self, n, v):
        add = self.add
        alias = self.alias
        is_t = self.is_t
        shape = self.shape
        src = self.src
        static = self.static
        vals = self.vals
        x = self.x
        f = _fname(n)
        inplace_of = None
        if f.endswith("_") and f[:-1] in (
            "add",
            "sub",
            "mul",
            "div",
            "clamp",
            "relu",
            "sigmoid",
            "tanh",
            "neg",
        ):
            f = f[:-1]  # in-place: the same value (verify compares the outputs)
            inplace_of = n.args[0]  # x.mul_(g): later reads of x read this node
        if "inplace" in OPTIONS.get(f, ()) and _arg(n, OPTIONS[f].index("inplace"), "inplace"):
            inplace_of = n.args[0]  # F.relu(x, inplace=True)
        tens = [a for a in n.args if is_t(a)]
        if f == "getitem" and not getattr(n, "node", n).users:
            return  # an unused item (`y, _ = rnn(x)`)
        if f == "getitem":
            self._getitem(n)
            return
        if f in ("expand", "expand_as", "broadcast_to") and (
            n.args[0].op == "get_attr" or n.args[0].name in static
        ):
            users = list(getattr(n, "node", n).users)
            if all(_fname(u) in MERGE_USERS for u in users):
                alias[n.name] = src(n.args[0])  # merges broadcast a param against the batch
            else:  # e.g. a learned query given to a Linear: the param made as large as the batch (+ 0)
                z = add(
                    f"{n.name}_zeros", "fill", ["input"], {"shape": list(v.shape[1:]), "value": 0.0}
                )
                add(n, "add", [z, src(n.args[0])])
            return
        if (
            f in ("repeat", "tile")
            and isinstance(n.args[0], torch.fx.Node)
            and (n.args[0].op == "get_attr" or n.args[0].name in static)
            and v.dim() > 0
            and v.shape[0] == x.shape[0]
            and shape(n.args[0])[:1] == (1,)
            and len(shape(n.args[0])) == v.dim()
        ):  # pos.repeat(B, 1, 1, 1): the other axes repeated on the weights, then made batch-sized (+ 0)
            reps = (
                n.args[1]
                if len(n.args) == 2 and isinstance(n.args[1], tuple | list)
                else n.args[1:]
            )
            reps = [1, *(int(r) for r in reps[1:])]
            base = src(n.args[0])
            if any(r != 1 for r in reps):
                base = add(f"{n.name}_tile", "static", [base],
                           {"tensors": [], "program": [{"op": "tile", "in": [0], "reps": reps}]})  # fmt: skip
            z = add(
                f"{n.name}_zeros", "fill", ["input"], {"shape": list(v.shape[1:]), "value": 0.0}
            )
            add(n, "add", [z, base])
            return
        if f in CAST_F and isinstance(n.args[0], torch.fx.Node) and is_t(n.args[0]) \
                and vals[n.args[0].name].dtype != v.dtype:  # fmt: skip
            # (x > 0).float(): the dtype changes what later arithmetic means (bool + bool is OR)
            add(n, "cast", [src(n.args[0])], {"dtype": str(v.dtype).replace("torch.", "")})
            return
        if f in ALIAS_F or f in CAST_F:
            alias[n.name] = src(n.args[0])
            return
        if not (
            self._arith(n, f, v, tens)
            or self._activation(n, f, v, tens)
            or self._shape_ops(n, f, v, tens)
            or self._reduce_ops(n, f, v, tens)
            or self._misc_ops(n, f, v, tens)
        ):
            raise ImportUnsupported(f"{n.name}: operation {f!r} has no card equivalent")
        if inplace_of is not None:
            alias[inplace_of.name] = alias.get(n.name, n.name)

    def _getitem(self, n):
        add = self.add
        axis = self.axis
        from_moved = self.from_moved
        mods = self.mods
        moved = self.moved
        rank = self.rank
        shape = self.shape
        src = self.src
        tm_ok = self.tm_ok
        tmajor = self.tmajor
        tuples = self.tuples
        vals = self.vals
        base, idx = n.args
        if base.name in moved and isinstance(idx, int):
            from_moved(n, base, idx)
            return
        if base.name in tmajor:  # x[t] of (L, B, ...): the card's tensor is (B, L, ...)
            ix = idx if isinstance(idx, tuple) else (idx,)
            ix = (*ix, slice(None)) if len(ix) == 1 else ix
            ix = (ix[1], ix[0], *ix[2:])
            tm_ok["v"] = True
            _getitem_tensor(n, base, ix, add, src, axis, rank, shape, vals)
            tm_ok["v"] = False
            if isinstance(ix[1], slice):
                tmajor.add(n.name)
            return
        tb = tuples.get(base.name)
        if (
            tb is not None
            and tb.op == "call_module"
            and isinstance(mods[tb.target], nn.LSTM | nn.GRU | nn.RNN)
        ):
            if idx != 0:
                raise ImportUnsupported(
                    f"{tb.target}: only the output ([0]) of a recurrent layer is supported"
                )
            state = _arg(tb, 1, "hx")
            states = state if isinstance(state, tuple | list) else [state]
            if not all(s is None or self._is_zeros(s) for s in states):
                raise ImportUnsupported(f"{tb.target}: hx: an initial state other than zeros")
            got = _module(mods[tb.target], tb.target, shape(tb.args[0]))
            x_in = tb.args[0]
            args = dict(got[1])
            if x_in.name in tmajor and not args["batch_first"]:
                args["batch_first"] = True  # the card's tensor is batch first; the output stays so
                tmajor.add(n.name)
            elif not args["batch_first"]:
                raise ImportUnsupported(f"{tb.target}: batch_first=False on a batch-first tensor")
            tm_ok["v"] = True
            add(n, "recurrent", [src(x_in)], args, ref=tb.target)
            tm_ok["v"] = False
            return
        if (
            tb is not None
            and _fname(tb) == "unbind"
            and tb.args[0].name in moved
            and _arg(tb, 1, "dim", 0) == 0
        ):
            from_moved(n, tb.args[0], idx)
            return
        if base.name in tuples:
            _getitem_tuple(n, base, idx, tuples, mods, vals, add, src, axis, shape)
            return
        _getitem_tensor(n, base, idx, add, src, axis, rank, shape, vals)
        return

    def _arith(self, n, f, v, tens) -> bool:
        _num = self._num
        add = self.add
        alias = self.alias
        axis = self.axis
        is_t = self.is_t
        lead = self.lead
        rank = self.rank
        scalar_or_merge = self.scalar_or_merge
        src = self.src
        if f in ("add", "iadd", "radd", "sub", "isub", "rsub"):
            a, b = (n.args[1], n.args[0]) if f == "rsub" else n.args[:2]
            fn = "sub" if "sub" in f else "add"
            alpha = n.kwargs.get("alpha", 1)
            if alpha == 1:
                scalar_or_merge(n, fn, a, b, "rsub" if fn == "sub" else None)
            elif not is_t(b):
                scalar_or_merge(n, fn, a, _num(b) * alpha)
            else:  # a + alpha * b
                scaled = self._times(n, b, alpha)
                if is_t(a):
                    add(n, fn, [src(a), scaled])
                else:
                    add(
                        n,
                        "scalar",
                        [scaled],
                        {"fn": "rsub" if fn == "sub" else fn, "value": _num(a)},
                    )
        elif f in ("mul", "imul", "rmul"):
            scalar_or_merge(n, "mul", n.args[0], n.args[1])
        elif f in ("truediv", "div", "itruediv"):
            if n.kwargs.get("rounding_mode"):
                raise ImportUnsupported(f"{n.name}: division with rounding_mode")
            scalar_or_merge(n, "div", n.args[0], n.args[1], "rdiv")
        elif f in ("pow",):
            scalar_or_merge(n, "pow", n.args[0], n.args[1], "rpow") if not (
                is_t(n.args[0]) and is_t(n.args[1])
            ) else add(n, "pow2", [src(n.args[0]), src(n.args[1])])
        elif f in ("gt", "lt", "ge", "le", "eq", "ne"):
            a, b = n.args[:2]
            if is_t(a) and is_t(b):
                add(n, "compare", [src(a), src(b)], {"fn": f})
            else:  # x > 2 (Python turns 2 < x into x > 2: the constant never comes first)
                add(n, "scalar", [src(a)], {"fn": f, "value": _num(b)})
        elif f in ("matmul", "bmm"):
            add(n, "matmul", [src(n.args[0]), src(n.args[1])])
        elif f in ("cat", "concat", "concatenate") and len(n.args[0]) == 1:
            alias[n.name] = src(n.args[0][0])
        elif f in ("cat", "concat", "concatenate", "stack"):
            seq = n.args[0]
            d = _arg(n, 1, "dim", 0)
            ax = axis(n, d) if f != "stack" else int(d) % (rank(seq[0]) + 1)
            users = list(getattr(n, "node", n).users)
            if f == "stack" and ax == 0 and users and all(
                _fname(u) in ("sum", "mean", "amax", "amin") and _arg(u, 1, "dim") in (0, (0,), [0])
                and not _arg(u, 2, "keepdim", False) for u in users
            ):  # fmt: skip
                ax = 1  # stack(xs, 0).sum(0): the card stacks after the batch axis and reduces that axis
                lead.add(n.name)
            add(n, "stack" if f == "stack" else "concat", [src(a) for a in seq], {"axis": ax})
        else:
            return False
        return True

    def _activation(self, n, f, v, tens) -> bool:
        _num = self._num
        add = self.add
        axis = self.axis
        src = self.src
        if f in FUNC_ACT:
            add(n, "activation", [src(tens[0])], {"fn": FUNC_ACT[f]})
        elif f == "gelu":
            add(
                n,
                "activation",
                [src(tens[0])],
                {"fn": "gelu_tanh" if n.kwargs.get("approximate") == "tanh" else "gelu"},
            )
        elif f in ("leaky_relu",):
            add(
                n,
                "activation",
                [src(tens[0])],
                {"fn": "leaky_relu", "a": _arg(n, 1, "negative_slope", 0.01)},
            )
        elif f in ("elu", "celu"):
            add(n, "activation", [src(tens[0])], {"fn": f, "a": _arg(n, 1, "alpha", 1.0)})
        elif f == "softplus":
            add(
                n,
                "activation",
                [src(tens[0])],
                {
                    "fn": "softplus",
                    "a": _arg(n, 1, "beta", 1.0),
                    "b": _arg(n, 2, "threshold", 20.0),
                },
            )
        elif f in ("hardtanh",):
            add(
                n,
                "activation",
                [src(tens[0])],
                {
                    "fn": "hardtanh",
                    "a": _arg(n, 1, "min_val", -1.0),
                    "b": _arg(n, 2, "max_val", 1.0),
                },
            )
        elif f in ("softmax", "log_softmax"):
            d = _arg(n, 1, "dim")
            if d is None:
                raise ImportUnsupported(f"{n.name}: {f} without dim")
            add(n, "activation", [src(tens[0])], {"fn": f, "a": axis(n, d)})
        elif f == "glu":
            add(
                n,
                "activation",
                [src(tens[0])],
                {"fn": "glu", "a": axis(n.args[0], _arg(n, 1, "dim", -1))},
            )
        elif f in ("clamp", "clip", "clamp_min", "clamp_max"):
            lo = _arg(n, 1, "min") if f != "clamp_max" else None
            hi = (
                _arg(n, 2, "max")
                if f in ("clamp", "clip")
                else (_arg(n, 1, "max") if f == "clamp_max" else None)
            )
            add(
                n,
                "clamp",
                [src(tens[0])],
                {
                    "min": _num(lo) if lo is not None else None,
                    "max": _num(hi) if hi is not None else None,
                },
            )
        elif f in ("invert", "logical_not") and v.dtype == torch.bool:
            add(n, "unary", [src(tens[0])], {"fn": "logical_not"})
        elif f in UNARY_F:
            add(n, "unary", [src(tens[0])], {"fn": f})
        else:
            return False
        return True

    def _shape_ops(self, n, f, v, tens) -> bool:
        add = self.add
        alias = self.alias
        axis = self.axis
        moved = self.moved
        shape = self.shape
        src = self.src
        tm_ok = self.tm_ok
        tmajor = self.tmajor
        if f in ("reshape", "view", "reshape_as", "view_as"):
            if v.dtype != self.vals[n.args[0].name].dtype:  # x.view(torch.int32): the raw bits
                raise ImportUnsupported(f"{n.name}: view({v.dtype}) has no card equivalent")
            add(n, "reshape", [src(n.args[0])], {"shape": list(v.shape[1:])})
        elif f in ("expand", "expand_as", "broadcast_to"):
            if list(v.shape) == list(shape(n.args[0])):
                alias[n.name] = src(n.args[0])
            elif v.shape[0] != shape(n.args[0])[0]:
                raise ImportUnsupported(f"{n.name}: expand of the batch axis")
            else:
                add(n, "expand", [src(n.args[0])], {"shape": list(v.shape[1:])})
        elif f == "flatten":
            st = axis(n.args[0], _arg(n, 1, "start_dim", 0))
            if st == 0:  # the batch axis merges with the next ones: a reshape whose batch grows
                add(n, "reshape", [src(n.args[0])], {"shape": list(v.shape[1:])})
            else:
                add(
                    n,
                    "flatten_axes",
                    [src(n.args[0])],
                    {"start": st, "end": axis(n.args[0], _arg(n, 2, "end_dim", -1))},
                )
        elif f == "permute":
            order = (
                n.args[1]
                if len(n.args) == 2 and isinstance(n.args[1], tuple | list)
                else n.args[1:] or n.kwargs.get("dims")
            )
            order = [axis(n.args[0], d) for d in order]
            tm_in = n.args[0].name in tmajor
            if tm_in:  # the card's tensor is batch first: swap axes 0 and 1 of the order
                order = [{0: 1, 1: 0}.get(a, a) for a in order]
                tm_ok["v"] = True
            users = list(getattr(n, "node", n).users)
            split_only = bool(users) and all(_fname(u) in ("unbind", "getitem") for u in users)
            if (
                order[0] != 0 and order[1] == 0 and not split_only
            ):  # -> time-major: the card keeps the batch first
                bf = [0, order[0], *order[2:]]
                if bf == list(range(len(bf))):
                    alias[n.name] = src(n.args[0])
                else:
                    add(n, "permute", [src(n.args[0])], {"order": bf})
                tmajor.add(n.name)
                tm_ok["v"] = False
                return True
            if (
                order[0] != 0
            ):  # the batch axis moves: only for unbind(0) / [i] (q, k, v = qkv.permute(2, 0, ...))
                moved[n.name] = (n.args[0], order)
                tm_ok["v"] = False
                return True
            if order == list(range(len(order))):
                alias[n.name] = src(n.args[0])
            else:
                add(n, "permute", [src(n.args[0])], {"order": order})
            tm_ok["v"] = False
        elif f in ("transpose", "swapaxes"):
            pair = {axis(n.args[0], _arg(n, 1, "dim0")), axis(n.args[0], _arg(n, 2, "dim1"))}
            tm_in = n.args[0].name in tmajor
            if pair == {0, 1}:  # batch first <-> time-major: the card's tensor stays batch first
                tm_ok["v"] = True
                alias[n.name] = src(n.args[0])
                tm_ok["v"] = False
                if not tm_in:
                    tmajor.add(n.name)
                return True
            if tm_in:
                raise ImportUnsupported(
                    f"{n.name}: a transpose of a time-major tensor other than back to batch first"
                )
            a_, b_ = sorted(pair)
            add(n, "transpose", [src(n.args[0])], {"a": a_, "b": b_})
        elif f == "unsqueeze":
            add(n, "unsqueeze", [src(n.args[0])], {"axis": axis(n, _arg(n, 1, "dim"))})
        elif f == "squeeze":
            d = _arg(n, 1, "dim")
            if d is None or isinstance(d, tuple | list):
                add(n, "reshape", [src(n.args[0])], {"shape": list(v.shape[1:])})
            else:
                d = axis(n.args[0], d)
                if shape(n.args[0])[d] == 1:
                    add(n, "squeeze", [src(n.args[0])], {"axis": d})
                else:
                    alias[n.name] = src(n.args[0])
        else:
            return False
        return True

    def _reduce_ops(self, n, f, v, tens) -> bool:
        add = self.add
        axis = self.axis
        lead = self.lead
        src = self.src
        if f in ("norm", "vector_norm", "linalg_vector_norm") and _arg(
            n, 1, "p" if f == "norm" else "ord", 2
        ) in (
            2,
            2.0,
            "fro",
        ):
            d = _arg(n, 2, "dim")
            if d is None:
                raise ImportUnsupported(f"{n.name}: norm over every axis (batch included)")
            dl = [d] if isinstance(d, int) else list(d)
            add(n, "reduce", [src(n.args[0])], {"fn": "norm", "axes": [axis(n.args[0], a) for a in dl],
                                                "keepdim": bool(_arg(n, 3, "keepdim", False))})  # fmt: skip
        elif f in ("mean", "sum", "amax", "amin", "std", "var", "logsumexp"):
            d = _arg(n, 1, "dim")
            if d is None or isinstance(d, bool):  # x.std(False): the flag, no axis
                raise ImportUnsupported(f"{n.name}: {f} over every axis (batch included)")
            dl = [d] if isinstance(d, int) else list(d)
            args = {
                "fn": f,
                "axes": [1] if n.args[0].name in lead else [axis(n.args[0], a) for a in dl],
                "keepdim": bool(_arg(n, 3 if f in ("std", "var") else 2, "keepdim", False)),
            }
            if f in ("std", "var"):  # x.std(1, False): the third argument is `unbiased`
                corr = n.kwargs.get("correction", 0 if _arg(n, 2, "unbiased") is False else 1)
                if corr != int(corr):
                    raise ImportUnsupported(f"{n.name}: {f}(correction={corr}): a whole number")
                args["correction"] = int(corr)
            add(n, "reduce", [src(n.args[0])], args)
        elif f in (
            "adaptive_avg_pool1d",
            "adaptive_avg_pool2d",
            "adaptive_avg_pool3d",
            "adaptive_max_pool2d",
        ):
            size = _arg(n, 1, "output_size")
            add(n, "adaptive_pool", [src(n.args[0])], {"mode": "max" if "max" in f else "avg",
                                                        "size": list(size) if isinstance(size, tuple | list) else size})  # fmt: skip
        elif f in (
            "avg_pool2d",
            "max_pool2d",
            "avg_pool1d",
            "max_pool1d",
            "avg_pool3d",
            "max_pool3d",
        ):
            k = _arg(n, 1, "kernel_size")
            st = _arg(n, 2, "stride") or k
            args = {"mode": "max" if "max" in f else "avg", "k": k if isinstance(k, int) else list(k),
                    "s": st if isinstance(st, int) else list(st), "pad": _arg(n, 3, "padding", 0),
                    "ceil": bool(_arg(n, 5 if "max" in f else 4, "ceil_mode", False))}  # fmt: skip
            if "avg" in f:
                args["count_pad"] = bool(_arg(n, 5, "count_include_pad", True))
                if _arg(n, 6, "divisor_override") is not None:
                    args["divisor"] = int(_arg(n, 6, "divisor_override"))
            elif _arg(n, 4, "dilation", 1) != 1:
                dil = _arg(n, 4, "dilation")
                args["dilation"] = dil if isinstance(dil, int) else list(dil)
            add(n, "pooling", [src(n.args[0])], args)
        elif f in ("interpolate", "upsample"):
            size, sf = _arg(n, 1, "size"), _arg(n, 2, "scale_factor")
            args = {
                "mode": _arg(n, 3, "mode", "nearest"),
                "align_corners": _arg(n, 4, "align_corners"),
            }
            if _arg(n, 6, "antialias", False):
                raise ImportUnsupported(f"{n.name}: {f}(antialias=True) has no card equivalent")
            if size is not None or _arg(n, 5, "recompute_scale_factor"):
                args.update(size=list(v.shape[2:]), scale=None)
            else:
                args["scale"] = sf if not isinstance(sf, tuple | list) else list(sf)
            add(n, "upsample", [src(n.args[0])], args)
        elif f == "pad":
            add(n, "pad", [src(n.args[0])], {"pads": list(_arg(n, 1, "pad")), "mode": _arg(n, 2, "mode", "constant"),
                                             "value": float(_arg(n, 3, "value", 0.0) or 0.0)})  # fmt: skip
        elif f == "roll":
            sh, ds = _arg(n, 1, "shifts"), _arg(n, 2, "dims")
            if ds is None:
                raise ImportUnsupported(f"{n.name}: roll over every axis (batch included)")
            sh = list(sh) if isinstance(sh, tuple | list) else [sh]
            ds = list(ds) if isinstance(ds, tuple | list) else [ds]
            add(
                n,
                "roll",
                [src(n.args[0])],
                {"shifts": sh, "axes": [axis(n.args[0], d) for d in ds]},
            )
        elif f == "flip":
            ds = n.args[1:] or n.kwargs["dims"]  # flip([1, 2]), flip(1, 2), flip(1), flip(dims=1)
            ds = ds[0] if isinstance(ds, tuple | list) and isinstance(ds[0], tuple | list) else ds
            ds = [ds] if isinstance(ds, int) else ds
            add(n, "flip", [src(n.args[0])], {"axes": [axis(n.args[0], d) for d in ds]})
        elif f == "normalize":
            add(n, "normalize", [src(n.args[0])], {"p": float(_arg(n, 1, "p", 2.0)), "axis": axis(n.args[0], _arg(n, 2, "dim", 1)),
                                                   "eps": float(_arg(n, 3, "eps", 1e-12))})  # fmt: skip
        else:
            return False
        return True

    def _misc_ops(self, n, f, v, tens) -> bool:
        add = self.add
        axis = self.axis
        is_t = self.is_t
        params = self.params
        shape = self.shape
        src = self.src
        vals = self.vals
        x = self.x
        if f == "scaled_dot_product_attention":
            mask = _arg(n, 3, "attn_mask")
            ins = [src(a) for a in n.args[:3]] + ([src(mask)] if is_t(mask) else [])
            add(
                n,
                "attention",
                ins,
                {"causal": bool(_arg(n, 5, "is_causal", False)), "scale": n.kwargs.get("scale")},
            )
        elif f == "where" and len(n.args) == 3 and all(is_t(a) for a in n.args):
            add(n, "where", [src(a) for a in n.args])
        elif f in ("maximum", "minimum"):
            add(n, f, [src(a) for a in n.args[:2]])
        elif f in (
            "layer_norm",
            "rms_norm",
            "linear",
            "conv1d",
            "conv2d",
            "conv3d",
            "batch_norm",
            "group_norm",
        ):
            _functional_layer(n, f, add, src, shape, vals, params)
        elif f == "einsum":
            eq = n.args[0]
            ops_ = (
                n.args[1]
                if len(n.args) == 2 and isinstance(n.args[1], tuple | list)
                else n.args[1:]
            )
            add(n, "einsum", [src(a) for a in ops_], {"equation": eq})
        elif f == "patch_merging_pad":
            add(n, "patch_merge_pad", [src(n.args[0])])
        elif f in (
            "zeros",
            "ones",
            "full",
            "zeros_like",
            "ones_like",
            "full_like",
            "new_zeros",
            "new_ones",
        ):
            if v.dim() == 0 or v.shape[0] != x.shape[0]:
                raise ImportUnsupported(f"{n.name}: {f} without the batch axis first")
            fill = (
                1.0
                if "ones" in f
                else float(_arg(n, 1, "fill_value", 0.0))
                if f.startswith("full")
                else 0.0
            )
            if f == "full":
                fill = float(_arg(n, 1, "fill_value"))
            # a constant tensor as large as the batch: computed from the input's batch size, with
            # the input's dtype (float32 for integers)
            dt = x.dtype if x.is_floating_point() else torch.float32
            args = {"shape": list(v.shape[1:]), "value": fill}
            if v.dtype == dt:
                add(n, "fill", ["input"], args)
            else:
                filled = add(f"{n.name}_fill", "fill", ["input"], args)
                add(n, "cast", [filled], {"dtype": str(v.dtype).replace("torch.", "")})
        elif f == "addcmul":
            a, b, c = n.args[:3]
            val = float(n.kwargs.get("value", 1.0))
            m1 = add(f"{n.name}_mul", "mul", [src(b), src(c)])
            m2 = (
                add(f"{n.name}_scale", "scalar", [m1], {"fn": "mul", "value": val})
                if val != 1.0
                else m1
            )
            add(n, "add", [src(a), m2])
        elif f == "repeat_interleave":
            reps, d = _arg(n, 1, "repeats"), _arg(n, 2, "dim")
            if not isinstance(reps, int) or d is None:
                raise ImportUnsupported(
                    f"{n.name}: repeat_interleave with tensor repeats or without dim"
                )
            add(
                n,
                "repeat_interleave",
                [src(n.args[0])],
                {"repeats": reps, "axis": axis(n.args[0], d)},
            )
        elif f == "unfold" and n.op == "call_method":  # Tensor.unfold(dim, size, step)
            add(n, "unfold_axis", [src(n.args[0])], {"axis": axis(n.args[0], _arg(n, 1, "dimension")),
                                                     "size": int(_arg(n, 2, "size")), "step": int(_arg(n, 3, "step"))})  # fmt: skip
        elif f in ("unfold", "fold"):  # F.unfold / F.fold (im2col / col2im)

            def pair(q):
                return [int(t) for t in q] if isinstance(q, tuple | list) else int(q)

            ks = 1 if f == "unfold" else 2
            args = {"k": pair(_arg(n, ks, "kernel_size")), "dilation": pair(_arg(n, ks + 1, "dilation", 1)),
                    "pad": pair(_arg(n, ks + 2, "padding", 0)), "s": pair(_arg(n, ks + 3, "stride", 1))}  # fmt: skip
            if f == "fold":
                args = {"size": pair(_arg(n, 1, "output_size")), **args}
            add(n, "im2col" if f == "unfold" else "col2im", [src(n.args[0])], args)
        elif f == "cumsum":
            add(n, "cumsum", [src(n.args[0])], {"axis": axis(n.args[0], _arg(n, 1, "dim"))})
        elif f == "unflatten":  # (chunk / split / unbind give tuples: read through getitem)
            add(n, "unflatten", [src(n.args[0])], {"axis": axis(n.args[0], _arg(n, 1, "dim")),
                                                   "sizes": list(_arg(n, 2, "sizes"))})  # fmt: skip
        else:
            return False
        return True

    def _finish(self, classes):
        nodes, alias, out = self.nodes, self.alias, self.out
        head_ref = None
        if not nodes or out != nodes[-1]["id"]:
            if out in alias.values() or out == "input":
                raise ImportUnsupported("the model's output is not computed by a layer")
            # the output is an earlier node: read it last
            nodes.append({"id": "out", "module": "as_kind", "from": out, "args": {"to": "nd"}})
        head = False
        last = nodes[-1]
        if (
            classes
            and last["module"] == "linear"
            and last["args"].get("out") == classes
            and "bias" not in last["args"]
            and "share" not in last  # a head of its own would hold a second copy of the weights
        ):
            nodes.pop()
            if "from" in last and (not nodes or last["from"] != nodes[-1]["id"]):
                nodes.append(
                    {
                        "id": "pre_head",
                        "module": "as_kind",
                        "from": last["from"],
                        "args": {"to": "nd"},
                    }
                )
            head, head_ref = True, last.get("ref")
        return nodes, head, head_ref
