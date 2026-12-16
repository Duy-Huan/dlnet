"""Numerical equivalence of the PyG layers on a dense adjacency (dlnet/zoo/ops_pyg.py) with PyG itself.

Run on GitHub Actions (job `verify-pyg`) with torch_geometric 2.6.1 installed from PyPI (MIT):

    python scripts/verify_pyg.py

Each PyG layer is built, its weights perturbed and copied by name into the DLNet layer (strict: every
parameter must map), and both run on random symmetric graphs (PyG on the edge list, DLNet on the
dense adjacency), with edge weights where the PyG layer takes them and with isolated nodes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from verify_domain import _edge_index, _graph, copy, perturb, report

from dlnet.zoo import ops_pyg as op

N = 9


def _weighted(seed, f):
    x, a = _graph(N, f, 0.4, seed)
    g = torch.Generator().manual_seed(seed + 100)
    w = (0.5 + torch.rand(N, N, generator=g)).triu(1)
    a = a * (w + w.T)
    a[N - 1] = 0  # an isolated node
    a[:, N - 1] = 0
    return x, a


def _dense(x, a):
    return torch.cat([x, a], -1)[None]


def _edges(a):
    ei = _edge_index(a)
    return ei, a[ei[1], ei[0]]


def _case(name, ref, mine, x, a, weighted=False, drop=()):
    ref.eval()
    mine.eval()
    perturb(ref)
    if drop:  # PyG allocates parameters that a one-layer ARMAConv never reads
        sd = {k: v for k, v in ref.state_dict().items() if k not in drop}
        mine.load_state_dict(sd)
    else:
        copy(ref, mine)
    ei, w = _edges(a)
    r = ref(x, ei, w) if weighted else ref(x, ei)
    o = mine(_dense(x, a))[0, :, : r.shape[-1]]
    return report(name, r, o, tol=1e-4)


def check_pyg():
    from torch_geometric.nn import (
        AGNNConv,
        ARMAConv,
        ChebConv,
        GatedGraphConv,
        GraphConv,
        LEConv,
        ResGatedGraphConv,
        SSGConv,
        TAGConv,
        TransformerConv,
    )  # fmt: skip

    ok = True
    torch.manual_seed(0)
    for f, o, k, seed in ((5, 8, 1, 0), (6, 4, 3, 1), (4, 6, 4, 2)):
        x, a = _weighted(seed, f)
        # ChebConv's Laplacian takes the edge weights (sym normalisation, lambda_max = 2)
        ok &= _case(f"ChebConv F={f} out={o} K={k}", ChebConv(f, o, k), op.ChebConv(N, f, o, k),
                    x, a, True)  # fmt: skip
        ok &= _case(f"TAGConv F={f} out={o} K={k}", TAGConv(f, o, k), op.TAGConv(N, f, o, k),
                    x, a, True)  # fmt: skip
    for f, o, s, t, shared, seed in (
        (5, 8, 2, 3, False, 3),
        (6, 4, 1, 1, False, 4),
        (4, 6, 3, 3, True, 5),
    ):
        x, a = _weighted(seed, f)
        ok &= _case(f"ARMAConv F={f} out={o} stacks={s} layers={t} shared={shared}",
                    ARMAConv(f, o, s, t, shared_weights=shared),
                    op.ARMAConv(N, f, o, s, t, shared), x, a, True,
                    drop=() if t > 1 else ("weight",))  # fmt: skip
    for f, o, seed in ((5, 8, 6), (3, 5, 7)):
        x, a = _weighted(seed, f)
        ok &= _case(f"GraphConv F={f} out={o}", GraphConv(f, o), op.GraphConv(N, f, o), x, a, True)
        ok &= _case(f"LEConv F={f} out={o}", LEConv(f, o), op.LEConv(N, f, o), x, a, True)
        ok &= _case(f"ResGatedGraphConv F={f} out={o}", ResGatedGraphConv(f, o),
                    op.ResGatedGraphConv(N, f, o), x, a)  # fmt: skip
    for f, o, heads, concat, beta, seed in (
        (5, 8, 2, True, False, 8), (6, 6, 3, True, True, 9), (4, 5, 2, False, False, 10),
        (4, 5, 1, False, True, 11),
    ):  # fmt: skip
        x, a = _weighted(seed, f)
        c = o // heads if concat else o
        ok &= _case(f"TransformerConv F={f} heads={heads} C={c} concat={concat} beta={beta}",
                    TransformerConv(f, c, heads, concat, beta), op.TransformerConv(N, f, o, heads, concat, beta),
                    x, a)  # fmt: skip
    for f, o, layers, seed in ((4, 4, 1, 12), (3, 6, 3, 13)):
        x, a = _weighted(seed, f)
        ref = GatedGraphConv(o, layers)
        ok &= _case(
            f"GatedGraphConv F={f} out={o} layers={layers}",
            ref,
            op.GatedGraphConv(N, f, o, layers),
            x,
            a,
            True,
        )
    for f, o, alpha, k, seed in ((5, 8, 0.1, 2, 14), (6, 4, 0.3, 3, 15), (4, 4, 0.05, 1, 16)):
        x, a = _weighted(seed, f)
        ok &= _case(f"SSGConv F={f} out={o} alpha={alpha} K={k}", SSGConv(f, o, alpha, k),
                    op.SSGConv(N, f, o, alpha, k), x, a, True)  # fmt: skip
    for f, seed in ((5, 17), (7, 18)):
        x, a = _weighted(seed, f)
        ok &= _case(f"AGNNConv F={f}", AGNNConv(requires_grad=True), op.AGNNConv(N), x, a)
    return ok


def main():
    with torch.no_grad():
        ok = check_pyg()
    print("ALL EQUIVALENT" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
