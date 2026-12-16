"""PyG layers on a dense adjacency (dlnet/zoo/ops_pyg.py): closed forms from the PyG definitions,
isolated nodes, weighted edges, refusals and gradients. The comparison with the real PyG layers
is `scripts/verify_pyg.py`."""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import catalog, ops_pyg

N, F, O = 7, 4, 5


def _graph(seed=0, weighted=False, isolate=True):
    g = torch.Generator().manual_seed(seed)
    a = (torch.rand(N, N, generator=g) < 0.45).float().triu(1)
    if weighted:
        a = a * (0.5 + torch.rand(N, N, generator=g))
    a = a + a.T
    if isolate:
        a[N - 1] = 0
        a[:, N - 1] = 0
    return torch.randn(2, N, F, generator=g), a.expand(2, N, N).contiguous()


def _run(m, h, a):
    out = m(torch.cat([h, a], -1))
    return out[..., :-N], out[..., -N:]


def _hat(a):
    d = a.sum(-1)
    d = torch.where(d > 0, d.clamp_min(1e-12).pow(-0.5), torch.zeros_like(d))
    return d.unsqueeze(-1) * a * d.unsqueeze(-2)


def test_sym_norm_keeps_isolated_nodes_at_zero_and_adds_unit_self_loops():
    _, a = _graph()
    plain = ops_pyg.sym_norm(a)
    assert torch.all(plain[:, N - 1] == 0) and torch.all(plain[..., N - 1] == 0)
    assert torch.allclose(plain, plain.transpose(-1, -2))
    looped = ops_pyg.sym_norm(a * 3 + torch.eye(N), self_loops=True)
    # an existing self loop is replaced by a unit one (PyG add_remaining_self_loops)
    assert torch.allclose(looped[0, N - 1, N - 1], torch.tensor(1.0))
    ref = a[0] * 3 + torch.eye(N)
    ref = ref * (1 - torch.eye(N)) + torch.eye(N)
    d = ref.sum(-1).pow(-0.5)
    assert torch.allclose(looped[0], d[:, None] * ref * d[None, :], atol=1e-6)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_cheb_conv_matches_the_chebyshev_recursion(k):
    h, a = _graph(1)
    m = ops_pyg.ChebConv(N, F, O, k).eval()
    torch.nn.init.normal_(m.bias)
    out, adj = _run(m, h, a)
    lap = -_hat(a)
    tx = [h]
    if k > 1:
        tx.append(lap @ h)
    for _ in range(2, k):
        tx.append(2 * (lap @ tx[-1]) - tx[-2])
    ref = sum(m.lins[i](t) for i, t in enumerate(tx)) + m.bias
    torch.testing.assert_close(out, ref)
    assert torch.equal(adj, a)


def test_cheb_conv_second_order_is_the_chebyshev_polynomial_of_the_laplacian():
    h, a = _graph(2)
    m = ops_pyg.ChebConv(N, F, F, 3).eval()
    for lin in m.lins:
        torch.nn.init.eye_(lin.weight)
    out, _ = _run(m, h, a)
    lap = -_hat(a)
    t2 = 2 * lap @ lap - torch.eye(N)  # T_2(x) = 2x^2 - 1
    torch.testing.assert_close(out, h + lap @ h + t2 @ h)


@pytest.mark.parametrize("k", [1, 3])
def test_tag_conv_is_a_sum_of_powers_of_the_normalised_adjacency(k):
    h, a = _graph(3, weighted=True)
    m = ops_pyg.TAGConv(N, F, O, k).eval()
    out, _ = _run(m, h, a)
    ah, ref, x = _hat(a), m.bias.expand(2, N, O), h
    for lin in m.lins:
        ref = ref + lin(x)
        x = ah @ x
    torch.testing.assert_close(out, ref)
    assert len(m.lins) == k + 1


@pytest.mark.parametrize(
    ("stacks", "layers", "shared"), [(1, 1, False), (2, 3, False), (3, 3, True)]
)
def test_arma_conv_averages_the_stacks(stacks, layers, shared):
    h, a = _graph(4)
    m = ops_pyg.ARMAConv(N, F, O, stacks, layers, shared).eval()
    with torch.no_grad():
        m.bias.normal_()
    out, _ = _run(m, h, a)
    ah = _hat(a)
    stacks_out = []
    for s in range(stacks):
        x = h
        for t in range(layers):
            w = m.init_weight[s] if t == 0 else m.weight[0 if shared else t - 1][s]
            x = ah @ (x @ w) + h @ m.root_weight[0 if shared else t][s]
            x = torch.relu(x + m.bias[0 if shared else t][s])
        stacks_out.append(x)
    torch.testing.assert_close(out, torch.stack(stacks_out).mean(0))
    if layers == 1:
        assert m.weight is None  # PyG allocates it but never reads it
    else:
        assert m.weight.shape[0] == max(1, (1 if shared else layers) - 1)


def test_arma_conv_identity_activation_and_refusals():
    m = ops_pyg.ARMAConv(N, F, O, 1, 1, False, "identity")
    assert isinstance(m.act, torch.nn.Identity)
    for stacks, layers in ((0, 1), (1, 0)):
        with pytest.raises(ValueError, match="at least 1"):
            ops_pyg.ARMAConv(N, F, O, stacks, layers, False)


def test_graph_conv_sums_the_weighted_neighbours():
    h, a = _graph(5, weighted=True)
    m = ops_pyg.GraphConv(N, F, O).eval()
    out, _ = _run(m, h, a)
    ref = torch.stack(
        [
            torch.stack(
                [m.lin_rel(sum(a[b, i, j] * h[b, j] for j in range(N))) + m.lin_root(h[b, i])
                 for i in range(N)]
            )
            for b in range(2)
        ]
    )  # fmt: skip
    torch.testing.assert_close(out, ref)
    assert m.lin_root.bias is None


def test_res_gated_graph_conv_gates_every_edge_by_its_endpoints():
    h, a = _graph(6)
    m = ops_pyg.ResGatedGraphConv(N, F, O).eval()
    with torch.no_grad():
        m.bias.normal_()
    out, _ = _run(m, h, a)
    k, q, v = m.lin_key(h), m.lin_query(h), m.lin_value(h)
    ref = torch.zeros_like(out)
    for b in range(2):
        for i in range(N):
            acc = torch.zeros(O)
            for j in range(N):
                if a[b, i, j] > 0:
                    acc = acc + torch.sigmoid(k[b, i] + q[b, j]) * v[b, j]
            ref[b, i] = acc + m.lin_skip(h[b, i]) + m.bias
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize(
    ("concat", "beta"), [(True, False), (False, False), (True, True), (False, True)]
)
def test_transformer_conv_attends_over_neighbours_only(concat, beta):
    h, a = _graph(7)
    heads, o = 2, 6
    m = ops_pyg.TransformerConv(N, F, o, heads, concat, beta).eval()
    out, _ = _run(m, h, a)
    c = m.c
    q = m.lin_query(h).view(2, N, heads, c)
    k = m.lin_key(h).view(2, N, heads, c)
    v = m.lin_value(h).view(2, N, heads, c)
    ref = torch.zeros(2, N, heads, c)
    for b in range(2):
        for i in range(N):
            nb = [j for j in range(N) if a[b, i, j] > 0]
            if not nb:
                continue
            for hd in range(heads):
                s = torch.stack([q[b, i, hd] @ k[b, j, hd] for j in nb]) / c**0.5
                w = torch.softmax(s, 0)
                ref[b, i, hd] = sum(w[t] * v[b, j, hd] for t, j in enumerate(nb))
    ref = ref.reshape(2, N, -1) if concat else ref.mean(2)
    skip = m.lin_skip(h)
    if beta:
        g = torch.sigmoid(m.lin_beta(torch.cat([ref, skip, ref - skip], -1)))
        ref = g * skip + (1 - g) * ref
    else:
        ref = ref + skip
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert out.shape[-1] == (o if concat else c)
    if not beta:  # the isolated last node only keeps its skip connection
        torch.testing.assert_close(out[:, N - 1], skip[:, N - 1])


def test_transformer_conv_refuses_heads_that_do_not_divide_out():
    with pytest.raises(ValueError, match="divide"):
        ops_pyg.TransformerConv(N, F, 5, 2, True, False)
    ops_pyg.TransformerConv(N, F, 5, 2, False, False)  # heads average, so any width is fine


def test_gated_graph_conv_runs_a_gru_over_the_aggregated_messages():
    h, a = _graph(8, weighted=True)
    m = ops_pyg.GatedGraphConv(N, F, O, 3).eval()
    out, _ = _run(m, h, a)
    x = torch.nn.functional.pad(h, (0, O - F))
    for step in range(3):
        msg = a @ (x @ m.weight[step])
        x = m.rnn(msg.reshape(-1, O), x.reshape(-1, O)).view(2, N, O)
    torch.testing.assert_close(out, x)


def test_gated_graph_conv_refusals():
    with pytest.raises(ValueError, match="at least the input"):
        ops_pyg.GatedGraphConv(N, F, F - 1, 1)
    with pytest.raises(ValueError, match="at least 1"):
        ops_pyg.GatedGraphConv(N, F, F, 0)
    ops_pyg.GatedGraphConv(N, F, F, 1)


def test_ssg_conv_mixes_the_input_with_the_averaged_powers():
    h, a = _graph(9)
    m = ops_pyg.SSGConv(N, F, O, 0.2, 3).eval()
    out, _ = _run(m, h, a)
    ah = ops_pyg.sym_norm(a, self_loops=True)
    powers = [ah @ h, ah @ ah @ h, ah @ ah @ ah @ h]
    ref = m.lin(0.2 * h + 0.8 / 3 * sum(powers))
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="at least 1"):
        ops_pyg.SSGConv(N, F, O, 0.1, 0)


def test_agnn_conv_attends_by_cosine_over_neighbours_and_self():
    h, a = _graph(10)
    m = ops_pyg.AGNNConv(N).eval()
    with torch.no_grad():
        m.beta.fill_(1.7)
    out, _ = _run(m, h, a)
    assert out.shape[-1] == F
    ref = torch.zeros_like(h)
    for b in range(2):
        for i in range(N):
            nb = [j for j in range(N) if a[b, i, j] > 0 or j == i]
            cos = torch.stack(
                [1.7 * torch.nn.functional.cosine_similarity(h[b, i], h[b, j], dim=0) for j in nb]
            )
            w = torch.softmax(cos, 0)
            ref[b, i] = sum(w[t] * h[b, j] for t, j in enumerate(nb))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[:, N - 1], h[:, N - 1])  # an isolated node only sees itself


def test_le_conv_is_neighbour_minus_centre_plus_a_self_term():
    h, a = _graph(11, weighted=True)
    m = ops_pyg.LEConv(N, F, O).eval()
    out, _ = _run(m, h, a)
    ref = torch.zeros_like(out)
    for b in range(2):
        for i in range(N):
            acc = torch.zeros(O)
            for j in range(N):
                acc = acc + a[b, i, j] * (m.lin1(h[b, j]) - m.lin2(h[b, i]))
            ref[b, i] = acc + m.lin3(h[b, i])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    assert m.lin2.bias is None


def test_cheb_conv_refuses_zero_order():
    with pytest.raises(ValueError, match="at least 1"):
        ops_pyg.ChebConv(N, F, O, 0)


LAYERS = {
    "cheb_conv": (ops_pyg.ChebConv, ops_pyg.ChebConv(N, F, O, 3)),
    "tag_conv": (ops_pyg.TAGConv, ops_pyg.TAGConv(N, F, O, 2)),
    "arma_conv": (ops_pyg.ARMAConv, ops_pyg.ARMAConv(N, F, O, 2, 2, False)),
    "graph_conv": (ops_pyg.GraphConv, ops_pyg.GraphConv(N, F, O)),
    "res_gated_graph_conv": (ops_pyg.ResGatedGraphConv, ops_pyg.ResGatedGraphConv(N, F, O)),
    "transformer_conv": (ops_pyg.TransformerConv, ops_pyg.TransformerConv(N, F, O, 1, True, True)),
    "gated_graph_conv": (ops_pyg.GatedGraphConv, ops_pyg.GatedGraphConv(N, F, O, 2)),
    "ssg_conv": (ops_pyg.SSGConv, ops_pyg.SSGConv(N, F, O, 0.1, 2)),
    "agnn_conv": (ops_pyg.AGNNConv, ops_pyg.AGNNConv(N)),
    "le_conv": (ops_pyg.LEConv, ops_pyg.LEConv(N, F, O)),
}


@pytest.mark.parametrize("name", sorted(LAYERS))
def test_every_layer_backpropagates_and_keeps_the_adjacency(name):
    h, a = _graph(12)
    m = LAYERS[name][1].train()
    x = torch.cat([h, a], -1).requires_grad_()
    y = m(x)
    assert y.shape[:2] == (2, N) and torch.equal(y[..., -N:], a)
    assert torch.isfinite(y).all()
    y[..., :-N].square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize("name", sorted(LAYERS))
def test_every_layer_is_registered_with_a_source_and_builds_from_the_grammar(name):
    d = zoo.OPS[name]
    assert d.kin == ("graph",) and "pyg-team/pytorch_geometric" in d.source
    assert catalog.licence_of(d.source) == "MIT"
    built = d.build((8, 12), "graph", **d.defaults)
    assert isinstance(built, LAYERS[name][0])


def test_the_graph_probe_sees_isolated_and_empty_graphs():
    zeros = torch.zeros(2, 8, 12)
    for name in LAYERS:
        d = zoo.OPS[name]
        out = d.build((8, 12), "graph", **d.defaults)(zeros)
        assert torch.isfinite(out).all() and out.shape[-1] >= 8
