"""The library plan and its progress report (upgrade/v2.12.0.md, `doc/library-catalog.md`).

`PLAN` is the hand-kept source table: one row per candidate source or idea, with the repo (or the
paper), its licence, the module axis it adds and a status: `ported` (the ops exist), `planned` or
`rejected` (with the reason). `metrics()` joins it with the registry: ops per domain and kind, the
share the grammar reaches, how many licences are recorded. `problems()` is what the tests run on the
table; `library_md()` renders the generated page.

Rules the table enforces: a ported row names existing ops with a known licence and no op belongs to
two rows (de-duplication); a planned or rejected row says why; a source whose licence forbids
redistribution is `rejected` and its idea is rewritten from the paper (`repo` starts with `paper:`).
"""

from __future__ import annotations

import re
from typing import Any

from ..toolbox import crosscheck
from . import catalog, reach
from .core import OPS

STATUSES = ("ported", "planned", "rejected")
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
NO_LICENCE = "none stated (written from the paper)"


def _row(track, candidate, repo, licence, axis, status, ops=(), reason="", commit=""):
    return {"track": track, "candidate": candidate, "repo": repo, "licence": licence, "axis": axis,
            "status": status, "ops": list(ops), "reason": reason, "commit": commit}  # fmt: skip


INVERSE = "inverse problems and unrolling"
TENSOR = "tensor networks"
SEQUENCE = "efficient sequence layers"
TABULAR = "tabular"
HSI = "hsi super-resolution and fusion"
GRAPH = "graph neural networks"
HSI_CLS = "hsi classification"
OTHER = "other domains (to research)"

PLAN: list[dict[str, Any]] = [
    _row(
        INVERSE,
        "ISTA-Net proximal-gradient stage with an explicit blur + decimation operator",
        "paper: Zhang and Ghanem, ISTA-Net (CVPR 2018, arXiv:1706.07929)",
        "not applicable",
        "computation by an unrolled solver",
        "ported",
        ["sr_unfold_init", "sr_pg_stage", "sr_unfold_out"],
    ),
    _row(
        INVERSE,
        "DeepInverse DnCNN and DRUNet denoisers (models/dncnn.py, models/drunet.py)",
        "deepinv/deepinv",
        "BSD-3-Clause",
        "residual convolutional denoiser; multi-scale residual U-Net",
        "ported",
        ["dncnn_block", "drunet_body"],
        commit="4379445e88a8",
    ),
    _row(
        INVERSE,
        "NAFNet: U-Net of activation-free blocks (NAFNet_arch.py)",
        "megvii-research/NAFNet",
        "MIT",
        "gating instead of an activation; multi-scale U-Net",
        "ported",
        ["nafblock", "nafnet_body"],
        commit="2b4af71ebe09",
    ),
    _row(
        INVERSE,
        "DeepInverse: matrix-free physics operators (blur, CASSI, compressed sensing), unfolded architectures, other denoisers",
        "deepinv/deepinv",
        "BSD-3-Clause",
        "forward operators, unrolled solvers",
        "planned",
        reason="after the denoisers: the operators need a two-input state like the hybrid line",
        commit="4379445e88a8",
    ),
    _row(
        TENSOR,
        "CP convolution (Lebedev et al., ICLR 2015)",
        "paper: Lebedev et al., arXiv:1412.6553",
        "not applicable",
        "factorised convolution",
        "ported",
        ["cp_conv"],
    ),
    _row(
        TENSOR,
        "Low-rank spectral subspace (linear mixing model; HySure)",
        "paper: Bioucas-Dias et al., JSTARS 2012; Simoes et al., TGRS 2015",
        "not applicable",
        "low-rank structure of spectra",
        "ported",
        ["spectral_subspace"],
    ),
    _row(
        TENSOR,
        "TensorLy-Torch: TT convolution, tensor contraction layer, tensor regression layer (CP / Tucker / TT)",
        "tensorly/tensorly-torch",
        "BSD-3-Clause",
        "factorised layers",
        "ported",
        ["tt_conv", "tcl", "tensor_regression"],
        commit="25c915d55447",
    ),
    _row(
        TENSOR,
        "TensorLy-Torch: Tucker convolution, factorised linear layers and embeddings, tensor dropout",
        "tensorly/tensorly-torch",
        "BSD-3-Clause",
        "factorised layers",
        "planned",
        reason="track 3 remainder: not ported yet (the CP convolution is cp_conv; Tucker conv and tensor dropout open)",
        commit="25c915d55447",
    ),
    _row(
        TENSOR,
        "tntorch: tensor-train tensors with cross-approximation (arXiv:2206.11128)",
        "tensor-train/tntorch",
        "to check",
        "tensor-train layers",
        "planned",
        reason="not cloned yet: licence and code unread; needs a clone",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: GLA, retention, HGRN2, linear attention (recurrent references)",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "ported",
        ["gla_block", "retention_block", "hgrn2_block", "linear_attn_block"],
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: GSA and ReBased",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "ported",
        ["gsa_block", "rebased_block"],
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: Based (Taylor feature map), RWKV6",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "rejected",
        reason="rejected for RWKV6: RWKV-7 (rwkv7_block) exists, the fla layer carries its author's warning of a possible deviation from BlinkDL's code and no official code is in refcode; Based is the same family as ReBased (rebased_block) with a fixed feature map, not ported",
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: DeltaNet (delta_net.py)",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "rejected",
        reason="the ungated delta rule is gated_deltanet_block with the gate fixed to 1; no gate option is added to the existing op",
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: SimpleGLA (simple_gla.py)",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "rejected",
        reason="scalar decay per head: covered by mamba2_block and gla_block",
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: HGRN (hgrn.py)",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "rejected",
        reason="superseded by HGRN2 (hgrn2_block)",
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: Mamba, Mamba2, Mamba3 layers",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "rejected",
        reason="the fla layers wrap mamba_ssm (no pure-PyTorch code of fla); mamba_block, mamba2_block and mamba3_block exist from state-spaces/mamba",
        commit="e84f38985618",
    ),
    _row(
        SEQUENCE,
        "flash-linear-attention: newer and sparse designs (MoM, NSA, MoBA, PaTH, comba, GDN2, titans, ttt, ...)",
        "fla-org/flash-linear-attention",
        "MIT",
        "linear-time token mixing",
        "planned",
        reason="after the first batch: each needs a rule reading; Triton-only kernels are skipped",
        commit="e84f38985618",
    ),
    _row(
        TABULAR,
        "TabM: BatchEnsemble backbone, TabM-mini and TabM-packed (tabm.py)",
        "yandex-research/tabm",
        "Apache-2.0",
        "parameter-efficient ensembles",
        "ported",
        ["tabm", "tabm_mini", "tabm_packed"],
        commit="b53fd7cf2d9b",
    ),
    _row(
        TABULAR,
        "TabM numerical embeddings: piecewise-linear (rtdl_num_embeddings)",
        "yandex-research/rtdl-num-embeddings",
        "to check",
        "numerical embeddings",
        "planned",
        reason="the PLR(lite) periodic embedding exists (plr_embed); the piecewise-linear one needs quantile bins from the training data, which the zoo ops do not receive; not cloned, licence unread",
    ),
    _row(
        TABULAR,
        "TabPFN-style in-context blocks (no pretrained weights)",
        "paper: Hollmann et al., TabPFN (ICLR 2023, Nature 2025)",
        "not applicable",
        "in-context learning over rows and columns",
        "rejected",
        reason="no reference code was read, so a port could not claim fidelity; and the in-context rule needs the labelled training rows as a support set at inference, while every zoo op maps one row to one output; without pretrained weights a module of this shape is a plain two-way transformer over cells, already covered by ft_transformer and the attention ops",
    ),
    _row(
        HSI,
        "SwinIR residual Swin transformer block (RSTB)",
        "JingyunLiang/SwinIR",
        "Apache-2.0",
        "shifted-window attention",
        "ported",
        ["swinir_rstb"],
        commit="6545850fbf8d",
    ),
    _row(
        HSI,
        "MST++ spectral-wise multi-head self-attention block (MSAB)",
        "caiyuanhao1998/MST-plus-plus",
        "MIT",
        "attention across channels (bands)",
        "ported",
        ["spectral_msab"],
        commit="fd96df0ad0ad",
    ),
    _row(
        HSI,
        "HSI-MSI fusion blocks: concatenation, gated multimodal unit, cross-attention, response injection",
        "paper: Arevalo et al. 2017 (arXiv:1702.01992); Zamir et al., Restormer (arXiv:2111.09881); Yokoya et al. 2012; Simoes et al. 2015",
        "not applicable",
        "multimodal fusion",
        "ported",
        ["fuse_concat", "fuse_gated", "fuse_cross_attn", "fuse_inject", "fusion_out"],
    ),
    _row(
        HSI,
        "CST: cross-window spatial attention, spectral attention and feed-forward (CSMA, Cstage)",
        "Tomchenshi/CST",
        "MIT",
        "spectral-spatial attention",
        "ported",
        ["cst_block", "cst_stage"],
        commit="23974f8a517b",
    ),
    _row(
        HSI,
        "HSSDCT: factorized spatial-spectral correlation for HSI-MSI fusion (arXiv:2602.00490)",
        "jemmyleee/HSSDCT",
        NO_LICENCE,
        "dual-domain attention",
        "rejected",
        reason="no licence file, so no copied code; the paper alone does not specify the module (tensor layout of eq. 3-4, the spatial compression, the SSFE split, channels, depths, window sizes per layer), so a rewrite could not claim to be HSSDCT",
        commit="041ee5cb7cd3",
    ),
    _row(
        HSI,
        "CDDFuse detail encoder: invertible affine-coupling block (eq. 4)",
        "paper: Zhao et al., CDDFuse (CVPR 2023, arXiv:2211.14461)",
        "not applicable",
        "invertible detail encoder",
        "ported",
        ["inn_coupling_block"],
    ),
    _row(
        HSI,
        "CDDFuse Restormer and Lite Transformer blocks, decoder",
        "Zhaozixiang1228/MMIF-CDDFuse",
        NO_LICENCE,
        "correlation-driven dual-branch fusion",
        "rejected",
        reason="no licence file; the paper defines these blocks only by citation (Restormer, Lite Transformer), so there is nothing to port from it; channel attention and window attention blocks already exist in the zoo",
    ),
    _row(
        HSI,
        "MCNet (fusion)",
        "paper: MCNet (not identified; repository without a licence file)",
        NO_LICENCE,
        "to check",
        "planned",
        reason="the paper behind the repository is not identified (no title, no link in the clone); needs a URL; paper-only rewrite, no copied code",
    ),
    _row(
        HSI,
        "FusionMamba: two-input Mamba block (arXiv:2404.07932)",
        "PSRben/FusionMamba",
        NO_LICENCE,
        "state-space fusion",
        "rejected",
        reason="cloned at 6bd5cbd2c65b, no licence file, so paper-only; the paper gives the selective-scan equations but the wiring of the second input, the kernel sizes, the expansion factor and the per-stage widths are only in figures or code, so a rewrite could not claim to be FusionMamba",
        commit="6bd5cbd2c65b",
    ),
    _row(
        HSI,
        "LE-Mamba: local-enhanced vision Mamba and state sharing (arXiv:2404.09293)",
        "294coder/Efficient-MIF",
        NO_LICENCE,
        "state-space fusion",
        "rejected",
        reason="cloned at 134434abbabc, no licence file, so paper-only; the state sharing threads the SSM hidden state from block to block and from encoder to decoder, which the one-tensor-in, one-tensor-out zoo ops cannot carry; the window size, widths and depths are not in the paper text",
        commit="134434abbabc",
    ),
    _row(
        HSI,
        "EFGN: efficient feedback gate network (arXiv:2506.17361)",
        "X-F-Wang/EFGN",
        NO_LICENCE,
        "efficient group-based blocks",
        "rejected",
        reason="cloned at c98185b15a68, no licence file, so paper-only; the paper does not give the group count, widths, dilation schedule, channel-attention type or upsamplers, and the feedback gate is not defined beyond its figure",
        commit="c98185b15a68",
    ),
    _row(
        HSI,
        "DSTrans: dual-stream transformer (WACV 2023)",
        "yudadabing/Dual-Stream-Transformer-for-Hyperspectral-Image-Restoration",
        NO_LICENCE,
        "dual-stream attention",
        "planned",
        reason="cloned at 5b6fcc54e5cd, no licence file, so paper-only; the paper could not be read here (the CVF server refused the fetch): needs an author- or arXiv-hosted copy or its text",
        commit="5b6fcc54e5cd",
    ),
    _row(
        HSI_CLS,
        "VMamba: SS2D cross-scan selective scan and the VSS block (NeurIPS 2024, arXiv:2401.10166)",
        "MzeroMiko/VMamba",
        "MIT",
        "spatial mixing of a map by a four-path state-space scan",
        "ported",
        ["vss_block"],
        commit="2ed52ead062a",
    ),
    _row(
        HSI_CLS,
        "VMamba Triton cross-scan/merge and the fused oflex/core selective-scan kernels (forward types v2, v3, m0)",
        "MzeroMiko/VMamba",
        "MIT",
        "fused kernels",
        "rejected",
        reason="CUDA/Triton only; the same cross-scan is written with transpose and flip in vss_block and checked against the repository's v0 path (scripts/verify_hsicls.py)",
        commit="2ed52ead062a",
    ),
    _row(
        HSI_CLS,
        "Vision Mamba: bidirectional Mamba block (ICML 2024, arXiv:2401.09417)",
        "hustvl/Vim",
        "Apache-2.0",
        "non-causal sequence mixing by a bidirectional state-space model",
        "ported",
        ["vim_block"],
        commit="dd0358a",
    ),
    _row(
        HSI_CLS,
        "SpectralFormer: group-wise spectral embedding and cross-layer adaptive fusion (TGRS 2022, arXiv:2107.02988)",
        "danfenghong/IEEE_TGRS_SpectralFormer",
        NO_LICENCE,
        "spectral locality in the token; a learned skip across blocks",
        "ported",
        ["gse_embed", "caf_encoder"],
        commit="fd08eb5",
    ),
    _row(
        HSI_CLS,
        "Sparse mixture-of-experts feed-forward layer: noisy top-k gating with importance and load losses (Shazeer 2017), Switch router and loss N * sum f_i P_i (Fedus 2021)",
        "paper: Shazeer et al. 2017 (arXiv:1701.06538), Fedus et al. 2021 (arXiv:2101.03961)",
        "not applicable",
        "per-token conditional computation with a balancing loss that reaches the trainer (ZooNet.balance_loss)",
        "ported",
        ["moe_ffn"],
    ),
    _row(
        GRAPH,
        "PyG filters and message passing, batch 1: ChebConv, TAGConv, ARMAConv, GraphConv, ResGatedGraphConv, TransformerConv, GatedGraphConv, SSGConv, AGNNConv, LEConv",
        "pyg-team/pytorch_geometric",
        "MIT",
        "message-passing layers on a dense adjacency",
        "ported",
        [
            "cheb_conv",
            "tag_conv",
            "arma_conv",
            "graph_conv",
            "res_gated_graph_conv",
            "transformer_conv",
            "gated_graph_conv",
            "ssg_conv",
            "agnn_conv",
            "le_conv",
        ],
        commit="d1f2f8642387",
    ),
    _row(
        GRAPH,
        "PyG layers the zoo already has: GCNConv, GATConv, GATv2Conv, SAGEConv, GINConv, SGConv, APPNP, GCN2Conv",
        "pyg-team/pytorch_geometric",
        "MIT",
        "message-passing layers on a dense adjacency",
        "rejected",
        reason="covered by gcn, gat, gatv2, sage, gin, sgc, appnp and gcnii (ops_graph.py, ops_more.py), the last four already compared with PyG in scripts/verify_more.py",
        commit="d1f2f8642387",
    ),
    _row(
        GRAPH,
        "PyG layers that need edge features, node types, point coordinates or sparse-only machinery: NNConv, GINEConv, RGCNConv, RGATConv, HGTConv, HANConv, PointNetConv, XConv, SplineConv, HypergraphConv",
        "pyg-team/pytorch_geometric",
        "MIT",
        "message-passing layers on a dense adjacency",
        "rejected",
        reason="the zoo's graph kind is one dense (N, F + N) sample with a scalar edge weight: it carries no edge attributes, node or edge types, positions or hyperedges, so these layers would lose the input that defines them",
        commit="d1f2f8642387",
    ),
    _row(
        GRAPH,
        "PyG layers batch 2: ClusterGCNConv, FAConv, MFConv, GeneralConv, GENConv, FiLMConv, MixHopConv, DNAConv, EGConv, AntiSymmetricConv, CGConv, PNAConv",
        "pyg-team/pytorch_geometric",
        "MIT",
        "message-passing layers on a dense adjacency",
        "planned",
        reason="not read yet, stopped by decision (the zoo expansion is paused while the lab framework is built): candidates that may fit the dense kind without edge features (CGConv and PNAConv take edge features only optionally; PNAConv also needs a degree histogram); each is ported only with a same-weights comparison against the PyG layer, as in batch 1 (scripts/verify_pyg.py)",
        commit="d1f2f8642387",
    ),
    _row(
        OTHER,
        "Audio blocks (torchaudio, SpeechBrain), video, point sets, forecasting (tsai, neuralforecast), KAN, neural ODE",
        "paper: see upgrade/v2.12.0.md",
        "to check",
        "domain blocks",
        "planned",
        reason="to research: repos not cloned yet",
    ),
]


def problems(plan: list[dict[str, Any]]) -> list[str]:
    """What is wrong with a plan table; [] when it is valid."""
    found: list[str] = []
    owner: dict[str, str] = {}
    for r in plan:
        who = r.get("candidate") or "<unnamed row>"
        for k in ("candidate", "axis", "licence", "repo", "track"):
            if not str(r.get(k, "")).strip():
                found.append(f"{who}: empty {k}")
        if r.get("status") not in STATUSES:
            found.append(f"{who}: status {r.get('status')!r} is not one of {STATUSES}")
        repo = str(r.get("repo", ""))
        if repo.strip() and not (repo.startswith("paper:") or _REPO.match(repo)):
            found.append(f"{who}: repo {repo!r} is neither owner/name nor `paper: ...`")
        ops = list(r.get("ops", []))
        if r.get("status") == "ported":
            if not ops:
                found.append(f"{who}: a ported row ports no op")
            if str(r.get("licence", "")).strip().lower() in ("to check", "unknown"):
                found.append(f"{who}: a ported row needs a known licence")
            for name in ops:
                if name not in OPS:
                    found.append(f"{who}: op {name} is not registered")
                if name in owner and owner[name] != who:
                    found.append(f"{name}: claimed by two rows ({owner[name]!r} and {who!r})")
                owner.setdefault(name, who)
        else:
            if ops:
                found.append(f"{who}: only a ported row lists ops")
            if not str(r.get("reason", "")).strip():
                found.append(f"{who}: a {r.get('status')} row needs a reason")
    return found


# Ops that compute the same thing under two names (found by the v2.12.0 audit, which compared them
# number by number in `tests/test_library_catalog.py`). No name is removed: a spec saved by an
# earlier version may use either, so the decision is "kept both" and the general form is named.
DUPLICATES: list[dict[str, Any]] = [
    {"ops": ["maxpool", "pooling"], "same": "pooling(mode=max)", "keep": "maxpool",
     "decision": "kept both: `maxpool` is the card form (k, s, pad, ceil), `pooling` is the general form"},
    {"ops": ["avgpool", "pooling"], "same": "pooling(mode=avg)", "keep": "avgpool",
     "decision": "kept both, as above"},
    {"ops": ["pool", "pooling"], "same": "pooling with s = k", "keep": "pool",
     "decision": "kept both: `pool` is the search op (tag adapt), `pooling` the primitive"},
    {"ops": ["gap", "adaptive_pool", "flatten"], "same": "adaptive_pool(size=1) then flatten",
     "keep": "gap", "decision": "kept both: `gap` is the search op, `adaptive_pool` the primitive"},
    {"ops": ["up_bilinear", "upsample"], "same": "upsample(mode=bilinear / linear / trilinear)",
     "keep": "up_bilinear", "decision": "kept both: `up_bilinear` picks the mode from the kind"},
    {"ops": ["flatten", "flatten_axes"], "same": "flatten_axes(start=1, end=-1)", "keep": "flatten",
     "decision": "kept both: `flatten` is the search op (out kind `vec`), `flatten_axes` the primitive"},
    {"ops": ["linear_act", "linear", "activation"], "same": "linear then activation",
     "keep": "linear_act", "decision": "kept both: one search op against two primitives"},
]  # fmt: skip


def metrics() -> dict[str, Any]:
    """Library-level numbers from the registry: ops per domain and kind, reach, licences."""
    rows = catalog.entries()
    per_domain: dict[str, int] = {}
    per_kind: dict[str, int] = {}
    for e in rows:
        for d in e["domains"]:
            per_domain[d] = per_domain.get(d, 0) + 1
        for k in e["kin"]:
            per_kind[k] = per_kind.get(k, 0) + 1
    unrecorded = sum(1 for e in rows if e["licence"] in (None, catalog.UNRECORDED_LICENCE))
    unreachable = len(reach.unreachable_ops())
    status: dict[str, int] = {}
    for rec in crosscheck.load().values():
        status[rec["status"]] = status.get(rec["status"], 0) + 1
    return {
        "crosscheck": dict(sorted(status.items())),
        "ops": len(rows),
        "per_domain": dict(sorted(per_domain.items())),
        "per_kind": dict(sorted(per_kind.items())),
        "unreachable": unreachable,
        "reachable_share": 1 - unreachable / len(rows),
        "with_licence": len(rows) - unrecorded,
        "unrecorded_licence": unrecorded,
    }


# Does a track help a design? Only what was measured, against the families DLNet had, with the place
# of the full table. "not measured" is an answer; a row without a number is not evidence.
EVIDENCE: dict[str, str] = {
    "inverse problems and unrolling": (
        "learned ISTA beats ISTA and FISTA with the same number of steps by 3 to 6 dB on one synthetic "
        "sparse problem (agent.md, M8); the ported denoisers and stages: not measured in a design"
    ),
    "tensor networks": (
        "fewer parameters at the same accuracy: a TT or TR ResMLP keeps the accuracy of the dense one on "
        "digits (0.977 and 0.976 against 0.976) with 81% fewer parameters (agent.md, M7); the ported convolution, "
        "contraction and regression layers: not measured"
    ),
    "efficient sequence layers": (
        "no gain: xLSTM and Gated DeltaNet are on par with the TCN on two synthetic series and much slower "
        "(agent.md 9.9)"
    ),
    "tabular": (
        "TabM and RealMLP against MLP and ResMLP on three small tables: inside the seed noise, except PLR "
        "embeddings on wine (1.000 against 0.957, 3 seeds; agent.md 9.7 and 9.9)"
    ),
    "hsi super-resolution and fusion": "not measured block by block",
    "hsi classification": (
        "no gain: 9 families on Indian Pines, KSC and Botswana, block split, 3 seeds; no new family beats "
        "resnet2d, three are clearly worse (doc/algorithms.md section 8)"
    ),
    "graph neural networks": "not measured on real data",
    "other domains (to research)": "nothing ported yet",
}


def _plan_rows() -> dict[str, str]:
    return {o: r["axis"] for r in PLAN if r["status"] == "ported" for o in r["ops"]}


def library_md() -> str:
    """The body of doc/library-catalog.md."""
    from .. import __version__

    m = metrics()
    rows = catalog.entries()
    out = [
        f"# Library catalog (DLNet {__version__})",
        "",
        (
            f"{m['ops']} ops in the registry. This page is the plan and the progress report of the "
            "module library (upgrade/v2.12.0.md); the per-op table (source, licence, kinds, domains) "
            "is [zoo.md](zoo.md), the sources and cross-checks are in "
            "[THIRD_PARTY.md](../THIRD_PARTY.md). Rows and statuses come from "
            "`dlnet/zoo/library.py` (`PLAN`), the numbers from the registry."
        ),
        "",
        "## Library metrics",
        "",
        (
            f"- ops: {m['ops']}; reachable by the grammar, a preset or a family: "
            f"{m['reachable_share']:.1%} ({m['unreachable']} outside the grammar, listed in "
            "`dlnet/zoo/reach.py`)"
        ),
        f"- licence recorded: {m['with_licence']}; not recorded yet: {m['unrecorded_licence']}",
        '- status of the ops against their original (`THIRD_PARTY.md`, "Audit results" and "Torch '
        'wrappers"): ' + ", ".join(f"{n} {k}" for k, n in m["crosscheck"].items()),
        "",
        "| domain | ops |",
        "|---|---|",
        *[f"| {d} | {n} |" for d, n in m["per_domain"].items()],
        "",
        "| input kind | ops |",
        "|---|---|",
        *[f"| {k} | {n} |" for k, n in m["per_kind"].items()],
        "",
        "An op can serve several domains and kinds, so the columns do not add up to the number of ops.",
        "",
        "## Sources and status by track",
    ]
    out += [
        "",
        "Does a track help a design? What was measured against the families DLNet had, in one table:",
        "",
        "| track | ops added | candidates rejected | measured in a design |",
        "|---|---|---|---|",
    ]
    tracks = list(dict.fromkeys(r["track"] for r in PLAN))
    for track in tracks:
        mine = [r for r in PLAN if r["track"] == track]
        ops = sum(len(r["ops"]) for r in mine if r["status"] == "ported")
        rejected = sum(1 for r in mine if r["status"] == "rejected")
        out.append(f"| {track} | {ops} | {rejected} | {EVIDENCE[track]} |")
    for track in tracks:
        out += [
            "",
            f"### {track}",
            "",
            "| candidate | source | licence | axis | status | ops / reason | commit |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in (x for x in PLAN if x["track"] == track):
            what = ", ".join(f"`{o}`" for o in r["ops"]) if r["status"] == "ported" else r["reason"]
            out.append(f"| {r['candidate']} | {r['repo']} | {r['licence']} | {r['axis']} | "
                       f"{r['status']} | {what} | {r['commit'] or '-'} |")  # fmt: skip
    out += ["", "## Every op", "",
            ("`status` is the cross-check status (`cross-checked` has a number in THIRD_PARTY.md; "
            "`wraps torch` is compared with the torch call; `read against the paper` names the "
            "equations; `compared, no number recorded` and `not cross-checked` are what is still open). "
            "`axis` is the module axis of the library row that added the op, `-` for the older ops."),
            "", "| op | source | licence | status | axis |", "|---|---|---|---|---|"]  # fmt: skip
    rows_by_op = _plan_rows()
    for e in rows:
        st = crosscheck.status_of(e["op"])["status"]
        axis = rows_by_op.get(e["op"], "-")
        out.append(f"| `{e['op']}` | {e['source'][:90].replace('|', '/')} | {e['licence']} | {st} | {axis} |")  # fmt: skip
    out += ["", "## Ops that compute the same thing", "",
            "| ops | same as | decision |", "|---|---|---|"]  # fmt: skip
    out += [f"| {', '.join(f'`{o}`' for o in d['ops'])} | {d['same']} | {d['decision']} |"
            for d in DUPLICATES]  # fmt: skip
    counts = {s: sum(1 for r in PLAN if r["status"] == s) for s in STATUSES}
    out += ["", "## Progress", "",
            ", ".join(f"{n} {s}" for s, n in counts.items()) + " rows."]  # fmt: skip
    return "\n".join(out) + "\n"
