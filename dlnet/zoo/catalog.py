"""Module catalog: one entry per registered op with kinds, source, licence, tags and domains.

The registry (`core.OPS`) already holds the kinds, tags and `source` string of every op. This module
adds what the registry does not say: the licence of the source and the domains the op serves, and it
is the single place that `doc/zoo.md` is generated from. The licence table is hand-kept on purpose:
a licence is recorded only when `THIRD_PARTY.md` (or the project it names) states it, otherwise the
repo is listed under `UNRECORDED` so the gap is visible. A new op whose source is a repo that is in
neither table has no licence and fails `tests/test_zoo_catalog.py`: add the repo to one of them.
"""

from __future__ import annotations

import re

from .core import OPS, OpDef

ORIGINAL = "original (written from the paper or by DLNet)"
PYTORCH = "BSD-3-Clause (PyTorch)"

# Source prefix -> licence, as recorded in THIRD_PARTY.md.
LICENCES: dict[str, str] = {
    "rasbt/deeplearning-models": "MIT",
    "prescient-design/cortex": "Apache-2.0",
    "ylongqi/openrec": "Apache-2.0",
    "yamsgithub/modular_deep_learning": "none (no licence file)",
    "pytorch/vision": "BSD-3-Clause",
    "torchvision": "BSD-3-Clause",
    "state-spaces/mamba": "Apache-2.0",
    "MzeroMiko/VMamba": "MIT",
    "hustvl/Vim": "Apache-2.0",
    "huggingface/pytorch-image-models": "Apache-2.0",
    "timm": "Apache-2.0",
    "qubvel-org/segmentation_models_pytorch": "MIT",
    "Project-MONAI/MONAI": "Apache-2.0",
    "JingyunLiang/SwinIR": "Apache-2.0",
    "caiyuanhao1998/MST-plus-plus": "MIT",
    "megvii-research/NAFNet": "MIT",
    "Tomchenshi/CST": "MIT",
    "deepinv/deepinv": "BSD-3-Clause",
    "tensorly/tensorly-torch": "BSD-3-Clause",
    "fla-org/flash-linear-attention": "MIT",
    "yandex-research/tabm": "Apache-2.0",
    "torch_geometric": "MIT",
    "torch": PYTORCH,
}

# Licences read from the repositories on 2026-12-24 (GitHub licence API and the licence file itself);
# a repository without any licence file is "none": its code is read and run for the cross-check,
# never copied (each op is written from the paper and the structure of the original).
NONE = "none (no licence file in the repository)"
NVIDIA_NC = "NVIDIA Source Code License-NC (non-commercial)"
LICENCES.update({
    "Adamdad/kat": "MIT", "BGU-CS-VIL/WTConv": "MIT", "NVlabs/AFNO-transformer": "CC-BY-NC-SA-4.0",
    "NVlabs/GatedDeltaNet": NVIDIA_NC, "NVlabs/MambaVision": NVIDIA_NC, "NX-AI/xlstm": "Apache-2.0",
    "Visual-Attention-Network/SegNeXt": "Apache-2.0", "cfzd/FcaNet": "MIT",
    "cornell-zhang/Polynormer": "BSD-3-Clause", "dholzmueller/pytabkit": "Apache-2.0",
    "filipradenovic/cnnimageretrieval-pytorch": "MIT", "jiachenzhu/DyT": "MIT",
    "juho-lee/set_transformer": "MIT", "kwuking/TimeMixer": "Apache-2.0",
    "ma-xu/Rewrite-the-Stars": "Apache-2.0", "microsoft/unilm": "MIT",
    "mit-han-lab/efficientvit": "Apache-2.0", "naver-ai/rope-vit": "Apache-2.0",
    "pkumivision/FFC": "Apache-2.0", "qiuzh20/gated_attention": "MIT", "qitianwu/SGFormer": "MIT",
    "rampasek/GraphGPS": "MIT", "raoyongming/GFNet": "MIT", "reczoo/FuxiCTR": "Apache-2.0",
    "sanghyun-son/EDSR-PyTorch": "MIT", "thuml/Time-Series-Library": "MIT",
    "RockAilab/MambaHSI_Plus": NONE, "ZjjConan/SimAM": NONE, "jameslahm/lsnet": NONE,
    "li-yapeng/MambaHSI": NONE, "salmon1802/FCN": NONE, "junjun-jiang/SSPSR": NONE,
    "thuml/TimeXer": NONE, "yulunzhang/RCAN": NONE, "zgr6010/HSI_SSFTT": NONE,
    "zhangxc0105/FAHM": NONE,
    "zongyi-li/fourier_neural_operator": "MIT",
})  # fmt: skip
# Repos whose licence is not recorded: none any more. The set stays so that a new gap is visible.
UNRECORDED: frozenset[str] = frozenset()
UNRECORDED_LICENCE = "not recorded yet"

# Registry kind -> the domains it serves; modules add finer domains below.
KIND_DOMAINS = {
    "vec": ("tabular",),
    "seq": ("sequence",),
    "ser": ("time series",),
    "map": ("image",),
    "vol": ("volume",),
    "graph": ("graph",),
    "ids": ("recsys",),
    "nd": ("generic",),
}
MODULE_DOMAINS = {
    "ops_hsi": "hsi",
    "ops_hsicls": "hsi",
    "ops_text": "text",
    "ops_sr": "super-resolution",
    "ops_hsisr_transformer": "super-resolution",
    "ops_hsisr_tensor": "super-resolution",
    "ops_hsisr_hybrid": "super-resolution",
    "ops_hsisr_fusion": "super-resolution",
    "ops_hsisr_cst": "super-resolution",
    "ops_deepinv": "restoration",
    "ops_restoration": "restoration",
    "ops_diffusion": "diffusion",
    "ops_tensorly": "tensor networks",
    "ops_fla": "sequence",
    "ops_tabm": "tabular",
    "ops_freq": "frequency",
    "ops_graph": "graph",
    "ops_graph2": "graph",
    "ops_prim": "paper cards",
    "ops_prim_tensor": "paper cards",
    "ops_static": "paper cards",
}
TAG_DOMAINS = {"interaction": "recsys"}

_REPO = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_LIBRARY = re.compile(r"^(torch_geometric|torchvision|torch|timm)\b")


def source_key(source: str) -> str | None:
    """The repo or library the source string starts with, None for a paper or DLNet's own code."""
    lib = _LIBRARY.match(source)
    if lib:
        return lib.group(1)
    repo = _REPO.match(source)
    return repo.group(1) if repo else None


def licence_of(source: str) -> str | None:
    """SPDX-style licence of a source, `ORIGINAL` for the paper or DLNet, None when unknown."""
    key = source_key(source)
    if key is None:
        return ORIGINAL
    if key in LICENCES:
        return LICENCES[key]
    return UNRECORDED_LICENCE if key in UNRECORDED else None


def domains_of(o: OpDef) -> tuple[str, ...]:
    """Domains an op serves: its declared kinds, its module's domain and the tags that imply one."""
    found = [d for k in o.kin for d in KIND_DOMAINS.get(k, ())]
    module = getattr(o.build, "__module__", "").rsplit(".", 1)[-1]
    found += [MODULE_DOMAINS[module]] if module in MODULE_DOMAINS else []
    found += [TAG_DOMAINS[t] for t in sorted(o.tags) if t in TAG_DOMAINS]
    return tuple(dict.fromkeys(found))


def entry(name: str) -> dict:
    """The catalog row of one op."""
    o = OPS[name]
    return {
        "op": name,
        "kin": list(o.kin),
        "kout": o.kout or "same",
        "tags": sorted(o.tags),
        "domains": list(domains_of(o)),
        "source": o.source,
        "licence": licence_of(o.source),
    }


def entries() -> list[dict]:
    """Every op, sorted by name."""
    return [entry(n) for n in sorted(OPS)]


def missing_metadata() -> dict[str, list[str]]:
    """op -> what its catalog row lacks (empty source, unknown licence, no domain); {} when complete."""
    gaps: dict[str, list[str]] = {}
    for e in entries():
        lacks = [k for k in ("source", "licence", "domains", "kin") if not e[k]]
        if lacks:
            gaps[e["op"]] = lacks
    return gaps


def catalog_md() -> str:
    """Markdown table of the whole registry (the body of doc/zoo.md)."""
    rows = [
        "| op | in kinds | out | tags | domains | licence | source |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in entries():
        rows.append(
            f"| `{e['op']}` | {','.join(e['kin'])} | {e['kout']} | {','.join(e['tags'])} "
            f"| {', '.join(e['domains'])} | {e['licence']} | {e['source']} |"
        )
    return "\n".join(rows)
