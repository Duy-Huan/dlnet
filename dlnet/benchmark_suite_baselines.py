"""The usual baselines of a benchmark suite: families of the plugin with FIXED settings after their papers.

A design searches the size of a family; a suite must not, or every cell would compare with another
network. So each family has one width and depth, close to its paper, and the differences are said in the
report. Every network of a suite trains with the one recipe of DLNet (AdamW, warm-up and cosine, best
epoch on validation), not with the recipe of its paper, so a number here is not the number of the paper.

`write` makes an ordinary package of one of them with the exporter of `dlnet design`, so the benchmark
of a cell treats it like the packages of a design run."""

from __future__ import annotations

from pathlib import Path

from . import export, jsonsafe, manifest, sr_start
from .benchmark_suite_spec import bad

OWN = "DLNet's own recipe, no published network"
# family: (width, depth, lr, batch, paper, what differs from it)
SR = {
    "srcnn": (64, 2, 1e-4, 16, "SRCNN (Dong et al., ECCV 2014)", "works on the low-resolution cube, pixel shuffle at the end"),
    "vdsr": (64, 18, 1e-4, 16, "VDSR (Kim et al., CVPR 2016)", "works on the low-resolution cube, pixel shuffle at the end"),
    "edsr": (64, 16, 1e-4, 16, "EDSR baseline (Lim et al., CVPRW 2017)", "residual scale 0.1"),
    "rcan": (64, 20, 1e-4, 16, "RCAN (Zhang et al., ECCV 2018)", "one residual group instead of ten, reduction 8"),
    "sspsr": (256, 3, 1e-4, 32, "SSPSR (Jiang et al., IEEE TCI 2020)", "one branch over all bands instead of groups of bands"),
    "fcnn3d": (32, 3, 1e-4, 16, "3D-FCNN (Mei et al., Remote Sensing 2017)", "layers of equal width"),
    "swinir": (60, 4, 2e-4, 16, "SwinIR light (Liang et al., ICCVW 2021)", "two layers per block, two heads, window 4"),
    "mst": (32, 3, 4e-4, 16, "MST++ (Cai et al., CVPRW 2022)", "spectral attention blocks in a row, no U shape"),
    "lowrank": (64, 4, 1e-3, 16, OWN, "CP convolutions and a spectral subspace"),
    "unfold": (32, 4, 1e-3, 16, OWN, "unrolled proximal gradient with the blur as data term"),
}  # fmt: skip
FUSION = {
    f: (32, 3, 1e-3, 16, OWN, "")
    for f in ("fusion_concat", "fusion_gated", "fusion_attn", "fusion_inject", "fusion_hybrid")
}
# family: (width, depth, lr, batch, paper, what differs, dropout, weight decay)
HSI = {
    "ssrn": (24, 2, 3e-4, 16, "SSRN (Zhong et al., TGRS 2018)", "the patch of the condition instead of 7", 0.0, 0.0),
    "hybridsn": (8, 1, 1e-3, 256, "HybridSN (Roy et al., GRSL 2020)", "the patch of the condition instead of 25", 0.4, 1e-6),
    "ssftt": (64, 1, 1e-3, 64, "SSFTT (Sun et al., TGRS 2022)", "the patch of the condition instead of 13", 0.1, 0.0),
    "spectralformer": (64, 5, 5e-4, 64, "SpectralFormer (Hong et al., TGRS 2022)", "on the PCA components", 0.1, 5e-3),
    "mambahsi": (128, 3, 3e-4, 64, "MambaHSI (Li et al., TGRS 2024)", "on patches instead of the whole scene", 0.0, 1e-5),
    "cnn1d": (64, 3, 1e-3, 64, OWN, "spectrum only", 0.2, 1e-4),
    "cnn3d": (16, 3, 1e-3, 64, OWN, "3-D convolutions", 0.2, 1e-4),
    "resnet2d": (64, 2, 1e-3, 64, OWN, "residual 2-D network", 0.2, 1e-4),
}  # fmt: skip
SIZES = ("width", "depth", "lr", "batch", "wd", "dropout")


def known(plugin: str, fusion: bool) -> dict:
    return HSI if plugin == "hsi" else FUSION if fusion else SR


def settings(plugin: str, fusion: bool, rows: list) -> list[dict]:
    """The baselines of a suite file: names of `known`, or `{family: edsr, width: 32, name: edsr-small}`."""
    table = known(plugin, fusion)
    out: list[dict] = []
    for raw in rows:
        given = {"family": raw} if isinstance(raw, str) else raw
        if not isinstance(given, dict) or given.get("family") not in table:
            what = given.get("family") if isinstance(given, dict) else raw
            raise bad(f"baselines: {what!r} is not one of {', '.join(table)} ({'fusion' if fusion else plugin})")  # fmt: skip
        extra = sorted(set(given) - {"family", "name", "base", *SIZES})
        if extra:
            raise bad(f"baseline {given['family']}: no setting {extra[0]!r}. It takes: name, base, {', '.join(SIZES)}")  # fmt: skip
        row = table[given["family"]]
        drop, wd = row[6:] or (0.0, 0.0)
        cfg = {"width": row[0], "depth": row[1], "lr": row[2], "batch": row[3], "wd": wd, "dropout": drop}  # fmt: skip
        for k in SIZES:
            if given.get(k) is not None:
                cfg[k] = _size(given["family"], k, given[k])
        changed = sorted(k for k in SIZES if given.get(k) is not None)
        note = row[5] + (f"; {', '.join(changed)} set in the suite file" if changed else "")
        base = _base(given, plugin, fusion)
        if base:
            note += f"; starts from {base['base']}"
        tag = sr_start.TAG if base.get("base") == sr_start.BACK else ""
        out.append({"name": str(given.get("name") or given["family"] + tag), "family": given["family"], **cfg,
                    **base, "source": row[4], "note": note.removeprefix("; ")})  # fmt: skip
    names = [b["name"] for b in out]
    for n in names:
        if Path(n).name != n or names.count(n) > 1 or n in ("", ".", "..", "reference"):
            raise bad(f"baselines: the name {n!r} is used twice or cannot name a folder: give each entry its own `name`")  # fmt: skip
    return out


def _base(given: dict, plugin: str, fusion: bool) -> dict:
    """`{"base": ...}` of an entry that names the image its network starts from, else {} (that of the condition)."""
    base, who = given.get("base"), f"baseline {given['family']}"
    if base is None:
        return {}
    if base == sr_start.BOTH:
        raise bad(f"{who}: {sr_start.NO_SEARCH}")
    if base not in sr_start.CHOICES:
        raise bad(f"{who}: base {base!r}: bicubic or back-projection")
    if fusion or plugin != "hsi_sr":
        raise bad(f"{who}: `base` is for super-resolution from one cube, not for {'fusion' if fusion else plugin}")  # fmt: skip
    return {"base": base}


def start(b: dict, plugin, data: dict) -> dict:
    """The `base` of the config of a network: that of its entry, else that of the condition; {} is bicubic."""
    asked = b.get("base") or (data.get("sr_base") or {}).get("choice")
    if asked != sr_start.BACK:
        return {}
    return sr_start.base(data, plugin.back_projection_steps(data))


def _size(family: str, key: str, value):
    whole = key in ("width", "depth", "batch")
    try:
        n = int(value) if whole else float(value)
    except (TypeError, ValueError):
        n = -1
    if n < (1 if whole else 0) or n != float(value):
        raise bad(f"baseline {family}: {key} {value!r} is not a {'whole number of 1' if whole else 'number of 0'} or more")  # fmt: skip
    return n


def config(b: dict, plugin: str, data: dict) -> dict:
    """The candidate config of a baseline on the data of a cell, as `plugin.generate` makes them."""
    from .zoo import families

    cfg = {k: b[k] for k in ("family", *SIZES)}
    if plugin == "hsi":
        domain, dims = "hsi", (data["in_dim"], data["patch"], data["patch"])
        cfg["patch"] = data["patch"]
    else:
        fusion = data["info"]["task"] == "fusion"
        domain, dims = "hsi_fusion" if fusion else "hsi_sr", tuple(data["shape"])
        cfg["scale"] = data["scale"]
        if fusion:
            cfg["msi"] = data["info"]["msi_bands"]
    try:
        families.complete(cfg, domain, dims, data["out_dim"])
        cfg["params"] = families.count_params(cfg)
    except (RuntimeError, ValueError) as e:
        raise bad(f"baseline {b['name']} cannot be built for this cell: {e}") from None
    return {**cfg, "origin": f"suite baseline: {b['source']}"}


def write(out: Path, b: dict, plugin, data: dict, seed: int, epochs: int) -> None:
    """The package `out` of a baseline: the files of an exported design without its search results."""
    cfg = config(b, plugin.name, data)
    if base := start(b, plugin, data):
        cfg["base"] = base
    out.mkdir(parents=True)
    export._write_model_files(out, 1, cfg, plugin, data)
    r = {"cfg": cfg, "val_mean": None, "val_std": None, "epochs": None, "n_seeds": 0}
    arch = {k: v for k, v in cfg.items() if k != "params"}
    hp = export.hyperparameters(r, epochs)
    doc = export._config_of(r, arch, hp, plugin, data, seed, epochs)
    (out / "config.yaml").write_text(jsonsafe.dumps(doc, indent=2), encoding="utf-8")
    (out / "train.py").write_text(plugin.train_template, encoding="utf-8")
    (out / "predict.py").write_text(export.PREDICT_PY, encoding="utf-8")
    manifest.seal(out)
