"""Tables and figures for the paper, rebuilt from `runs/` alone: nothing here reads the scenes.

`paper/tables/results.csv` and `results.tex`: bicubic interpolation, back-projection and every
experiment that `scripts/eval.py` scored. `paper/figures/*.svg`: the validation curves, one test tile in
false colour with its error maps, the mean spectrum of that tile and the error of every band. LaTeX takes SVG with the package
`svg`, or after `inkscape --export-type=pdf FILE.svg`.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import statistics
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .data import SYNTHETIC
from .metrics import NAMES

COLORS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")
REFERENCES = ("bicubic", "back_projection")
LABELS = {"bicubic": "Bicubic", "back_projection": "Back-projection"}
UNITS = {"psnr": "PSNR (dB)", "ssim": "SSIM", "sam": "SAM (deg)", "ergas": "ERGAS"}


# ------------------------------------------------------------------------------- what was run


def _experiments(root: Path) -> dict[str, Path]:
    """`{ID: folder}`; the runs of a merged experiment are in `runs/archive/`."""
    found: dict[str, Path] = {}
    for base in (root / "runs" / "archive", root / "runs"):
        for folder in sorted(base.glob("E*")):
            if re.fullmatch(r"E\d{3,}", folder.name):
                found[folder.name] = folder
    return dict(sorted(found.items()))


def _runs(folder: Path) -> list[dict[str, Any]]:
    """The evaluated seeds of one experiment. Only runs of one commit, split and data belong together:
    the largest such group."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for path in sorted(folder.glob("seed-*/run.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        if "test_psnr" not in info["metrics"]:
            continue
        info["folder"] = path.parent
        info["scores"] = json.loads((path.parent / "scores.json").read_text(encoding="utf-8"))
        key = (info["commit"], info["dirty"], info["split_sha256"], info["data"])
        groups.setdefault(key, []).append(info)
    return max(groups.values(), key=len, default=[])


def _tile_psnr(path: Path) -> np.ndarray:
    with np.load(path) as z:
        return z["te.psnr"]


def _against(runs: list[dict[str, Any]], scene: str, name: str) -> dict[str, Any]:
    """The experiment (mean over its seeds) minus a reference on every test tile: the mean difference of
    the PSNR, on how many tiles it is better, and the two-sided p value of the signed-rank test
    (Wilcoxon, Biometrics Bulletin 1(6), 1945). The test takes the tiles as independent; neighbours in
    one region are not quite, so read a p value near 0.05 as no evidence."""
    from scipy.stats import wilcoxon

    mine = np.mean([_tile_psnr(r["folder"] / scene / "samples.npz") for r in runs], axis=0)
    d = mine - _tile_psnr(runs[0]["folder"] / scene / f"{name}.npz")
    p = float(wilcoxon(d).pvalue) if np.any(d) else 1.0
    return {f"minus_{name}": round(float(d.mean()), 4),
            f"better_than_{name}_on": int((d > 0).sum()), f"p_{name}": float(f"{p:.3g}")}  # fmt: skip


def _row(method: str, values: list[dict[str, float]], **more: Any) -> dict[str, Any]:
    row: dict[str, Any] = {"method": method, "seeds": len(values), **more}
    for k in NAMES:
        numbers = [v[k] for v in values]
        row[k] = round(statistics.fmean(numbers), 6)
        row[f"{k}_sd"] = round(statistics.stdev(numbers), 6) if len(numbers) > 1 else ""
    return row


def collect(root: Path | str) -> list[dict[str, Any]]:
    """The rows of the table. Numbers of different split files or data are never in one block."""
    blocks: dict[tuple, list[dict[str, Any]]] = {}
    for exp_id, folder in _experiments(Path(root)).items():
        runs = _runs(folder)
        for scene, first in (runs[0]["scores"] if runs else {}).items():
            key = (runs[0]["split_sha256"][:12], runs[0]["data"][:12], scene)
            tiles = len(_tile_psnr(runs[0]["folder"] / scene / "samples.npz"))
            same = {"split": key[0], "data": key[1], "scene": scene, "tiles": tiles,
                    "protocol": " ".join(first["protocol"])}  # fmt: skip
            if key not in blocks:
                refs = first["references"]
                blocks[key] = [_row(k, [refs[k]["scores"]["te"]], **same) for k in REFERENCES]
            row = _row(exp_id, [r["scores"][scene]["model"]["te"] for r in runs], **same)
            for name in REFERENCES:
                row.update(_against(runs, scene, name))
            row["commit"] = runs[0]["commit"][:12] + ("+dirty" if runs[0]["dirty"] else "")
            blocks[key].append(row)
    return [row for block in blocks.values() for row in block]


# ------------------------------------------------------------------------------------- tables


def _tex(text: str) -> str:
    return re.sub(r"([_&%#$])", r"\\\1", text)


def _latex(rows: list[dict[str, Any]]) -> str:
    out = [
        "% made by scripts/make_figures.py; needs \\usepackage{booktabs}",
        "% PSNR pools the error of all tiles; the difference per tile is a mean over tiles (dB)",
    ]
    heads = [
        "Method",
        *(UNITS[k] for k in NAMES),
        "$\\Delta$ to back-projection per tile (better on)",
    ]
    previous = None
    for i, row in enumerate(rows):
        block = (row["split"], row["data"], row["scene"])
        if block != previous:
            out += ["", f"% scene {row['scene']}, split {row['split']}, data {row['data']}",
                    f"% {row['protocol']}"]  # fmt: skip
            if row["scene"] == SYNTHETIC:
                out.append("% SYNTHETIC SCENE: these numbers are no result")
            out += [f"\\begin{{tabular}}{{l{'r' * (len(heads) - 1)}}}", "\\toprule",
                    " & ".join(heads) + " \\\\", "\\midrule"]  # fmt: skip
            previous = block
        cells = [LABELS.get(row["method"], _tex(row["method"]))]
        for k in NAMES:
            digits = 4 if k == "ssim" else 2
            sd = row[f"{k}_sd"]
            cells.append(f"${row[k]:.{digits}f}" + (f" \\pm {sd:.{digits}f}$" if sd != "" else "$"))
        gain = row.get("minus_back_projection")
        cells.append("" if gain is None else
                     f"${gain:+.2f}$ ({row['better_than_back_projection_on']}/{row['tiles']})")  # fmt: skip
        out.append(" & ".join(cells) + " \\\\")
        after = rows[i + 1] if i + 1 < len(rows) else None
        if after is None or (after["split"], after["data"], after["scene"]) != block:
            out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def results_tables(root: Path | str) -> list[Path]:
    """`paper/tables/results.csv` (every number) and `results.tex` (one table per scene and split)."""
    root, rows = Path(root), collect(root)
    folder = root / "paper" / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    first = ["scene", "method", "seeds", "tiles", *(n for k in NAMES for n in (k, f"{k}_sd"))]
    rest = [f"{a}{n}{b}" for n in REFERENCES
            for a, b in (("minus_", ""), ("better_than_", "_on"), ("p_", ""))]  # fmt: skip
    names = [*first, *rest, "commit", "split", "data", "protocol"]
    with open(folder / "results.csv", "w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, names, restval="")
        table.writeheader()
        table.writerows(rows)
    (folder / "results.tex").write_text(_latex(rows), encoding="utf-8")
    return [folder / "results.csv", folder / "results.tex"]


# ------------------------------------------------------------------------------------ figures


def _svg(path: Path, width: float, height: float, body: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" '
        f'width="{width:g}" height="{height:g}" font-family="sans-serif" font-size="11">'
        f'<rect width="{width:g}" height="{height:g}" fill="white"/>' + "".join(body) + "</svg>\n",
        encoding="utf-8",
    )
    return path


def _text(x: float, y: float, text: str, more: str = "") -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;")
    return f'<text x="{x:g}" y="{y:g}" {more}>{text}</text>'


def _plot(
    path: Path, title: str, x_label: str, lines: list[tuple[str, str, list[float], str]]
) -> Path:
    """Curves over 1, 2, 3, ...: `(label, colour, values, dash)`; a label is written once."""
    w, h, left, pad = 520, 320, 56, 34
    values = [v for _, _, ys, _ in lines for v in ys]
    low, high = min(values, default=0.0), max(values, default=1.0)
    span, count = (high - low) or 1.0, max((len(ys) for _, _, ys, _ in lines), default=1)
    right = w - 130
    x = lambda i: left + i * (right - left) / max(count - 1, 1)
    y = lambda v: h - pad - (v - low) / span * (h - 2 * pad)
    body = [_text(left, 18, title, 'font-size="12"')]
    for k in range(5):
        v = low + k * span / 4
        body.append(
            f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#ddd"/>'
        )
        body.append(_text(left - 6, y(v) + 4, f"{v:.4g}", 'text-anchor="end"'))
    body += [_text(left, h - pad + 16, "1"), _text(right, h - pad + 16, str(count), 'text-anchor="end"'),
             _text((left + right) / 2, h - 6, x_label, 'text-anchor="middle"')]  # fmt: skip
    named: list[str] = []
    for label, color, ys, dash in lines:
        points = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(ys))
        body.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" '
                    f'stroke-dasharray="{dash}" points="{points}"/>')  # fmt: skip
        if label not in named:
            named.append(label)
            body.append(_text(right + 10, pad + 15 * len(named), label, f'fill="{color}"'))
    return _svg(path, w, h, body)


def learning_curves(root: Path | str) -> Path:
    """`learning_curves.svg`: validation PSNR per epoch, one line per seed, one colour per experiment."""
    lines = []
    for i, (name, folder) in enumerate(_experiments(Path(root)).items()):
        for path in sorted(folder.glob("seed-*/metrics.jsonl")):
            rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln]
            lines.append((name, COLORS[i % len(COLORS)], [r["val_psnr"] for r in rows], ""))
    out = Path(root) / "paper" / "figures" / "learning_curves.svg"
    return _plot(out, "Validation PSNR (dB)", "epoch", lines)


def _png(rgb: np.ndarray) -> str:
    """(rows, cols, 3) uint8 as a data URI (PNG, 8 bits, no filter)."""
    rows, cols, _ = rgb.shape
    raw = b"".join(b"\0" + line.tobytes() for line in rgb)
    out = b"\x89PNG\r\n\x1a\n"
    for kind, data in ((b"IHDR", struct.pack(">IIBBBBB", cols, rows, 8, 2, 0, 0, 0)),
                       (b"IDAT", zlib.compress(raw, 9)), (b"IEND", b"")):  # fmt: skip
        out += (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )
    return "data:image/png;base64," + base64.b64encode(out).decode()


def _heat(values: np.ndarray, top: float) -> np.ndarray:
    """0 white, `top` and more dark red."""
    stops = np.array([[255, 255, 255], [254, 217, 142], [217, 95, 14], [103, 0, 13]], dtype=float)
    at = np.clip(values / top, 0, 1) * (len(stops) - 1)
    lower = np.minimum(at.astype(int), len(stops) - 2)
    part = (at - lower)[..., None]
    return (stops[lower] * (1 - part) + stops[lower + 1] * part).astype("uint8")


def tile_figure(example: Path, out: Path, label: str) -> Path:
    """One test tile in false colour (bands at 3/4, 1/2 and 1/4 of the range as red, green, blue) and,
    below each estimate, its absolute error (mean over all bands, one scale for all)."""
    with np.load(example) as z:
        tile = {k: z[k] for k in z.files}
    truth = tile["truth"]
    bands = [int(q * (len(truth) - 1)) for q in (0.75, 0.5, 0.25)]
    low, high = np.percentile(truth[bands], (2, 98), axis=(1, 2))
    stretch = np.maximum(high - low, 1e-6)

    def colour(image: np.ndarray) -> np.ndarray:
        view = (image[bands].transpose(1, 2, 0) - low) / stretch
        return (np.clip(view, 0, 1) * 255).astype("uint8")

    estimates = {"Bicubic": "bicubic", "Back-projection": "back_projection", label: "model"}
    errors = {k: np.abs(tile[v] - truth).mean(axis=0) for k, v in estimates.items()}
    top = float(max(np.percentile(e, 99) for e in errors.values())) or 1.0
    size, gap = 150, 10
    shown = [("Input", colour(tile["input"]))]
    shown += [(k, colour(tile[v])) for k, v in estimates.items()] + [
        ("Ground truth", colour(truth))
    ]
    body = []

    def panel(column: int, y: float, image: np.ndarray) -> None:
        body.append(f'<image x="{gap + column * (size + gap)}" y="{y:g}" width="{size}" height="{size}" '
                    f'style="image-rendering:pixelated" href="{_png(image)}"/>')  # fmt: skip

    for i, (name, image) in enumerate(shown):
        body.append(_text(gap + i * (size + gap), 16, name))
        panel(i, 22, image)
    for i, name in enumerate(errors, start=1):
        panel(i, 22 + size + gap, _heat(errors[name], top))
    y = 22 + size + gap
    body += [_text(gap, y + 14, "Absolute error,"), _text(gap, y + 28, "mean over the bands")]
    right = gap + 4 * (size + gap)
    body.append(f'<image x="{right}" y="{y + 20}" width="{size}" height="12" preserveAspectRatio="none" '
                f'href="{_png(_heat(np.linspace(0, 1, 64)[None], 1.0))}"/>')  # fmt: skip
    body += [
        _text(right, y + 46, "0"),
        _text(right + size, y + 46, f"{top:.3g}", 'text-anchor="end"'),
    ]
    row, col = (int(v) for v in tile["at"][1:])
    body.append(_text(right, y + 70, f"row {row}, column {col}"))
    body.append(_text(right, y + 84, f"bands {', '.join(map(str, bands))} (from 0)"))
    return _svg(out, gap + 5 * (size + gap), y + size + gap, body)


def spectrum_figure(example: Path, out: Path, label: str) -> Path:
    """The mean spectrum of the same tile: the truth against the estimates."""
    with np.load(example) as z:
        mean = {k: z[k].mean(axis=(1, 2)).tolist() for k in ("truth", "bicubic", "model")}
    lines = [
        ("Ground truth", "#000000", mean["truth"], ""),
        ("Bicubic", "#999999", mean["bicubic"], "4 3"),
        (label, COLORS[0], mean["model"], "2 2"),
    ]
    return _plot(out, "Mean spectrum of the tile (scaled values)", "band", lines)


def band_error_figure(example: Path, out: Path, label: str) -> Path:
    """The mean absolute error of every band on the same tile. Mean spectra hardly differ, because
    every method keeps the mean of a tile; this shows in which bands the methods do."""
    with np.load(example) as z:
        error = {k: np.abs(z[k] - z["truth"]).mean(axis=(1, 2)).tolist()
                 for k in (*REFERENCES, "model")}  # fmt: skip
    lines = [
        ("Bicubic", "#999999", error["bicubic"], "4 3"),
        ("Back-projection", COLORS[1], error["back_projection"], ""),
        (label, COLORS[0], error["model"], ""),
    ]
    return _plot(out, "Mean absolute error per band (scaled values)", "band", lines)


def make_all(root: Path | str) -> list[Path]:
    """Every table and figure; the tile figures show the first evaluated seed of each experiment."""
    root = Path(root)
    out = [*results_tables(root), learning_curves(root)]
    for name, folder in _experiments(root).items():
        for run in _runs(folder)[:1]:
            for scene in run["scores"]:
                example, stem = run["folder"] / scene / "example.npz", f"{name}_{scene}"
                label = f"{name} (SYNTHETIC)" if scene == SYNTHETIC else name
                figures = root / "paper" / "figures"
                out.append(tile_figure(example, figures / f"{stem}_tile.svg", label))
                out.append(spectrum_figure(example, figures / f"{stem}_spectrum.svg", label))
                out.append(band_error_figure(example, figures / f"{stem}_band_error.svg", label))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="make_figures.py", description="Rebuild paper/ outputs.")
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    for path in make_all(Path(ap.parse_args(argv).root).resolve()):
        print(path)
    return 0
