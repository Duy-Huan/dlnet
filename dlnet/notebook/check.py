"""Structure lint, English-only check, output-size check, and split leakage check for examples."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .. import leakage
from .sync import parse_percent
from .template import BOOTSTRAP_MARKER, REQUIRED_STEPS

MAX_OUTPUT_BYTES = 65_536

_VIETNAMESE = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]",
    re.IGNORECASE,
)
_UNACCENTED = re.compile(
    r"\b(khong|duoc|nhung|thieu|nhieu|chay|tren|voi|lenh|nhanh|phien ban|thu muc|ngan sach|"
    r"moi truong|kiem tra|goi cai|da co|chua co|nguoi dung|tu dong|xanh)\b",
    re.IGNORECASE,
)


def find_vietnamese(text: str) -> list[int]:
    """Return 1-based line numbers containing Vietnamese text (diacritics or unaccented markers)."""
    hits = []
    for idx, line in enumerate(text.splitlines(), 1):
        if _VIETNAMESE.search(line) or _UNACCENTED.search(line):
            hits.append(idx)
    return hits


def _check_ipynb(nb_path: Path) -> list[str]:
    errs: list[str] = []
    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"invalid example.ipynb JSON: {exc}"]
    if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
        return ["example.ipynb must be valid nbformat 4 with a cells list"]
    total_bytes = 0
    for cell in nb["cells"]:
        outputs = cell.get("outputs") or []
        if outputs:
            total_bytes += len(json.dumps(outputs).encode("utf-8"))
    if total_bytes > MAX_OUTPUT_BYTES:
        errs.append(
            f"example.ipynb stored outputs are {total_bytes} bytes (limit {MAX_OUTPUT_BYTES})"
        )
    return errs


def _load_split(example_dir: Path, data_split: dict[str, Any] | None) -> dict[str, Any] | None:
    if data_split is not None:
        return {k: v for k, v in data_split.items()}
    npz = example_dir / "split.npz"
    if npz.is_file():
        with np.load(npz) as arrs:
            return {k: arrs[k] for k in arrs.files}
    return None


def check_example(
    example_dir: str | Path, *, data_split: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Lint an example folder: required files, bootstrap, step order, verdict, English, outputs, leakage."""
    root = Path(example_dir)
    errors: list[str] = []
    warnings: list[str] = []
    steps_found: list[str] = []

    for req in ("example.py", "README.md", "expected.json"):
        if not (root / req).is_file():
            errors.append(f"missing required file: {req}")

    # English-only check on all text files of the example
    for fname in ("example.py", "README.md", "expected.json", "example.ipynb"):
        fpath = root / fname
        if fpath.is_file():
            hits = find_vietnamese(fpath.read_text(encoding="utf-8"))
            if hits:
                errors.append(f"{fname} is not English-only (lines {hits[:5]})")

    if (root / "example.ipynb").is_file():
        errors.extend(_check_ipynb(root / "example.ipynb"))

    py_path = root / "example.py"
    if py_path.is_file():
        py_text = py_path.read_text(encoding="utf-8")
        cells = parse_percent(py_text)
        code_cells = [c for c in cells if c.cell_type == "code"]
        if not code_cells or BOOTSTRAP_MARKER not in code_cells[0].source:
            errors.append(f"first code cell must contain generated bootstrap ({BOOTSTRAP_MARKER})")

        md_text = "\n".join(c.source for c in cells if c.cell_type == "markdown")
        md_lower = md_text.lower()
        cursor = 0
        for step in REQUIRED_STEPS:
            pos = md_lower.find(step.lower(), cursor)
            if pos == -1:
                errors.append(f"missing or out-of-order step heading: {step!r}")
            else:
                steps_found.append(step)
                cursor = pos + len(step)

        all_code = "\n".join(c.source for c in code_cells)
        has_verdict = any(
            tok in all_code
            for tok in (
                "benchmark_verdict",
                "stats.paired",
                "stats.verdict",
                "from dlnet import stats",
            )
        )
        if not has_verdict:
            errors.append("missing verdict cell using dlnet.stats / benchmark_verdict")
        if "format_results_sentence" not in all_code and "results.json" not in all_code:
            errors.append("missing generated results sentence / results.json output")

    leakage_warnings: list[str] = []
    split = _load_split(root, data_split)
    if split is not None:
        checked = leakage.check(split)
        leakage_warnings = list(checked.get("warnings", []))
        for w in leakage_warnings:
            errors.append(f"split leakage: {w}")

    return {
        "ok": not errors,
        "path": str(root),
        "errors": errors,
        "warnings": warnings,
        "steps_found": steps_found,
        "leakage_warnings": leakage_warnings,
    }
