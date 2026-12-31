"""The page Results > Paper: the table, the figure and the open questions of one suite, one benchmark, or the
results table of a thesis project.

Nothing is computed for the page here: the numbers, marks, LaTeX, CSV and findings come from
`benchmark_suite_paper.py` and `claims.py`, which read what `dlnet benchmark` wrote."""

from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path
from typing import Any

from . import benchmark_suite
from . import benchmark_suite_paper as paper
from . import projects_service as ps
from .gitops import project
from .service import NAME, ServiceError
from .ui_toolbox import sanitize_svg

TABLES = Path("paper") / "tables"
LIMIT = 2_000_000  # bytes of a results.csv the page reads
LONG = ("protocol", "split", "data", "commit")  # columns of results.csv that are no scores
FIGURE_TYPES = {"svg": "image/svg+xml", "pdf": "application/pdf"}


def _projects() -> list[dict[str, str]]:
    """The registered projects that have a results table."""
    return [{"name": p["name"], "path": p["path"]} for p in project._load_registry(project.registry_path())
            if (Path(p["path"]) / TABLES / "results.csv").is_file()]  # fmt: skip


def listing(app) -> dict[str, Any]:
    """Suites, benchmarks that are not a cell of a suite, and projects with a results table."""
    bench = app.svc.benchmarks
    suites = benchmark_suite.Suites(bench).listing()
    cells = tuple(f"{s['id']}." for s in suites)
    single = [b for b in bench.listing() if not (cells and b["id"].startswith(cells))]
    return {"suites": suites, "benchmarks": single, "projects": _projects()}


def _chosen(q: dict, key: str) -> list[str] | None:
    """A list of names from the address, written as JSON: a name may hold a comma."""
    if not q.get(key):
        return None
    try:
        names = json.loads(q[key])
    except ValueError:
        names = None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ServiceError(f"{key}: a list of names is needed", error_id="E-ARGS-INVALID")
    return names


def _selected(app, q: dict) -> tuple[Path, dict, dict]:
    """`(folder, result, selection)` of the suite or benchmark the address names."""
    bench, name = app.svc.benchmarks, q.get("name", "")
    if not NAME.match(name):
        raise ServiceError(f"{name!r} is not the name of a suite or a benchmark", error_id="E-PATH-REFUSED")  # fmt: skip
    folder = bench.dir / name
    if (folder / benchmark_suite.STATE).is_file():
        g = benchmark_suite.Suites(bench).get(name)
    elif (folder / "state.json").is_file():
        g = paper.of_benchmark(bench, name)
    else:
        raise ServiceError(f"No suite or benchmark {name!r} in this workspace. Results > Paper lists what there is.", error_id="E-NOT-FOUND")  # fmt: skip
    if not g["done"]:
        return folder, g, {}
    lists = {k: _chosen(q, k) for k in ("metrics", "conditions", "methods")}
    return folder, g, paper.select(g, part=q.get("part") or None, **lists)


def show(app, q: dict) -> dict[str, Any]:
    folder, g, sel = _selected(app, q)
    out = paper.page(folder, g, sel)
    if out["figure"]:
        out["figure"]["svg"] = sanitize_svg(out["figure"]["svg"])
    return out


def figure(app, q: dict) -> dict[str, Any]:
    """The figure of the selection as a file: `{file, type, data}`, the bytes in base64."""
    kind = q.get("format", "")
    if kind not in FIGURE_TYPES:
        raise ServiceError(f"format {kind!r}: svg or pdf", error_id="E-ARGS-INVALID")
    _, g, sel = _selected(app, q)
    fig = paper.figure(g, sel) if sel else None
    if fig is None:
        raise ServiceError("there is nothing to draw yet: no method has a score next to yours", error_id="E-NOT-FOUND")  # fmt: skip
    data = fig.to_bytes(kind)
    return {"file": f"{g['id']}-{sel['metrics'][0]}-{sel['part']}.{kind}", "type": FIGURE_TYPES[kind],
            "data": base64.b64encode(data).decode("ascii")}  # fmt: skip


def _short(value: str) -> str:
    """A number of the file with four decimals at most; everything else as it is."""
    try:
        number = float(value)
    except ValueError:
        return value
    return value if len(value) < 8 else f"{number:.4g}" if abs(number) < 1e-3 else f"{number:.4f}"


def project_table(q: dict) -> dict[str, Any]:
    """`paper/tables/results.csv` of a registered project as a table, the method first, and its `.tex`."""
    root = ps.project_path(q.get("path"))
    source, tex = root / TABLES / "results.csv", root / TABLES / "results.tex"
    for f in (source, tex):
        if f.is_file() and root not in f.resolve().parents:
            raise ServiceError(f"{f.name} leads out of the project", error_id="E-PATH-REFUSED")
    if not source.is_file():
        raise ServiceError(f"{root.name} has no paper/tables/results.csv yet: run `python scripts/make_figures.py` in the "
                           "project", error_id="E-FILE-MISSING")  # fmt: skip
    if source.stat().st_size > LIMIT:
        raise ServiceError(f"results.csv has {source.stat().st_size / 1e6:.0f} MB: too large to show here", error_id="E-LIMIT")  # fmt: skip
    text = source.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.DictReader(io.StringIO(text), restval="", restkey="more"))
    columns = [c for c in (rows[0] if rows else {}) if c not in (*LONG, "more")]
    columns = sorted(columns, key=lambda c: c != "method")  # stable
    return {
        "name": root.name, "columns": columns, "rows": [[_short(r[c]) for c in columns] for r in rows],
        "protocol": list(dict.fromkeys(r["protocol"] for r in rows if r.get("protocol"))), "csv": text,
        "latex": tex.read_text(encoding="utf-8", errors="replace") if tex.is_file() else None,
    }  # fmt: skip
