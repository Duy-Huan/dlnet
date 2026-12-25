"""Execute examples (`nbclient` for a notebook, python for `example.py`) and check `results.json`."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from ..service import package_python
from .sync import require_notebook_extra


def run_notebook(
    nb_path: str | Path,
    *,
    out_path: str | Path | None = None,
    timeout: int = 600,
    kernel_name: str = "python3",
) -> dict[str, Any]:
    """Execute a `.ipynb` file with `nbclient` (requires optional `dlnet[notebook]`)."""
    nbclient, nbformat = require_notebook_extra("nbclient", "nbformat")
    src = Path(nb_path).resolve()
    nb = nbformat.read(src, as_version=4)
    client = nbclient.NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=kernel_name,
        resources={"metadata": {"path": str(src.parent)}},
    )
    t0 = time.monotonic()
    try:
        executed = client.execute()
    except Exception as exc:  # noqa: BLE001 - notebook cell execution can raise any error
        return {
            "ok": False,
            "notebook": str(src),
            "duration_s": round(time.monotonic() - t0, 3),
            "cells_executed": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if out_path is not None:
        nbformat.write(executed, Path(out_path))
    n_exec = sum(
        1
        for c in executed.get("cells", [])
        if c.get("cell_type") == "code" and c.get("execution_count") is not None
    )
    return {
        "ok": True,
        "notebook": str(src),
        "duration_s": round(time.monotonic() - t0, 3),
        "cells_executed": n_exec,
        "error": None,
    }


def run_script(path: str | Path, *, to_stderr: bool = False) -> dict[str, Any]:
    """Run `example.py` in its folder; its output goes to the terminal (or to stderr)."""
    script = Path(path).resolve()
    t0 = time.monotonic()
    code = subprocess.run(
        [*package_python(), script.name],
        cwd=script.parent,
        stdout=2 if to_stderr else None,
        check=False,
    ).returncode
    return {
        "ok": code == 0,
        "script": str(script),
        "duration_s": round(time.monotonic() - t0, 3),
        "error": f"exit code {code}" if code else None,
    }


def collect_results(
    example_dir: str | Path, expected_path: str | Path | None = None
) -> dict[str, Any]:
    """Read `<example_dir>/results.json` and check metrics against `[min, max]` ranges."""
    root = Path(example_dir)
    res_path = root / "results.json"
    if not res_path.is_file():
        return {
            "ok": False,
            "results": None,
            "checks": [],
            "failures": [f"missing results.json in {root}"],
            "summary": "No results.json found.",
        }
    try:
        results = json.loads(res_path.read_text(encoding="utf-8"))
        results["metrics"] = dict(results.get("metrics") or {})
    except (ValueError, TypeError, AttributeError) as exc:  # half written, or a list
        return {
            "ok": False,
            "results": None,
            "checks": [],
            "failures": [f"results.json cannot be read: {exc}"],
            "summary": "results.json cannot be read.",
        }
    exp_file = Path(expected_path) if expected_path is not None else root / "expected.json"
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    if exp_file.is_file():
        expected = json.loads(exp_file.read_text(encoding="utf-8"))
        metrics = results["metrics"]
        for key, bounds in expected.get("metrics", {}).items():
            lo, hi = float(bounds[0]), float(bounds[1])
            val = metrics.get(key)
            if val is None:
                failures.append(f"metric {key!r} missing from results.json")
                checks.append({"metric": key, "value": None, "range": [lo, hi], "ok": False})
            else:
                fval = float(val)
                ok = lo <= fval <= hi
                if not ok:
                    failures.append(f"metric {key!r}={fval:.4f} outside [{lo}, {hi}]")
                checks.append({"metric": key, "value": fval, "range": [lo, hi], "ok": ok})
    return {
        "ok": not failures,
        "results": results,
        "checks": checks,
        "failures": failures,
        "summary": str(results.get("sentence") or ""),
    }
