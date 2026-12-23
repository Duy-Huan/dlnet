"""Dashboard Examples: the gallery of packaged examples, opening one into a folder of the user's
own, running opened examples as jobs, and reading the benchmark table of a finished run.

Built on the notebook framework (`dlnet.notebook`): `catalog` lists the examples, `open_project`
copies one into a folder outside DLNet (with `git init` / GitHub through `dlnet.gitops`), `runner`
reads `results.json`. The folders opened from the dashboard are remembered in
`<workspace>/examples/opened.json` (paths only, no tokens); only those folders can be run or read
through the API, so a request can never point the runner at an arbitrary path.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .gitops import GhError, GitError
from .gitops.repo import as_service_error
from .notebook import catalog, open_project, runner
from .service import NAME, ServiceError, package_python

_OWNER_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def _registry(app: Any) -> Path:
    return app.ws.root / "examples" / "opened.json"


def _opened(app: Any) -> list[dict[str, Any]]:
    """The folders opened from the dashboard that still exist."""
    rows: list[dict[str, Any]] = []
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(_registry(app).read_text(encoding="utf-8"))
        rows = [r for r in data.get("opened", []) if Path(r.get("dest", "")).is_dir()]
    return rows


def _mine(app: Any) -> list[dict[str, Any]]:
    out = []
    for r in _opened(app):
        folder = Path(r["dest"])
        try:
            meta = catalog.get_example(r["example_id"]).summary()
        except KeyError:  # the registry names an example this DLNet does not ship
            continue
        out.append({**meta, "name": r["name"], "dest": r["dest"], "source": "opened",
                    "opened": r["opened"], "has_results": (folder / "results.json").is_file()})  # fmt: skip
    for e in catalog._load_workspace_entries(app.ws.root):
        out.append({**e.summary(), "name": e.topic, "dest": str(e.path.resolve()), "opened": None,
                    "has_results": (e.path / "results.json").is_file()})  # fmt: skip
    return out


def gallery(app: Any) -> dict[str, Any]:
    """`GET /api/examples`: the built-in cards (grouped by field in the page) and My examples."""
    builtin = [e.summary() for e in catalog.list_examples()]
    return {"builtin": builtin, "fields": sorted({e["field"] for e in builtin}), "mine": _mine(app)}


def show(app: Any, q: dict) -> dict[str, Any]:
    ex_id = _need(q, "id")
    try:
        return catalog.show_example(ex_id, workspace=app.ws.root)
    except KeyError:
        raise ServiceError(f"unknown example {ex_id!r}", error_id="E-NOT-FOUND") from None


def _need(src: dict, key: str) -> str:
    val = src.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ServiceError(f"{key!r} is required", error_id="E-ARGS-INVALID")
    return val.strip()


def open_example(app: Any, body: dict) -> dict[str, Any]:
    """`POST /api/examples/open`: copy the example into `dest` (outside DLNet and the workspace)."""
    ex_id, dest = _need(body, "id"), _need(body, "dest")
    if not dest.startswith("~") and not Path(dest).is_absolute():
        raise ServiceError("dest must be an absolute path", error_id="E-ARGS-INVALID")
    name = str(body.get("name") or "").strip() or None
    if name is not None and not NAME.match(name):
        raise ServiceError("name: letters, digits, '.', '_' or '-' only (up to 100)",
                           error_id="E-ARGS-INVALID")  # fmt: skip
    visibility = str(body.get("visibility") or "public")
    github = str(body.get("github") or "none")
    if visibility not in ("public", "private"):
        raise ServiceError("visibility must be 'public' or 'private'", error_id="E-ARGS-INVALID")
    if github != "none" and github != "create" and not _OWNER_NAME.match(github):
        raise ServiceError("GitHub must be none, create or owner/name", error_id="E-ARGS-INVALID")
    try:
        res = open_project.open_example(
            ex_id, dest, name=name,
            git=bool(body.get("git")), github=None if github == "none" else github,
            visibility=visibility, workspace_root=app.ws.root,
        )  # fmt: skip
    except KeyError:
        raise ServiceError(f"unknown example {ex_id!r}", error_id="E-NOT-FOUND") from None
    except FileExistsError as exc:
        raise ServiceError(str(exc), error_id="E-EXISTS") from None
    except ValueError as exc:
        raise ServiceError(str(exc), error_id="E-PATH-REFUSED") from None
    except (GitError, GhError) as exc:
        raise as_service_error(exc) from None
    _remember(app, res)
    return res


def _remember(app: Any, res: dict[str, Any]) -> None:
    rows = [r for r in _opened(app) if r["dest"] != res["dest"]]
    rows.append({"example_id": res["example_id"], "name": res["name"], "dest": res["dest"],
                 "opened": time.time()})  # fmt: skip
    reg = _registry(app)
    reg.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(reg, json.dumps({"opened": rows}, indent=2) + "\n")


def resolve_folder(app: Any, path: str) -> Path:
    """The folder of `path` when it is one of My examples; anything else is refused."""
    want = Path(path).expanduser().resolve()
    for row in _mine(app):
        if Path(row["dest"]).resolve() == want:
            return want
    raise ServiceError(f"{path} is not an opened example", error_id="E-PATH-REFUSED")


def run(app: Any, body: dict) -> dict[str, Any]:
    """`POST /api/examples/run`: `python example.py` in the folder, as a job (log in Toolbox > Jobs)."""
    folder = resolve_folder(app, _need(body, "path"))
    job = app.svc.jobs.submit("example", [*package_python(), "example.py"], cwd=folder,
                              title=f"example run {folder.name}")  # fmt: skip
    return {"job_id": job.id}


_RUNNER = "import sys\nfrom dlnet.example_runall import main\nsys.exit(main(sys.argv[1:]))\n"


def _runner_script(app: Any) -> Path:
    """The entry point of Run all as a file: the frozen program has no `python -c`, but its
    `run-script` command runs a file (see `service.package_python`)."""
    path = app.ws.root / "examples" / "run_all.py"
    if not path.is_file() or path.read_text(encoding="utf-8") != _RUNNER:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, _RUNNER)
    return path


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_all(app: Any, body: dict) -> dict[str, Any]:
    """`POST /api/examples/run_all`: every runnable folder of My examples, one job, one log."""
    folders = [r["dest"] for r in _mine(app) if (Path(r["dest"]) / "example.py").is_file()]
    if not folders:
        raise ServiceError("no opened example to run: open one first", error_id="E-ARGS-INVALID")
    job = app.svc.jobs.submit("example", [*package_python(), str(_runner_script(app)), *folders],
                              cwd=app.ws.root,
                              title=f"run all examples ({len(folders)})")  # fmt: skip
    return {"job_id": job.id, "count": len(folders)}


def results(app: Any, q: dict) -> dict[str, Any]:
    """`GET /api/examples/results?path=`: `results.json` checked against `expected.json`, plus the
    rows of its benchmark table (one per baseline compared with the designed network)."""
    folder = resolve_folder(app, _need(q, "path"))
    res = runner.collect_results(folder)
    bench = (res["results"] or {}).get("benchmark")
    bench = bench if isinstance(bench, dict) else None
    rows = list((bench or {}).get("comparisons") or [])
    return {**res, "benchmark": bench, "rows": rows, "path": str(folder), "name": folder.name}
