"""`dlnet example`: list, show, open, data, check, and run DLNet example notebooks.

dlnet example list [--json]
dlnet example show <field>/<topic> [--json]
dlnet example open <field>/<topic> --to <dir> [--name N] [--git]
                                   [--github create|<owner>/<name>] [--private|--public] [--json]
                                   [--jupyter [--no-browser] [--port N] [--ip 127.0.0.1]]
dlnet example data <field>/<topic> [--to <dir>] [--json]
dlnet example check <path> [--json]
dlnet example run <path> [--out <ipynb>] [--timeout N] [--json]

`run` executes `example.ipynb` when the folder has one and the Jupyter packages are there, else
`example.py` as a script (an opened example has no notebook, the installed program no Jupyter).
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import ports
from .cli_util import CliError
from .gitops import GhError, GitError
from .gitops.repo import as_cli_error
from .notebook import catalog, check, data_fetch, open_project, runner, sync


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "example",
        help="built-in example notebooks: list, show, open into your own folder, fetch data, check, run",
    )
    p.add_argument(
        "action",
        choices=["list", "show", "open", "data", "check", "run"],
        help="example action to perform",
    )
    p.add_argument(
        "target",
        nargs="?",
        help="show/open/data: <field>/<topic>; check/run: path to an example folder (run: or a .ipynb)",
    )
    p.add_argument("--to", dest="dest", help="open/data: destination folder (outside DLNet)")
    p.add_argument("--name", help="open: project name (default: topic name)")
    p.add_argument(
        "--git", action="store_true", help="open: initialize git repository via dlnet.gitops"
    )
    p.add_argument(
        "--github",
        help="open: create or link a GitHub repository (`create` or `<owner>/<name>`) via dlnet.gitops",
    )
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--public", action="store_true", help="open --github: public repo (default)")
    vis.add_argument("--private", action="store_true", help="open --github: private repo")
    p.add_argument(
        "--jupyter",
        action="store_true",
        help="open: after opening, start `jupyter lab` with the lab folder as its root (needs `pip install jupyterlab`)",
    )
    p.add_argument(
        "--no-browser", action="store_true", help="open --jupyter: do not open a browser tab"
    )
    p.add_argument(
        "--port",
        type=int,
        action=ports.PortAction,
        help="open --jupyter: port of the Jupyter server",
    )
    p.add_argument(
        "--ip",
        help="open --jupyter: address to bind (default 127.0.0.1; any other address is exposed to the network)",
    )
    p.add_argument("--out", help="run: path to write the executed .ipynb")
    p.add_argument(
        "--timeout", type=int, default=600, help="run: timeout of one notebook cell in seconds"
    )
    p.add_argument("--json", action="store_true", help="print JSON output")


_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _jupyter_command() -> list[str]:
    """`jupyter lab` from PATH, else `python -m jupyterlab` of this interpreter, else E-JUPYTER-MISSING."""
    exe = shutil.which("jupyter")
    if exe:
        return [exe, "lab"]
    if not getattr(sys, "frozen", False) and importlib.util.find_spec("jupyterlab") is not None:
        return [sys.executable, "-m", "jupyterlab"]
    raise CliError(
        "jupyter lab is not installed; run: pip install jupyterlab",
        error_id="E-JUPYTER-MISSING",
    )


def _launch_jupyter(args: Any, cmd: list[str], root: Path) -> int:
    ip = args.ip or "127.0.0.1"
    cmd = [*cmd, f"--ServerApp.root_dir={root}", f"--ip={ip}"]
    if args.port is not None:
        cmd.append(f"--port={args.port}")
    if args.no_browser:
        cmd.append("--no-browser")
    if ip not in _LOOPBACK:
        print(
            f"warning: Jupyter binds {ip}, which other machines on the network can reach",
            file=sys.stderr,
        )
    try:
        return int(subprocess.call(cmd, cwd=str(root)))
    except KeyboardInterrupt:
        return 130


def _need(args: Any, what: str) -> str:
    if not args.target:
        raise CliError(f"example {args.action} needs {what}", error_id="E-ARGS-INVALID")
    return str(args.target)


def _cmd_list(args: Any) -> int:
    entries = [e.summary() for e in catalog.list_examples()]
    if args.json:
        print(json.dumps(entries, indent=2))
    else:
        for row in entries:
            print(f"{row['id']:36} {row['title']} ({row['runtime_cpu'] or row['status']})")
    return 0


def _cmd_show(args: Any) -> int:
    target = _need(args, "<field>/<topic>")
    try:
        info = catalog.show_example(target)
    except KeyError:
        raise CliError(f"unknown example {target!r}", error_id="E-NOT-FOUND") from None
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(info["readme"], end="")
    return 0


def _cmd_open(args: Any) -> int:
    target = _need(args, "<field>/<topic>")
    if not args.jupyter and (args.no_browser or args.port is not None or args.ip):
        raise CliError("--no-browser, --port and --ip need --jupyter", error_id="E-ARGS-INVALID")
    jupyter_cmd = _jupyter_command() if args.jupyter else None  # fail before copying anything
    visibility = "private" if args.private else "public"
    ws = os.environ.get("DLNET_WORKSPACE")
    try:
        res = open_project.open_example(
            target,
            args.dest,
            name=args.name,
            git=bool(args.git),
            github=args.github,
            visibility=visibility,
            workspace_root=ws,
        )
    except KeyError:
        raise CliError(f"unknown example {target!r}", error_id="E-NOT-FOUND") from None
    except FileExistsError as exc:
        raise CliError(str(exc), error_id="E-EXISTS") from None
    except ValueError as exc:
        raise CliError(str(exc), error_id="E-PATH-REFUSED") from None
    except (GitError, GhError) as exc:
        raise as_cli_error(exc) from None
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"opened {res['example_id']} -> {res['dest']}", flush=True)
    if jupyter_cmd:
        return _launch_jupyter(args, jupyter_cmd, Path(res["dest"]))
    return 0


def _cmd_data(args: Any) -> int:
    target = _need(args, "<field>/<topic>")
    dest = Path(args.dest) if args.dest else Path.cwd() / "data"
    try:
        res = data_fetch.fetch_example_data(target, dest=dest)
    except KeyError:
        raise CliError(f"unknown example {target!r}", error_id="E-NOT-FOUND") from None
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"prepared {res['example_id']} data: {res.get('path') or res.get('dest')}")
    return 0


def _cmd_check(args: Any) -> int:
    target = Path(_need(args, "an example folder"))
    report = check.check_example(target)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "FAILED"
        print(f"check {target}: {status}")
        for err in report["errors"]:
            print(f"  - {err}")
    return 0 if report["ok"] else 1


def _cmd_run(args: Any) -> int:
    target = Path(_need(args, "an example folder or .ipynb"))
    path, script = target, target / "example.py"
    if target.is_dir():
        path = target / "example.ipynb" if (target / "example.ipynb").is_file() else script
    if not path.is_file():
        raise CliError(f"no such file: {path}", error_id="E-FILE-MISSING")
    if path != script:
        try:
            res = runner.run_notebook(path, out_path=args.out, timeout=int(args.timeout))
        except sync.MissingNotebookExtra as exc:
            if not script.is_file():
                raise CliError(str(exc), error_id="E-NOTEBOOK-EXTRA") from None
            print(f"note: {exc}\nnote: running {script} as a script", file=sys.stderr)
            path = script
    if path == script:
        res = runner.run_script(script, to_stderr=args.json)
    if args.json:
        print(json.dumps(res, indent=2))
    elif res["ok"]:
        cells = f"{res['cells_executed']} cells in " if path != script else ""
        print(f"run {path}: OK ({cells}{res['duration_s']}s)")
    else:
        print(f"run {path}: FAILED ({res['error']})")
    return 0 if res["ok"] else 1


def run(args: Any) -> int:
    handlers = {
        "list": _cmd_list,
        "show": _cmd_show,
        "open": _cmd_open,
        "data": _cmd_data,
        "check": _cmd_check,
        "run": _cmd_run,
    }
    return handlers[args.action](args)
