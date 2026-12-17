"""`dlnet example`: list, show, open, data, check, and run DLNet example notebooks.

dlnet example list [--json]
dlnet example show <field>/<topic> [--json]
dlnet example open <field>/<topic> --to <dir> [--name N] [--git]
                                   [--github create|<owner>/<name>] [--private|--public] [--json]
dlnet example data <field>/<topic> [--to <dir>] [--json]
dlnet example check <path> [--json]
dlnet example run <path> [--out <ipynb>] [--timeout N] [--json]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .cli_util import CliError
from .notebook import catalog, check, data_fetch, open_project, runner, sync
from .notebook.gitops_bridge import GitOpsUnavailableError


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
        help="show/open/data: <field>/<topic>; check/run: path to an example folder or .ipynb",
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
    p.add_argument("--out", help="run: path to write the executed .ipynb")
    p.add_argument("--timeout", type=int, default=600, help="run: per-cell timeout in seconds")
    p.add_argument("--json", action="store_true", help="print JSON output")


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
    except GitOpsUnavailableError as exc:
        raise CliError(str(exc), error_id="E-GITOPS-UNAVAILABLE") from None
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"opened {res['example_id']} -> {res['dest']}")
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
    nb_path = target / "example.ipynb" if target.is_dir() else target
    try:
        res = runner.run_notebook(nb_path, out_path=args.out, timeout=int(args.timeout))
    except sync.MissingNotebookExtra as exc:
        raise CliError(str(exc), error_id="E-NOTEBOOK-EXTRA") from None
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if res["ok"]:
            print(f"run {nb_path}: OK ({res['cells_executed']} cells in {res['duration_s']}s)")
        else:
            print(f"run {nb_path}: FAILED ({res['error']})")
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
