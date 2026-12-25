"""`dlnet vendor`: copy the DLNet code a project uses into its `lib/` (experimental).

dlnet vendor add NAME... [--project DIR] [--force] [--json]     NAME: hsi.pca | nn.se | se | model <run>/<design>
dlnet vendor sync [--project DIR] [--json]
dlnet vendor check [--project DIR] [--json]                     exit 1 when a problem is an error
dlnet vendor update [--project DIR] [--force] [--json]          shows the diff, commits nothing
"""

from __future__ import annotations

import json

from ..cli_util import CliError
from . import VendorError, add, check, sync, update


def add_parser(sub) -> None:
    """Register the ``vendor`` subcommand on the main DLNet CLI parser."""
    p = sub.add_parser(
        "vendor",
        help="copy the DLNet code a project uses into its lib/ (experimental, DLNet is UNLICENSED)",
    )
    p.add_argument(
        "action",
        choices=["add", "sync", "check", "update"],
        help="add targets, vendor what scripts use, verify lib/, or refresh it from this DLNet",
    )
    p.add_argument(
        "names",
        nargs="*",
        help="add: toolbox function (hsi.pca), neural block (nn.se) or 'model <run>/<design>'",
    )
    p.add_argument("--project", default=".", help="project directory that holds lib/ (default: .)")
    p.add_argument("--force", action="store_true", help="add, update: overwrite hand-edited files")
    p.add_argument("--json", action="store_true", help="print output as JSON")


def _targets(names: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(names):
        if names[i] == "model" and i + 1 < len(names):
            out.append(f"model:{names[i + 1]}")
            i += 2
        else:
            out.append(names[i])
            i += 1
    return out


def _emit(res: dict, as_json: bool, lines: list[str]) -> None:
    print(json.dumps(res, indent=2) if as_json else "\n".join(lines))


def run(args) -> int:
    """Execute ``dlnet vendor``."""
    try:
        if args.action == "check":
            problems = check(args.project)
            if args.json:
                print(json.dumps([p.to_dict() for p in problems], indent=2))
            else:
                print("\n".join(str(p) for p in problems) or "vendor check: ok")
            return 1 if any(p.severity == "error" for p in problems) else 0
        if args.action == "sync":
            res = sync(args.project)
            _emit(
                res,
                args.json,
                [
                    f"vendored: {', '.join(res['added'])}"
                    if res["added"]
                    else f"vendor: up to date ({res['scanned_files']} files scanned)",
                    *(
                        f"warning: not read, what it uses is not vendored: {f}"
                        for f in res["unread"]
                    ),
                ],
            )
            return 0
        if args.action == "update":
            res = update(args.project, force=args.force)
            lines = [f"updated: {rel}\n{res['diffs'][rel]}" for rel in res["updated"]]
            lines += [f"removed: {rel}" for rel in res["removed"]]
            _emit(res, args.json, lines or ["vendor: up to date"])
            return 0
        if not args.names:
            raise CliError("vendor add needs at least one name", error_id="E-ARGS-INVALID")
        res = add(args.project, _targets(args.names), force=args.force)
        _emit(
            res,
            args.json,
            [
                f"vendored: {', '.join(res['targets'])}",
                f"files: {len(res['files'])} in lib/",
                f"requirements ({res['requirements_file']}): {', '.join(res['requirements'])}",
            ],
        )
        return 0
    except VendorError as exc:
        raise CliError(str(exc), error_id="E-INPUT-INVALID") from None
