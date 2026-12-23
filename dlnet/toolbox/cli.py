"""`dlnet toolbox`: inspect and search registered domain toolbox functions.

dlnet toolbox list [--domain DOMAIN] [--json]     DOMAIN: hsi | nn (the neural blocks of the zoo) | ...
dlnet toolbox doc NAME [--json]
dlnet toolbox search TEXT [--domain DOMAIN] [--json]
"""

from __future__ import annotations

import json

from ..cli_util import CliError
from . import describe, get, list_entries, search


def add_parser(sub) -> None:
    """Register the ``toolbox`` subcommand on the main DLNet CLI parser."""
    p = sub.add_parser(
        "toolbox",
        help="domain function toolboxes (HSI, neural blocks `nn`, ...): list, show docs, or search",
    )
    p.add_argument(
        "action",
        choices=["list", "doc", "search"],
        help="list registered functions, show documentation for one, or search by keyword",
    )
    p.add_argument(
        "target",
        nargs="?",
        help="doc: function name (e.g. hsi.sam, nn.se); search: keyword text",
    )
    p.add_argument("--domain", help="list, search: filter by toolbox domain (e.g. hsi, nn)")
    p.add_argument("--json", action="store_true", help="print output as JSON")


def _print_entries(entries, as_json: bool) -> None:
    if as_json:
        print(json.dumps([e.to_dict() for e in entries], indent=2, default=str))
        return
    if not entries:
        print("No toolbox functions matched.")
        return
    for e in entries:
        print(f"{e.name:28} [{e.domain}] {e.summary}")


def run(args) -> int:
    """Execute ``dlnet toolbox``."""
    if args.action == "list":
        _print_entries(list_entries(domain=args.domain), args.json)
        return 0
    if args.action == "doc":
        if not args.target:
            raise CliError("toolbox doc needs a function name", error_id="E-ARGS-INVALID")
        try:
            entry = get(args.target)
        except KeyError as exc:
            raise CliError(str(exc.args[0]), error_id="E-NOT-FOUND") from None
        if args.json:
            print(json.dumps(entry.to_dict(full=True), indent=2, default=str))
        else:
            print(describe(entry.name), end="")
        return 0
    if not args.target:
        raise CliError("toolbox search needs a search query", error_id="E-ARGS-INVALID")
    _print_entries(search(args.target, domain=args.domain), args.json)
    return 0
