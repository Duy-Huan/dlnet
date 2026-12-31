"""`dlnet plot`: list and render figures (SVG or PDF) from existing DLNet runs.

dlnet plot list [--json]
dlnet plot show <name> --run R [--out F] [--json]
"""

from __future__ import annotations

import json
from typing import Any

from dlnet.cli_util import CliError

from . import PLOTS, list_plots, render_from_run


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "plot",
        help="list or render SVG comparison and diagnostic plots from an existing run",
    )
    p.add_argument(
        "action",
        choices=["list", "show"],
        help="list available plots or render one plot from a run folder",
    )
    p.add_argument("name", nargs="?", help="show: plot name (see `dlnet plot list`)")
    p.add_argument("--run", dest="run_dir", help="show: run folder containing leaderboard.json")
    p.add_argument("--out", help="show: output file, .svg or .pdf (omit to print SVG to stdout)")
    p.add_argument("--json", action="store_true", help="print JSON metadata instead of plain text")


def run(args: Any) -> int:
    if args.action == "list":
        rows = list_plots()
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                tag = "run" if r["from_run"] else "python"
                print(f"{r['name']:<20} [{r['group']:<11} | {tag:<6}]  {r['summary']}")
        return 0

    if not args.name:
        raise CliError(
            "plot show needs a plot name (see `dlnet plot list`)", error_id="E-ARGS-INVALID"
        )
    if args.name not in PLOTS:
        raise CliError(
            f"unknown plot {args.name!r}; run `dlnet plot list` to see available names",
            error_id="E-ARGS-INVALID",
        )
    if not args.run_dir:
        raise CliError("plot show needs --run <run_folder>", error_id="E-ARGS-INVALID")

    fig = render_from_run(args.name, args.run_dir)
    if args.out:
        saved = fig.save(args.out)
        if args.json:
            print(
                json.dumps(
                    {
                        "name": args.name,
                        "out": str(saved),
                        "caption": fig.caption,
                        "data": fig.data(),
                    },
                    indent=2,
                )
            )
        else:
            print(f"{saved}\n{fig.caption}")
    else:
        print(fig.svg)
    return 0
