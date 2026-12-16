"""`dlnet plugins`: the domain plugins and what each one reads, learns and keeps whole when it splits.

    dlnet plugins [--json]

The table is generated from the plugin registry (the class attributes `formats`, `tasks`,
`split_unit`, `metric_keys`), and so is doc/plugins.md, so the documentation cannot drift from
the code.
"""

from __future__ import annotations

import json

from . import plugins


def describe() -> list[dict]:
    """One record per registered plugin, in registry order."""
    return [
        {
            "name": p.name,
            "formats": list(p.formats),
            "tasks": list(p.tasks),
            "split_unit": p.split_unit,
            "metrics": list(p.metric_keys),
            "summary": " ".join((type(p).__doc__ or "").split()),
        }
        for p in plugins._registry().values()
    ]


def table_md() -> str:
    rows = [
        f"| `{d['name']}` | {', '.join(f'`{f}`' for f in d['formats'])} | {', '.join(d['tasks'])} "
        f"| {d['split_unit']} | {', '.join(d['metrics'])} |"
        for d in describe()
    ]
    head = "| plugin | file formats | tasks | split unit | metrics |\n|---|---|---|---|---|"
    return "\n".join([head, *rows]) + "\n"


def add_parser(sub):
    p = sub.add_parser(
        "plugins",
        help="list the domain plugins: file formats, tasks, split unit and metrics",
    )
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")


def run(args) -> int:
    if args.json:
        print(json.dumps(describe(), indent=2))
    else:
        print(table_md(), end="")
    return 0
