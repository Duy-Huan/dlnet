"""`dlnet novelty`: is this network known already?

    dlnet novelty runs/a/top1_resmlp            one package
    dlnet novelty runs/a [--rank 2]             every design of a run folder (or one rank)
    dlnet novelty runs/a --json                 the same, as JSON

Compares the design with the zoo presets and family recipes, the paper cards, the stored runs of the
workspace and a meta store, and says what it is nearest to, how far, which ops and op pairs were not
seen in those sources, and what was not checked (the literature never is). It never says that a
design is new. The index is kept in the workspace (`novelty/index.json`) and rebuilt per source when
what it reads changes; the time it takes is printed on stderr. See doc/user-guide.md.
"""

from __future__ import annotations

import json
import sys

from . import novelty
from .cli_util import WORKSPACE_HELP, positive_int, workspace_default


def add_parser(sub):
    p = sub.add_parser("novelty", help="is this network known already? nearest known designs, distances, ops "
                       "and op pairs not seen in the checked sources, and what was not checked "
                       "(the literature is never searched)")  # fmt: skip
    p.add_argument(
        "target",
        help="a package folder or a run folder of `dlnet design` (a run folder: every design)",
    )
    p.add_argument("--workspace", default=workspace_default(), help=WORKSPACE_HELP)
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--rank", type=positive_int, help="a run folder: only the design of this rank")
    p.add_argument(
        "--meta-store", help="a meta store (jsonl) whose stored candidates are checked too"
    )
    p.add_argument("--papers", help="folder of paper cards (default: papers/ of the workspace)")
    p.add_argument(
        "--top", type=positive_int, default=novelty.TOP, help="nearest designs listed per design"
    )
    return p


def run(args) -> int:
    try:
        res = novelty.check_target(args.workspace, args.target, rank=args.rank,
                                   meta_store=args.meta_store, papers=args.papers, top=args.top)  # fmt: skip
    except (ValueError, OSError, KeyError, TypeError) as e:
        print(f"dlnet novelty: {e}", file=sys.stderr)
        return 2
    seconds = res.pop("_seconds")
    built = ", ".join(res.pop("_rebuilt")) or "nothing"
    print(
        f"[novelty] index of {args.workspace}: rebuilt {built} in {seconds:.1f} s", file=sys.stderr
    )
    if args.json:
        print(json.dumps(res, indent=1, sort_keys=True, default=str))
        return 0
    for d in res["designs"]:
        print(f"# {d['name']}\n")
        print(novelty.markdown(d["novelty"]))
    return 0
