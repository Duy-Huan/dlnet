"""`dlnet pack`: a folder (and zip) a reviewer can check with one command (v2.17.0).

    dlnet pack runs/ip --out pack/ip --zip       a design run, a study or benchmark name, or an experiment id (E012)
    dlnet pack verify pack/ip --data cube.mat    check: hashes, data, split, re-evaluation, retraining
    dlnet pack verify pack/ip.zip --quick        the zip works too; --quick skips retraining

See `dlnet/pack.py` (what is in the pack) and `dlnet/pack_verify.py` (the checks and tolerances).
One flat command, so the dashboard's Commands page draws the same form.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import pack, pack_verify
from .cli_util import WORKSPACE_HELP, command_line, workspace_default
from .service import ServiceError


def add_parser(sub):
    p = sub.add_parser("pack", help="write one folder (and zip) with everything behind a result, that a "
                       "reviewer can check with one command: `dlnet pack verify DIR` (also in the dashboard and as an MCP tool)")  # fmt: skip
    p.add_argument("targets", nargs="+", metavar="target",
                   help="a run folder of `dlnet design`, a study or a benchmark (name or folder), an experiment id (E012); "
                   "or `verify DIR` (or a .zip) to check a pack")  # fmt: skip
    p.add_argument("-o", "--out", help="the new folder of the pack (a .zip next to it with --zip)")
    p.add_argument(
        "--zip",
        action="store_true",
        help="also write OUT.zip (no links, names that open on Windows)",
    )
    p.add_argument("--with-data", action="store_true", help="put the data files in the pack "
                   "(default: only their hashes, shape and how to load them)")  # fmt: skip
    p.add_argument("--data", action="append", default=[], metavar="FILE",
                   help="pack: where a data file is, when it is not where the run read it; "
                   "verify: the reviewer's data file or folder (repeat for several)")  # fmt: skip
    p.add_argument("--workspace", default=workspace_default(), help=WORKSPACE_HELP)
    p.add_argument("--project", default=".", help="an experiment id: a folder of its research project (default: .)")  # fmt: skip
    p.add_argument("--quick", action="store_true", help="verify: hashes, data, split and re-evaluation only, no retraining")  # fmt: skip
    p.add_argument(
        "--device", default="cpu", help="verify: cpu (default; repeatable bit for bit) | cuda"
    )
    p.add_argument("--report", metavar="FILE", help="verify: also write the report as JSON to FILE")
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    return p


def run(args) -> int:
    targets = list(args.targets)
    say = lambda text: print(text, file=sys.stderr, flush=True)
    if targets[0] == "verify":
        if len(targets) != 2:
            raise ServiceError(
                "usage: dlnet pack verify DIR [--data FILE] [--quick]", error_id="E-ARGS-INVALID"
            )
        import zipfile

        try:
            report = pack.verify(
                targets[1], data=args.data, quick=args.quick, device=args.device, say=say
            )
        except (pack_verify.PackError, zipfile.BadZipFile) as e:
            raise ServiceError(str(e), error_id="E-ARGS-INVALID") from None
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report, indent=1) if args.json else pack_verify.format_report(report))
        return pack_verify.exit_code(report)
    if len(targets) != 1 or not args.out:
        raise ServiceError(
            "usage: dlnet pack TARGET --out DIR [--zip] [--with-data] [--data FILE]",
            error_id="E-ARGS-INVALID",
        )
    res = pack.build(
        targets[0],
        args.out,
        workspace=args.workspace,
        project=args.project,
        data=args.data,
        with_data=args.with_data,
        zip_it=args.zip,
        say=say,
    )
    if args.json:
        print(json.dumps(res, indent=1))
    else:
        print(
            f"pack of {res['kind']} {res['name']}: {res['files']} files in {res['out']}"
            + (f"\nzip: {res['zip']}" if res["zip"] else "")
            + (f"\n{res['notice']}" if res["notice"] else "")
            + f"\ncheck it with: {command_line('dlnet', 'pack', 'verify', res['out'])}"
        )
    return 0
