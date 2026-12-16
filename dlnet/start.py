"""`dlnet start`: a guided first run that ends at a ranked leaderboard.

Four steps, plain text, no prompts (it works over SSH, in a container and in a script):
1 health checks (`dlnet doctor`, a failure stops with its fix), 2 the data (yours, or a built-in
synthetic sample of the plugin you name: nothing is downloaded), 3 a `dlnet design` run, 4 the
Top-K and what to run next. The sample run uses a light search so it finishes in about a minute.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .cli_util import EXIT_FAIL, EXIT_OK, budget_arg, logs_to_stderr

SAMPLE_BUDGET, OWN_BUDGET = "1m", "5m"
SAMPLE_SEARCH = [
    "--per-family",
    "2",
    "--zoo",
    "4",
    "--evolve",
    "0",
]  # light: a sample is not a study


def add_parser(sub):
    from .samples import SAMPLES

    p = sub.add_parser(
        "start",
        help="guided first run: checks, data (yours or a built-in sample), a design, the Top-K",
    )
    p.add_argument("-d", "--data", help="your data file (omit it to run on a built-in sample)")
    p.add_argument("-t", "--target", help="label column of a CSV given with --data")
    p.add_argument("--sample", default="tabular", choices=sorted(SAMPLES),
                   help="the built-in sample to run on when --data is not given (default tabular)")  # fmt: skip
    p.add_argument(
        "-o", "--out", default="dlnet_start", help="folder for the sample data and the run"
    )
    p.add_argument("-b", "--budget", type=budget_arg, help="budget of the run (default: 1m for a sample, 5m for your data)")  # fmt: skip
    p.add_argument(
        "--json",
        action="store_true",
        help="print the result as JSON on stdout (steps go to stderr)",
    )
    return p


def _say(args, text: str = "") -> None:
    """A step line: stdout for people, stderr when `--json` keeps stdout for the result."""
    print(text, file=sys.stderr if args.json else sys.stdout)


def _health(args) -> bool:
    from . import doctor

    checks = doctor.run_checks(smoke=False, offline=True)
    _say(args, "[1/4] checking this machine (dlnet doctor)")
    for c in checks:
        if c["status"] != "ok":
            _say(
                args,
                f"      [{c['status']}] {c['name']}: {c['detail']}\n             fix: {c['fix']}",
            )
    failed = [c for c in checks if c["status"] == "fail"]
    if failed:
        _say(args, "      fix the failed checks above, then run `dlnet start` again")
    else:
        _say(
            args,
            "      ok" if all(c["status"] == "ok" for c in checks) else "      ok, with warnings",
        )
    return not failed


def _data(args) -> tuple[Path, str | None, str, str]:
    """(path, target, description, plugin name) of the data this run uses."""
    from . import plugins, samples
    from .cli_tools import check_design_inputs

    out = Path(args.out)
    if args.data:
        check_design_inputs(args)  # the same early checks as `design`
        path, target = Path(args.data), args.target
        return path, target, f"your file {path}", plugins.route(str(path)).name
    s = samples.make(args.sample, out / "sample")
    return s.path, s.target, f"built-in sample: {s.what} ({s.path})", s.plugin


def run(args) -> int:
    from . import cli

    _say(args, "dlnet start: from data to a ranked result in a few minutes\n")
    if not _health(args):
        return EXIT_FAIL
    path, target, what, plugin = _data(args)
    sample = not args.data
    budget = args.budget or (SAMPLE_BUDGET if sample else OWN_BUDGET)
    _say(
        args,
        f"\n[2/4] data: {what}\n      plugin: {plugin} (picked from the file; `--plugin` overrides it in `dlnet design`)",
    )
    _say(args, f"\n[3/4] designing: budget {budget}"
         + (", light search for a sample" if sample else "") + " (progress on stderr)")  # fmt: skip
    out = Path(args.out) / "run"
    argv = ["design", "--data", str(path), "--budget", budget, "--topk", "2" if sample else "3",
            "--out", str(out), *(SAMPLE_SEARCH if sample else [])]  # fmt: skip
    if target:
        argv += ["--target", target]
    with logs_to_stderr(True):  # the design progress is stderr, stdout carries the steps / the JSON
        rc = cli.main(argv)
    if rc != 0:
        return rc
    board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
    _results(args, board, out, path, target)
    if args.json:
        print(json.dumps({"plugin": plugin, "sample": sample, "data": str(path), "out": str(out),
                          "budget": budget, "metric": board.get("metric"), "top_k": board["top_k"],
                          "verdict": board.get("verdict")}, indent=2, default=str))  # fmt: skip
    return EXIT_OK


def _results(args, board: dict, out: Path, path: Path, target: str | None) -> None:
    _say(args, f"\n[4/4] results ({board.get('metric')}, higher is better unless it is an error)")
    for r in board["top_k"]:
        test = r.get("test")
        test = test.get("score") if isinstance(test, dict) else test
        _say(args, f"      rank {r['rank']}: {r['name']:<28} validation {r['val_mean']:.4f} "
                   f"(+/- {r['val_noise']:.4f})  test {test}  {r['params']:,} parameters")  # fmt: skip
    v = board.get("verdict") or {}
    if v:
        _say(args, "      verdict: " + ("beats" if v.get("beats_reference") else "does not clearly beat")
             + f" the best classical baseline ({v.get('best_reference')}); read leaderboard.md for the noise")  # fmt: skip
    _say(
        args,
        f"      full report: {out / 'leaderboard.md'}; the best network as PyTorch: {out}/top1_*/model.py",
    )
    tgt = f" --target {target}" if target else ""
    _say(args, "\nnext:")
    _say(args, f"  dlnet design --data {path}{tgt} --budget 10m --out {Path(args.out) / 'run10m'}")
    _say(args, "  dlnet design --data YOUR_FILE --target YOUR_LABEL_COLUMN")
    _say(args, "  dlnet ui          # the dashboard, to read and compare runs")
