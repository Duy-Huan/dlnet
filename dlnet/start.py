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

from . import jsonsafe
from .cli_util import EXIT_FAIL, EXIT_OK, budget_arg, command_line, logs_to_stderr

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


def health() -> list[dict]:
    """The checks of step 1 (`dlnet doctor`, offline, no smoke run): the dashboard shows the same."""
    from . import doctor

    return doctor.run_checks(smoke=False, offline=True)


def failed_checks(checks: list[dict]) -> list[dict]:
    """The checks that stop a first run; a warning never does."""
    return [c for c in checks if c["status"] == "fail"]


def health_verdict(checks: list[dict]) -> str:
    """`failed`, `ok` or `ok, with warnings`: the words of step 1."""
    if failed_checks(checks):
        return "failed"
    return "ok" if all(c["status"] == "ok" for c in checks) else "ok, with warnings"


def _health(args) -> bool:
    checks = health()
    _say(args, "[1/4] checking this machine (dlnet doctor)")
    for c in checks:
        if c["status"] != "ok":
            _say(
                args,
                f"      [{c['status']}] {c['name']}: {c['detail']}\n             fix: {c['fix']}",
            )
    verdict = health_verdict(checks)
    if verdict == "failed":
        _say(args, "      fix the failed checks above, then run `dlnet start` again")
    else:
        _say(args, f"      {verdict}")
    return verdict != "failed"


def proposal(sample: bool, budget: str | None = None) -> dict:
    """What step 3 runs: the budget (the user's, else 1m for a sample and 5m for own data), the
    Top-K and, for a sample, the light search flags. `dlnet start` and the dashboard share it."""
    return {
        "sample": sample,
        "budget": budget or (SAMPLE_BUDGET if sample else OWN_BUDGET),
        "topk": 2 if sample else 3,
        "search": list(SAMPLE_SEARCH) if sample else [],
    }


def design_argv(plan: dict, path: Path, target: str | None, out: Path) -> list[str]:
    """The `dlnet design` command line (without the program) of a proposal."""
    argv = ["design", "--data", str(path), "--budget", plan["budget"], "--topk", str(plan["topk"]),
            "--out", str(out), *plan["search"]]  # fmt: skip
    return argv + ["--target", target] if target else argv


def sample_catalog() -> list[dict]:
    """The built-in samples, `[{"plugin", "what"}]`, sorted by plugin (what `--sample` accepts)."""
    import tempfile

    from . import samples

    with tempfile.TemporaryDirectory(prefix="dlnet-samples-") as tmp:
        return [
            {"plugin": n, "what": samples.make(n, Path(tmp) / n).what}
            for n in sorted(samples.SAMPLES)
        ]


def resolve_data(
    data: str | None, target: str | None, sample: str, folder: Path
) -> tuple[Path, str | None, str, str]:
    """(path, target, description, plugin name) of the data a run uses: your file (checked like
    `dlnet design` does) or the built-in `sample` written into `folder / "sample"`."""
    from types import SimpleNamespace

    from . import plugins, samples
    from .cli_tools import check_design_inputs

    if data:
        from . import importers

        check_design_inputs(SimpleNamespace(data=data, target=target, plugin="auto"))
        path = Path(data)
        sniffed = importers.sniff_for_start(path)
        if sniffed is not None:
            kind, summary = sniffed
            return path, target, f"your data {path} ({summary})", kind
        return path, target, f"your file {path}", plugins.route(str(path)).name
    s = samples.make(sample, folder / "sample")
    return s.path, s.target, f"built-in sample: {s.what} ({s.path})", s.plugin


PLUGIN_NOTE = "picked from the file; `--plugin` overrides it in `dlnet design`"


def plugin_meaning(plugin: str) -> str:
    """What the plugin does with this data, in a sentence: the task it learns, the formats it
    reads and the unit a split keeps whole (from the plugin's own `dlnet plugins` fields)."""
    from . import plugins

    p = plugins._registry()[plugin]  # every plugin fills the three fields (tests/test_start.py)
    return f"learns {', '.join(p.tasks)}; reads {', '.join(p.formats)}; a split keeps each {p.split_unit} whole"


def _data(args) -> tuple[Path, str | None, str, str]:
    return resolve_data(args.data, args.target, args.sample, Path(args.out))


def run(args) -> int:
    from . import cli

    _say(args, "dlnet start: from data to a ranked result in a few minutes\n")
    if not _health(args):
        return EXIT_FAIL
    path, target, what, plugin = _data(args)
    sample = not args.data
    plan = proposal(sample, args.budget)
    budget = plan["budget"]
    _say(
        args,
        f"\n[2/4] data: {what}\n      plugin: {plugin} ({PLUGIN_NOTE})\n"
        f"      it means: {plugin_meaning(plugin)}",
    )
    _say(args, f"\n[3/4] designing: budget {budget}"
         + (", light search for a sample" if sample else "") + " (progress on stderr)")  # fmt: skip
    out = Path(args.out) / "run"
    argv = design_argv(plan, path, target, out)
    with logs_to_stderr():  # the design progress is stderr, stdout carries the steps / the JSON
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
        _say(args, f"      rank {r['rank']}: {r['name']:<28} validation {jsonsafe.score_text(r['val_mean'])} "
                   f"(+/- {jsonsafe.score_text(r['val_noise'])})  test {test}  {r['params']:,} parameters")  # fmt: skip
    v = board.get("verdict") or {}
    if v:
        from . import paired

        _say(args, "      verdict: " + ("beats" if v.get("beats_reference") else "does not clearly beat")
             + f" the best classical baseline ({v.get('best_reference')}); leaderboard.md has the reason")  # fmt: skip
        for line in paired.verdict_lines(v):  # on the samples both share, with the interval
            _say(args, f"        {line}")
    _say(
        args,
        f"      full report: {out / 'leaderboard.md'}; the best network as PyTorch: {out}/top1_*/model.py",
    )
    tgt = ["--target", target] if target else []
    _say(args, "\nnext:")
    longer = [
        "dlnet",
        "design",
        "--data",
        path,
        *tgt,
        "--budget",
        "10m",
        "--out",
        Path(args.out) / "run10m",
    ]
    _say(args, "  " + command_line(*longer))
    _say(args, "  dlnet design --data YOUR_FILE --target YOUR_LABEL_COLUMN")
    _say(args, "  dlnet ui          # the dashboard, to read and compare runs")
