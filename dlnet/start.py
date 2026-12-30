"""`dlnet start`: a guided first run that ends at a ranked leaderboard.

Four steps, plain text, no prompts (it works over SSH, in a container and in a script):
1 health checks (`dlnet doctor`, a failure stops with its fix), 2 the data (yours, or a built-in
synthetic sample of the plugin you name: nothing is downloaded) and what was understood of them,
3 a `dlnet design` run, 4 what came out and what to run next. The sample run uses a light search so it
finishes in about a minute.

The sentences of step 2 are made in dlnet/understood.py from the data the design has loaded (a hook of
dlnet/design_run.py), those of step 4 in dlnet/start_results.py, the words in dlnet/plain_words.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .cli_util import EXIT_FAIL, EXIT_OK, CliError, budget_arg, command_line, logs_to_stderr

SAMPLE_BUDGET, OWN_BUDGET = "1m", "5m"
SAMPLE_SEARCH = [
    "--per-family",
    "2",
    "--zoo",
    "4",
    "--evolve",
    "0",
]  # light: a sample is not a study


TASK_CHOICES = ("classification", "regression", "multilabel", "denoising", "deblurring", "super_resolution", "fusion")  # fmt: skip


def add_parser(sub):
    from .samples import SAMPLES

    p = sub.add_parser(
        "start",
        help="guided first run: checks, data (yours or a built-in sample), a design, the Top-K",
    )
    p.add_argument(
        "-d", "--data", help="your data, a file or a folder (omit it to run on a built-in sample)"
    )
    p.add_argument("-t", "--target", help="the column of a table (CSV, Excel, Parquet) to predict")
    p.add_argument("--plugin", default="auto",
                   help="read the data as this kind instead of the one found, for example image_restoration "
                        "(`dlnet plugins` lists them)")  # fmt: skip
    p.add_argument("--task", choices=TASK_CHOICES, help="what to learn when the data allow several things, for example denoising, or "
                                  "regression for a column of a few whole numbers")  # fmt: skip
    p.add_argument(
        "--time", help="date column of a table: learn from the older rows, test on the newest"
    )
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
    print(
        text,
        file=sys.stderr if args.json else getattr(args, "stdout", None) or sys.stdout,
        flush=True,
    )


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


def design_argv(
    plan: dict, path: Path, target: str | None, out: Path, asked: dict | None = None
) -> list[str]:
    """The `dlnet design` command line (without the program) of a proposal. `asked`: --plugin, --task and
    --time as the user gave them."""
    argv = ["design", "--data", str(path), "--budget", plan["budget"], "--topk", str(plan["topk"]),
            "--out", str(out), *plan["search"], *_options(asked or {})]  # fmt: skip
    return argv + ["--target", target] if target else argv


def _options(asked: dict) -> list[str]:
    return [word for k, v in asked.items() if v for word in (f"--{k}", str(v))]


def _pictures(data) -> bool:
    """Photos (one, or a folder with some), and no cube of a spectral camera."""
    from .start_results import PICTURES

    path = Path(data or "")
    if data and path.is_dir():
        return any(p.suffix.lower() in PICTURES for p in path.rglob("*"))
    return path.suffix.lower() in PICTURES


def asked_of(args) -> dict:
    """The choices the user made: {"plugin", "task", "time"} without the ones left to DLNet."""
    given = {k: getattr(args, k, None) for k in ("plugin", "task", "time")}
    if given["task"] in ("denoising", "deblurring") and given["plugin"] in (None, "auto"):
        given["plugin"] = "image_restoration"  # nothing else learns that
    if (
        given["task"] == "super_resolution"
        and given["plugin"] in (None, "auto")
        and _pictures(args.data)
    ):
        given["plugin"] = "image_restoration"  # hsi_sr is for cubes
    return {k: v for k, v in given.items() if v and v != "auto"}


def sample_catalog() -> list[dict]:
    """The built-in samples, `[{"plugin", "what"}]`, sorted by plugin (what `--sample` accepts)."""
    import tempfile

    from . import samples

    with tempfile.TemporaryDirectory(prefix="dlnet-samples-") as tmp:
        return [
            {"plugin": n, "what": samples.make(n, Path(tmp) / n).what}
            for n in sorted(samples.SAMPLES)
        ]


def _blur_is_open(path: Path) -> None:
    """Deblurring needs the kind of blur, an option of `dlnet design`: say it with a complete command."""
    run = command_line("dlnet", "design", "--data", path, "--plugin", "image_restoration", "--task", "deblurring",
                       "--degrade", "gauss")  # fmt: skip
    raise CliError(f"to learn to undo blur, DLNet has to know which blur: out of focus (gauss) or moved (motion). "
                   f"For the first run: {run}", error_id="E-OPTION-VALUE")  # fmt: skip


def _missing_target(path: Path, asked: dict) -> None:
    """A table without `--target`: say it before anything runs, with the command to run again."""
    from . import importers
    from .cli_tools import name_some
    from .importers import tables

    if path.suffix.lower() not in TABLES or asked.get("plugin", "tabular") != "tabular":
        return
    if (
        path.suffix.lower() in tables.CSV_EXTS
        and importers._needs_import(path, asked.get("plugin", "auto"))[0]
    ):
        return  # a CSV of texts: the label column is found
    columns, df = tables.read_table_preview(path)
    dates = tables.detect_date_columns(df)
    last = next((c for c in reversed(columns) if c not in dates), columns[-1])
    again = command_line("dlnet", "start", "--data", path, "--target", last, *_options(asked))
    raise CliError(
        f"{path} is a table; DLNet has to know which column it should learn to predict. The columns: "
        f"{name_some(columns)}. If it is `{last}`, run: {again}", error_id="E-TARGET-MISSING",
    )  # fmt: skip


TABLES = (".csv", ".tsv", ".xlsx", ".xlsm", ".parquet", ".pq")


def resolve_data(
    data: str | None, target: str | None, sample: str, folder: Path, asked: dict | None = None
) -> tuple[Path, str | None, str, str]:
    """(path, target, description, plugin name) of the data a run uses: your file (checked like
    `dlnet design` does) or the built-in `sample` written into `folder / "sample"`. Nothing large is read."""
    from types import SimpleNamespace

    from . import importers, plugins, samples
    from .cli_tools import check_design_inputs

    if data:
        asked, path = asked or {}, Path(data)
        plugin = asked.get("plugin", "auto")
        if asked.get("task") == "deblurring" and path.exists():
            _blur_is_open(path)
        if path.is_file() and not target:
            _missing_target(path, asked)
        check_design_inputs(SimpleNamespace(data=data, target=target, plugin=plugin))
        sniffed = importers.sniff_for_start(path, plugin)
        if sniffed is not None:
            kind, summary = sniffed
            return path, target, f"your data {path} ({summary})", kind
        found = plugins.route(str(path)) if plugin == "auto" else plugins.get_plugin(plugin)
        return path, target, f"your file {path}", found.name
    s = samples.make(sample, folder / "sample")
    return s.path, s.target, f"built-in sample: {s.what} ({s.path})", s.plugin


PLUGIN_NOTE = "picked from the data; --plugin, --task and --time choose something else"


def look(path: Path, target: str | None, workspace: Path) -> dict | None:
    """What step 2 says, without a design run (the first run of the dashboard): the facts of
    dlnet/understood.py, or None for data that are too large to read while a page waits."""
    from . import cli, importers, plugins

    if importers._is_large_source(path, workspace):
        return None
    args = cli.build_parser().parse_args(
        design_argv(proposal(False), path, target, workspace / "unused")
    )
    with logs_to_stderr():
        importers.resolve_args(args, workspace=workspace)
        plugin = (
            plugins.route(args.data) if args.plugin == "auto" else plugins.get_plugin(args.plugin)
        )
        data = cli.prepare_data(plugin, args)
        return understand(plugin, data, plugin.profile(data), args.data, path, target, {})


def understand(
    plugin, data: dict, prof: dict, read_from: str, source: Path, target: str | None, asked: dict
) -> dict:
    """The facts of the loaded data, what the import had to say, and what else could be meant."""
    from . import core, importers, understood

    columns = 0
    if plugin.name == "tabular":
        names = importers.tables.read_table_preview(Path(read_from), nrows=5)[0]
        columns = len(names) - len(core.target_names(target or ""))
    f = understood.facts(plugin, data, prof, target, columns)
    f["read_from"], f["notes"] = str(read_from), importers.import_notes(read_from)
    choices = importers.read_origin(read_from).get("choices") or {}
    if "size_mismatch" in choices:
        f["notes"].append(
            f"the pictures have different sizes and were brought to {choices['size']}"
        )
    f["label_column"] = choices.get("target_column")
    f["other_meanings"] = understood.others(source, f, asked)
    return f


def _explain(args, f: dict, plan: dict, sample: bool) -> None:
    """The text of step 2 and the title of step 3."""
    from . import understood

    for line in understood.lines(f):
        _say(args, f"      {line}")
    note = "as you asked" if asked_of(args).get("plugin") else PLUGIN_NOTE
    _say(args, f"      {'read as':<12} {f['plugin']} ({note})")
    for text in f["notes"]:
        if "looks like a date" not in text:  # said below, with the command
            _say(args, f"      {'note':<12} {text}")
    if f["other_meanings"] and not sample:
        _say(args, "      if you meant something else:")
        for o in f["other_meanings"]:
            _say(args, f"        - {o['meaning']}:\n            {o['command']}")
    _say(args, f"\n[3/4] designing: budget {plan['budget']}"
         + (", light search for a sample" if sample else "") + " (progress on stderr)")  # fmt: skip


def _design(args, argv: list[str], path: Path, target: str | None, plan: dict) -> tuple[int, dict]:
    """(exit code, facts) of the design run; what it understood of the data is printed as soon as it has
    read them. An error goes up to `dlnet start`, which prints it once."""
    from . import cli, design_run

    seen: dict = {}

    def tell(plugin, data, prof, read_from):
        seen.update(understand(plugin, data, prof, read_from, path, target, asked_of(args)))
        _explain(args, seen, plan, not args.data)

    args.stdout = sys.stdout  # the progress of the design goes to stderr, these lines do not
    design_run.ON_DATA.append(tell)
    try:
        with logs_to_stderr():
            return cli._main(argv), seen
    finally:
        design_run.ON_DATA.remove(tell)


def run(args) -> int:
    from . import start_results

    _say(args, "dlnet start: from data to a ranked result in a few minutes\n")
    if not _health(args):
        return EXIT_FAIL
    asked = asked_of(args)
    _say(args, "\n[2/4] data: " + (str(args.data) if args.data else "a built-in sample"))
    path, target, what, plugin = resolve_data(
        args.data, args.target, args.sample, Path(args.out), asked
    )
    _say(args, f"      reading {what}")
    plan = proposal(not args.data, args.budget)
    out = Path(args.out) / "run"
    rc, facts = _design(args, design_argv(plan, path, target, out, asked), path, target, plan)
    if rc != 0:
        return rc
    board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
    said = _results(args, board, out, path, target, facts)
    if args.json:
        print(json.dumps({"plugin": plugin, "sample": not args.data, "data": str(path), "out": str(out),
                          "budget": plan["budget"], "metric": board.get("metric"), "top_k": board["top_k"],
                          "verdict": board.get("verdict"), "understood": facts,
                          "result": {k: said[k] for k in start_results.JSON_KEYS}, "next": said["next"]},
                         indent=2, default=str))  # fmt: skip
    return EXIT_OK


def _results(
    args, board: dict, out: Path, path: Path, target: str | None, facts: dict | None = None
) -> dict:
    """Step 4; returns what was said (`dlnet start --json`)."""
    from . import start_results

    said = start_results.summary(board, facts or {}, out)
    said["next"] = start_results.next_commands(
        board, facts or {}, out, path, target, asked_of(args), getattr(args, "budget", None),
        sample=not getattr(args, "data", path),
    )  # fmt: skip
    for line in start_results.lines(said, out):
        _say(args, line)
    return said
