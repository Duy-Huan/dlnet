"""Command line: dlnet design --data <file> [plugin options] --budget 5m --topk 3

Exit codes (defined once in dlnet/cli_util.py, listed in doc/cli.md): 0 ok, 1 a check or action
failed (doctor, selfcheck, paper, colab status), 2 usage or input error, 3 data error, 4 no valid
candidate, 5 budget exhausted before a Top-1. Errors raise `CliError` (a SystemExit with a message
and a code); `main()` prints the message once to stderr. Progress lines go to stderr (`log`), so
`--json` leaves stdout for the result only.
"""

from __future__ import annotations

import argparse
import errno
import os
import sys

from . import __version__
from .cli_util import (
    BUDGET_HELP,
    EXIT_FAIL,
    EXIT_INTERRUPTED,
    EXIT_PIPE,
    EXIT_USAGE,
    CliError,
    command_line,
    log,
    stdout_gone,
    utf8_output,
)
from .design_run import (  # noqa: F401 - the pipeline moved to design_run; names kept for callers
    _apply_cost_model,
    _budget_report,
    _build_folds,
    _warnings,
    design,
    parse_budget,
    parse_budget_mode,
    parse_rungs,
    prepare_data,
    torch_name,
)
from .errors import next_step


def run_script(path: str, argv: list[str]) -> int:
    """`python <path> <argv>` inside this process: the script's folder first on sys.path, its own
    argv and __main__, its exit code. The installed program (PyInstaller) has no separate python."""
    import runpy
    from pathlib import Path

    script = Path(path).resolve()
    if not script.is_file():
        print(f"run-script: no such file {path}", file=sys.stderr)
        return 2
    old_argv, old_path = sys.argv[:], sys.path[:]
    sys.argv = [str(script), *argv]
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            return e.code or 0
        print(e.code, file=sys.stderr)  # sys.exit("message"), as python does (BUG-097)
        return 1
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
    return 0


def selfcheck() -> int:
    """Prove the installation works: design Top-1 on a tiny synthetic CSV, check the package files."""
    import json
    import tempfile
    from pathlib import Path

    from .cli_tools import make_synthetic_csv

    with tempfile.TemporaryDirectory() as tmp:
        csv, out = make_synthetic_csv(Path(tmp) / "selfcheck.csv"), Path(tmp) / "out"
        argv = ["design", "--data", str(csv), "--target", "y", "--budget", "30s", "--topk", "1"]
        rc = main([*argv, "--per-family", "1", "--zoo", "4", "--evolve", "0", "--out", str(out)])
        if rc == EXIT_INTERRUPTED:  # Ctrl-C: main() has said so
            return rc
        ok = rc == 0
        if ok:
            board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
            pkg = next(out.glob("top1_*"))
            ok = bool(board["top_k"]) and all((pkg / f).exists() for f in ("model.py", "train.py"))
    print(f"selfcheck {'OK' if ok else 'FAILED'} (dlnet {__version__})")
    return 0 if ok else 1


def advisor_presets():
    from .advisor import PRESETS

    return PRESETS


def _paper_import(args) -> int:
    """`dlnet paper import`: draft a card from the authors' class and check it."""
    import json
    from pathlib import Path

    from . import paper, paper_import

    need = [k for k in ("official_root", "repo", "commit", "entry", "dims", "name", "out", "classes")
            if not getattr(args, k)]  # fmt: skip
    if need:
        raise CliError(
            "paper import needs " + ", ".join("--" + k.replace("_", "-") for k in need),
            error_id="E-PAPER-OPTION",
        )
    off = {"repo": args.repo, "commit": args.commit, "entry": args.entry}
    try:
        init = json.loads(args.init_args)
    except ValueError:
        init = None
    if not isinstance(init, dict):
        raise CliError(f"--init-args {args.init_args!r} is not a JSON object such as '{{\"depth\": 2}}'",
                       error_id="E-OPTION-VALUE")  # fmt: skip
    if init:
        off["init_args"] = init
    dims = [int(x) for x in args.dims.split(",") if x.strip().isdecimal()]
    if len(dims) != args.dims.count(",") + 1 or 0 in dims:
        raise CliError(f"--dims {args.dims!r}: use positive sizes separated by commas, such as 3,32,32",
                       error_id="E-OPTION-VALUE")  # fmt: skip
    try:
        text = paper_import.draft(
            off, args.official_root, args.kind, dims, args.name, args.classes, out_path=args.out
        )
    except paper_import.ImportUnsupported as e:
        print(f"[paper] cannot draft a card: {e}\n        use the authors' class as it is: a card with "
              "`official` and no `architecture` (fidelity level A), or write the network by hand")  # fmt: skip
        return 1
    Path(args.out).write_text(text, encoding="utf-8")
    r = paper.check(paper.load(args.out))
    print(f"[paper] {args.out}: {len(r['nodes'])} nodes, {r.get('params')} parameters; "
          "now run: " + command_line("dlnet", "paper", "verify", args.out, "--official-root", args.official_root))  # fmt: skip
    return 0 if r["ok"] else 1


def _paper_check(args, card, reports: list) -> int:
    """One card of `dlnet paper check`: prints (or collects for --json) and returns 1 if it failed."""
    from . import paper

    r = paper.check(card, args.classes)
    reports.append(r)
    if args.json:
        return int(not r["ok"])
    print(f"[paper] {r['name']}: level {r['level']}, parameters {r.get('params')}"
          + (f" (paper {r['reported_params']:,}, {r['params_diff']:+.1%})" if r.get("reported_params") else ""))  # fmt: skip
    for n in r["nodes"]:
        print(f"    {n['id']:<16} -> {n['kind']} {n['shape']}")
    for issue in r["issues"]:
        print(f"  problem: {issue}")
    return int(not r["ok"])


def _paper_verify(args, card) -> int:
    """One card of `dlnet paper verify` against the authors' checkout; 1 unless level B."""
    from . import paper

    if not args.official_root:
        raise CliError(
            "paper verify needs --official-root (a checkout of the authors' repository)",
            error_id="E-PAPER-OPTION",
        )
    r = paper.verify(card, args.official_root)
    print(f"[paper] {r['paper']}: level {r['level']}, parameters {r['params_card']:,} vs "
          f"{r['params_official']:,}, max |diff| {r.get('max_abs_diff')}  {r.get('note', '')}")  # fmt: skip
    return int(r["level"] != "B")


def _paper(args) -> int:
    from . import paper

    if args.action == "import":
        return _paper_import(args)
    if not args.cards:
        raise CliError("give at least one card file (.yaml/.json)", error_id="E-PAPER-NO-CARD")
    bad, reports = 0, []
    for path in args.cards:
        try:
            card = paper.load(path)
            if args.action == "check":
                bad += _paper_check(args, card, reports)
            elif args.action == "build":
                if not (args.out or args.into):
                    raise CliError(
                        "paper build needs --out DIR or --into <DLNet output folder>",
                        error_id="E-PAPER-OPTION",
                    )
                paper.build(card, args.out, args.into, args.classes)
            else:
                bad += _paper_verify(args, card)
        except paper.CardError as e:
            print(f"[paper] {path}: {e}", file=sys.stderr if args.json else sys.stdout)
            bad += 1
    if args.json and args.action == "check":
        from .jsonsafe import dumps

        print(dumps(reports, indent=2))
    return 1 if bad else 0


def _data_options(d) -> None:
    from .cli_util import env_default, not_negative

    g = d.add_argument_group("Data")
    g.add_argument(
        "-d", "--data", required=True,
        help="data file: .csv/.tsv (tabular, needs --target), .mat/.npy/.npz cube (hsi), or an .npz "
        "with X, y (images, masks, series, graphs, recommendation; see doc/user-guide.md)",
    )  # fmt: skip
    g.add_argument(
        "--plugin", default="auto",
        help="auto | tabular | hsi | image_classification (image) | image_segmentation (segmentation) | "
        "image_reconstruction (autoencoder) | timeseries | graph | recsys | "
        "hsi_sr (hyperspectral super-resolution) | image_restoration (denoising, deblurring, "
        "super-resolution of photos, grey images and cubes: needs --task)",
    )  # fmt: skip
    g.add_argument("--cv-splits", type=int, default=0,
                   help="rank finalists on this many different splits (0 = plugin default; 1 = off)")  # fmt: skip
    g.add_argument(
        "--seed", type=int, default=0, help="random seed (split, sampling, initialisation)"
    )
    g.add_argument("-o", "--out", default=env_default("DLNET_OUT", "dlnet_out"),
                   help="output folder: leaderboard + one package per baseline (env DLNET_OUT)")  # fmt: skip
    g.add_argument("--no-cache", action="store_true", help="do not reuse finished runs of --out")
    g.add_argument("--view-mb", type=not_negative, default=env_default("DLNET_VIEW_MB", "25"),
                   help="[hsi, hsi_sr, image_restoration] MB of pictures of the test region to keep in --out, for "
                        "the run page; a larger region is cut to its middle; 0 = none (env DLNET_VIEW_MB)")  # fmt: skip
    g.add_argument("--json", action="store_true",
                   help="print the result as JSON on stdout (progress goes to stderr)")  # fmt: skip


def _budget_options(d) -> None:
    from .cli_util import add_device_options, budget_arg, env_default, positive_int

    g = d.add_argument_group("Budget and hardware")
    g.add_argument("-b", "--budget", type=budget_arg, default=env_default("DLNET_BUDGET", "5m"),
                   help="budget of the whole run: " + BUDGET_HELP + " (env DLNET_BUDGET)")  # fmt: skip
    g.add_argument(
        "-k", "--topk", type=positive_int, default=3, help="number of exported baselines"
    )
    g.add_argument(
        "--final-share", type=float, default=0.0, metavar="FRAC",
        help="reserve this share (0-0.5) of the budget to retrain the Top-K with the full recipe "
        "after the search; adds a `final_train` result per model, the ranking and verdict stay as "
        "searched (default 0 = off). Only useful when the share per model is well above the search "
        "epochs (about 480 epochs of budget or more); it did not help at 60ep",
    )  # fmt: skip
    add_device_options(g)
    g.add_argument(
        "--threads", type=int, default=0,
        help="CPU threads for torch, BLAS and OpenMP (0 = auto: free CPUs, or 1 with an epoch budget such as 400ep on a CPU so reruns are identical; set a number to override)",
    )  # fmt: skip
    g.add_argument(
        "--max-flops", help="drop candidates above this many forward FLOPs per sample, e.g. 50M"
    )
    g.add_argument(
        "--max-vram", help="drop candidates above this estimated training VRAM in MB, e.g. 4000"
    )
    g.add_argument("--max-params", help="drop candidates with more parameters, e.g. 500k")


def _search_options(d) -> None:
    g = d.add_argument_group("Search")
    g.add_argument(
        "--per-family", type=int, default=8, help="random configurations per model family"
    )
    g.add_argument("--zoo", type=int, default=12, help="architectures from the module zoo (presets + random)")  # fmt: skip
    g.add_argument("--no-zoo-presets", action="store_true", help="random zoo architectures only")
    g.add_argument("--zoo-width", type=int, default=16, help="base width of the zoo presets")
    g.add_argument(
        "--evolve", type=int, default=1, help="generations of mutation/crossover (0 = off)"
    )
    g.add_argument("--evolve-pop", type=int, default=8, help="children per generation")
    g.add_argument("--evolve-population", type=int, default=0,
                   help="aging-evolution population (0 = rung 1 size)")  # fmt: skip
    g.add_argument(
        "--tournament", type=int, default=0, help="tournament size S (0 = population / 4)"
    )
    g.add_argument(
        "--scheduler", default="sh", choices=["sh", "hyperband"],
        help="sh: one successive-halving bracket (4/12/30 epochs) | hyperband: Li et al. 2018",
    )  # fmt: skip
    g.add_argument(
        "--rung-score", default="val", choices=["val", "tse", "val+tse"],
        help="how successive halving ranks a rung before the cut: val (validation score), tse (training "
        "speed estimate, Ru et al. 2021), val+tse (Borda of both); see doc/algorithms.md",
    )  # fmt: skip
    g.add_argument(
        "--rungs", default="4,12,30",
        help="epochs at the end of each successive-halving rung, e.g. 1,4,12,30 (a 1-epoch screening "
        "rung, best with --rung-score tse); scheduler sh only",
    )  # fmt: skip
    g.add_argument(
        "--dse", default="", metavar="PARTS",
        help="design space exploration at library scale (off by default; doc/algorithms.md, 'Search at "
        "library scale'): all, or a comma list of predictor (BANANAS ensemble orders the pool and the "
        "evolution children), bohb (model-based Hyperband), lc (learning-curve promotion), qd "
        "(quality-diversity selection), motifs (stage/block patterns as mutation units); with "
        "--meta-store the predictor learns from the runs on other datasets; writes search_report.json",
    )  # fmt: skip
    g.add_argument(
        "--seeds", type=int, default=0,
        help="keep only this many seed architectures (data-aware ranking); 0 = keep all, ranked",
    )  # fmt: skip
    g.add_argument("--seed-proxies", action="store_true",
                   help="let the zero-cost proxy vote (synflow, naswot, snip) rank the seeds too")  # fmt: skip
    g.add_argument(
        "--seed-order", default="data", choices=["data", "random"],
        help="random = control arm that keeps --seeds candidates at random (for measuring the selector)",
    )  # fmt: skip
    g.add_argument("--no-proxies", action="store_true", help="skip the zero-cost proxy report")
    g.add_argument("--surrogate-weight", type=float, default=1.0,
                   help="weight of the zero-shot ZAP surrogate in the seed ranking (0 = off)")  # fmt: skip
    g.add_argument("--no-builtin-meta", action="store_true",
                   help="do not use the meta-dataset shipped with DLNet for the surrogate (image classification)")  # fmt: skip
    g.add_argument("--meta-store", help="JSONL file of past runs: used to order the families, and this run is appended")  # fmt: skip
    g.add_argument(
        "--extra-specs", help="JSON file with a list of zoo specs to add to the candidates"
    )
    g.add_argument(
        "--recipe", default="modern", choices=["modern", "plain"],
        help="training recipe: modern = image augmentation (shifts, flips for colour) + label smoothing 0.1",
    )  # fmt: skip
    g.add_argument(
        "--hparams", default="auto", choices=["auto", "on", "off"],
        help="lr/batch/wd estimation: auto = only for finalists run >= 2 times (noise measurable)",
    )  # fmt: skip


def _objective_options(d) -> None:
    g = d.add_argument_group("Objective")
    g.add_argument(
        "--objective", default="accuracy", choices=["accuracy", "params", "flops", "balanced", "pareto"],
        help="accuracy: best validation | params/flops: smallest model within --tolerance of the best | "
        "balanced: MnasNet reward acc*(cost/T)^w | pareto: non-dominated (accuracy, cost) first",
    )  # fmt: skip
    g.add_argument("--goal", default="accuracy", choices=["accuracy", "small", "balanced"],
                   help="seed-selection bias (default: follows --objective)")  # fmt: skip
    g.add_argument(
        "--cost", default="params", choices=["params", "flops"], help="cost used by balanced/pareto"
    )
    g.add_argument(
        "--tolerance", type=float, default=0.01,
        help="params/flops: allowed score loss vs the best (absolute for accuracy-like scores in "
        "[0, 1]; a fraction of the best score for RMSE, PSNR and other unbounded scores)",
    )  # fmt: skip
    g.add_argument("--target-cost", help="balanced: target cost T, e.g. 200k params (default: pool median)")  # fmt: skip
    g.add_argument("--cost-weight", type=float, default=-0.07, help="balanced: exponent w (MnasNet: -0.07)")  # fmt: skip


def _advisor_options(d) -> None:
    g = d.add_argument_group("Advisor and papers")
    g.add_argument(
        "--context",
        help='task context in words, e.g. "medical CT, small lesions" or "mobile, real-time"',
    )
    g.add_argument(
        "--advisor", choices=sorted(advisor_presets()),
        help="optional AI advisor CLI that ranks seeds and proposes architectures (doc/ai-advisor.md)",
    )  # fmt: skip
    g.add_argument(
        "--advisor-cmd", help='custom advisor command; prompt on stdin or "{prompt_file}"'
    )
    g.add_argument(
        "--advisor-weight", type=float, default=1.0, help="weight of the advisor ranking"
    )
    g.add_argument(
        "--advisor-proposals", type=int, default=3, help="new architectures asked per call"
    )
    g.add_argument("--advisor-timeout", type=float, default=120.0, help="seconds per advisor call")
    g.add_argument(
        "--papers", nargs="+",
        help="paper cards (files or folders) to train on this data with the same protocol as the top-1 "
             "(after the search, outside --budget); adds a 'Paper baselines' table and their packages",
    )  # fmt: skip
    g.add_argument("--paper-recipe", action="store_true",
                   help="also train every paper card once with its authors' recipe (card `training`)")  # fmt: skip
    g.add_argument("--paper-epochs", type=int, default=100, help="epoch cap of --paper-recipe")


def _plugin_options(d, plugins) -> None:
    g = d.add_argument_group("Plugin options (each applies to its own data type)")
    for p in plugins._registry().values():
        p.add_arguments(g)


def _design_args(d, plugins) -> None:
    """Options of `design`, shared with `plan` (which estimates the same run without training)."""
    _data_options(d)
    _budget_options(d)
    _search_options(d)
    _objective_options(d)
    _advisor_options(d)
    _plugin_options(d, plugins)


def build_parser() -> argparse.ArgumentParser:
    """Every command and option of the CLI (also read by `dlnet ui`, dlnet/cli_schema.py)."""
    from . import gan_run, plugins, unfold_run

    ap = argparse.ArgumentParser(
        prog="dlnet",
        description="DLNet: give it a dataset, get a ranked Top-K of standalone PyTorch baselines.",
        epilog="Start with `dlnet quickstart` (offline, about a minute) or `dlnet doctor`; "
        "`dlnet <command> -h` shows the options of one command. Exit codes: 0 ok, 1 check failed, "
        "2 usage/input error, 3 data error, 4 no valid candidate, 5 budget exhausted.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"dlnet {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="<command>")
    from . import cli_tools, import_cli

    cli_tools.add_parsers(sub)
    import_cli.add_parser(sub)
    sub.add_parser(
        "selfcheck",
        help="verify the installation end to end (about 20 seconds; `doctor` is the richer check)",
    )
    unfold_run.add_parser(sub)
    gan_run.add_parser(sub)
    from . import mcp_http

    mcp_http.add_parser(sub)
    from . import mcp_cli

    mcp_cli.add_parser(sub)
    from .chat import cli as chat_cli

    chat_cli.add_parser(sub)
    from .toolbox import cli as toolbox_cli

    toolbox_cli.add_parser(sub)
    from .vendor import cli as vendor_cli

    vendor_cli.add_parser(sub)
    from .gitops import cli as gitops_cli

    gitops_cli.add_parsers(sub)
    from .exp import cli as exp_cli

    exp_cli.add_parser(sub)
    from .toolbox.plot import cli as plot_cli

    plot_cli.add_parser(sub)
    from . import (
        benchmark_cli,
        colab_cli,
        env_cli,
        mlflow_cli,
        novelty_cli,
        selfmanage_cli,
        start,
        study_cli,
        sweep_cli,
        trials_cli,
    )

    mlflow_cli.add_parser(sub)
    trials_cli.add_parser(sub)
    sweep_cli.add_parser(sub)
    study_cli.add_parser(sub)
    novelty_cli.add_parser(sub)
    from . import pack_cli

    pack_cli.add_parser(sub)
    benchmark_cli.add_parser(sub)
    env_cli.add_parser(sub)
    selfmanage_cli.add_parser(sub)
    start.add_parser(sub)
    colab_cli.add_parser(sub)
    from . import example_cli, explore, ide, plugins_cli, skills_cli, ui_server

    plugins_cli.add_parser(sub)
    skills_cli.add_parser(sub)
    example_cli.add_parser(sub)
    explore.add_parser(sub)
    ide.add_parser(sub)
    ui_server.add_parser(sub)
    zp = sub.add_parser("zoo", help="list every module of the zoo with kinds, tags and sources")
    zp.add_argument("--json", action="store_true", help="print the modules as JSON")
    rs = sub.add_parser(
        "run-script",
        help="run a Python script of an output package (train.py, predict.py) with DLNet's own "
        "interpreter: what `python script.py` is for the installed DLNet program",
    )
    rs.add_argument("script")
    rs.add_argument("script_args", nargs=argparse.REMAINDER, default=[])
    nb = sub.add_parser(
        "notebook",
        help="write baselines.ipynb (Jupyter / Colab: train, compare, reuse) and block diagrams for an output folder",
    )
    nb.add_argument("out", help="DLNet output folder (holds leaderboard.json)")
    nb.add_argument("--data", required=True, help="the data file of the run")
    for opt, what in (("--gt", "ground-truth file (hsi)"), ("--target", "target column (tabular)"),
                      ("--cube-key", "array name of the cube (hsi)"),
                      ("--gt-key", "array name of the ground truth (hsi)")):  # fmt: skip
        nb.add_argument(opt, help=f"the run's {what}")
    nb.add_argument("--git-url", default="", help="repository to clone on Colab (optional)")
    nb.add_argument("--git-subdir", default="", help="the output folder inside that repository")
    pp = sub.add_parser(
        "paper",
        help="a published network from a card (YAML): check it, build its package, verify it against the authors' code",
    )
    pp.add_argument(
        "action", choices=["check", "build", "verify", "import"], help="what to do with the card(s)"
    )
    pp.add_argument("cards", nargs="*", default=[], help="card files (.yaml / .json)")
    pp.add_argument("--json", action="store_true", help="[check] print the reports as JSON")
    pp.add_argument("--repo", help="[import] the authors' repository (URL)")
    pp.add_argument("--commit", help="[import] the commit of the checkout")
    pp.add_argument("--entry", help="[import] path/to/file.py:ClassName of the model")
    pp.add_argument("--init-args", default="{}", help="[import] JSON of the constructor arguments")
    pp.add_argument("--kind", default="map", help="[import] input kind (map, ser, vec, ...)")
    pp.add_argument("--dims", help="[import] input shape without the batch, e.g. 3,224,224")
    pp.add_argument("--name", help="[import] name of the network (paper.name)")
    pp.add_argument("--out", help="[build] folder for the package(s)")
    pp.add_argument(
        "--into", help="[build] a DLNet output folder: same data, train.py, joins its notebook"
    )
    pp.add_argument(
        "--classes", type=int, help="[check/build] number of outputs if the card has no `classes`"
    )
    pp.add_argument(
        "--official-root", help="[verify] checkout of the authors' repository at the card's commit"
    )
    sa = sub.add_parser(
        "standalone",
        help="rewrite model.py of exported packages as plain PyTorch source (no zoo/ folder)",
    )
    sa.add_argument("packages", nargs="+", help="package folders (each holds config.yaml)")
    ex = "examples:\n  dlnet design -d data.csv -t label -b 10m -k 3 -o runs/a\n  dlnet design -d cube.mat --gt gt.mat --budget 1h30m\n  dlnet design -d data.csv -t y --budget 400ep --json > result.json   # progress on stderr\n\nexit codes: 0 ok, 2 usage/input error, 3 data error, 4 no valid candidate, 5 budget exhausted"
    rf = argparse.RawDescriptionHelpFormatter
    d = sub.add_parser("design", help="propose Top-K deep learning baselines for a dataset",
                       epilog=ex, formatter_class=rf)  # fmt: skip
    _design_args(d, plugins)
    pl = sub.add_parser(
        "plan",
        help="estimate a design run before starting it: candidates, time, papers, the score to beat "
        "(no network is trained beyond one timing step each)",
        epilog="examples:\n  dlnet plan -d data.csv -t label -b 10m\n  dlnet plan -d data.csv -t label --json | jq .seconds_total",
        formatter_class=rf,
    )
    _design_args(pl, plugins)
    pl.add_argument("--save", help="also write the plan as JSON to this file")
    lx = sub.add_parser(
        "latex", help="write results.tex (booktabs table of Top-K, reference, papers) for a run"
    )
    lx.add_argument("out", help="DLNet output folder (holds leaderboard.json)")
    lx.add_argument(
        "--json", action="store_true", help="print {path, tex} as JSON instead of the table"
    )
    return ap


DISK_ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM}


def _git_on_path() -> bool:
    import shutil

    from .cli_util import child_env

    return shutil.which("git", path=child_env().get("PATH")) is not None


def _mount_hint(e: OSError) -> str:
    """In the container a refused write is about the mounted folder: which user must be able to write it."""
    if e.errno not in (errno.EACCES, errno.EPERM) or not os.environ.get("DLNET_CONTAINER"):
        return ""
    return (". The mounted folder must be writable for the user of this container: rootless Podman needs "
            "`--userns=keep-id:uid=1000,gid=1000`, Docker `--user \"$(id -u):$(id -g)\"`; files that an older "
            "container left are given back to you by `podman unshare chown -R 0:0 <folder>` on the host")  # fmt: skip


def main(argv=None) -> int:
    utf8_output()
    try:
        rc = _run(argv)
    except BrokenPipeError:
        if not stdout_gone(after_error=True):  # not our output: a child process, a server
            raise
        return EXIT_PIPE
    except SystemExit:
        stdout_gone()
        raise
    return EXIT_PIPE if stdout_gone() and rc == 0 else rc


def _run(argv) -> int:
    try:
        try:
            return _main(argv)
        except KeyboardInterrupt:  # Ctrl-C: one line, the conventional 128 + SIGINT
            print("dlnet: interrupted", file=sys.stderr)
            return EXIT_INTERRUPTED
        except CliError:
            raise
        except (
            SystemExit
        ) as e:  # a loader that runs inside exported packages as well (array_data, ...)
            if not isinstance(e.code, str):
                raise
            raise CliError(e.code, EXIT_USAGE, error_id="E-INPUT-INVALID") from e
        except FileNotFoundError as e:  # a path given on the command line that is not there
            name = e.filename or str(e)
            if e.filename in (None, "git") and not _git_on_path():  # BUG-026
                from .gitops import repo

                raise repo.as_cli_error(repo.GitNotInstalled()) from e
            raise CliError(f"file not found: {name}", EXIT_USAGE, error_id="E-FILE-MISSING") from e
        except OSError as e:  # a full, read-only or not-yours disk anywhere in the run (BUG-018)
            if e.errno not in DISK_ERRNOS:
                raise
            where = f" ({e.filename})" if e.filename else ""
            verb = (
                "cannot write"
                if e.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS)
                else "no permission for"
            )
            raise CliError(
                f"{verb}{where}: {e.strerror or e}{_mount_hint(e)}",
                EXIT_FAIL,
                error_id="E-DISK-WRITE",
            ) from e
        except ValueError as e:  # the shared service layer says what the caller can fix (BUG-046)
            from .service import ServiceError

            if not isinstance(e, ServiceError):
                raise
            raise CliError(str(e), EXIT_USAGE, error_id=e.error_id) from e
    except CliError as e:  # the message AND the exit code (dlnet/cli_util.py): printed once
        print(f"dlnet: error: {e.message}", file=sys.stderr)
        if e.error_id:
            print(f"  {next_step(e)}", file=sys.stderr)
        raise


def _main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd is None:
        from . import cli_tools

        return cli_tools.welcome()
    if args.cmd in ("quickstart", "doctor", "info", "completion"):
        from . import cli_tools

        return cli_tools.run(args)
    if args.cmd in ("design", "plan"):
        from . import cli_tools

        cli_tools.check_design_inputs(args)  # before any startup noise
    if args.cmd == "paper":
        return _paper(args)
    if args.cmd == "plan":
        from . import plan

        return plan.run(args)
    if args.cmd == "latex":
        return _latex(args)
    if args.cmd == "notebook":
        from . import notebook

        _need_leaderboard(args.out)
        notebook.refresh_support(args.out)
        src = {"data": args.data, "gt": args.gt, "target": args.target, "cube_key": args.cube_key,
               "gt_key": args.gt_key}  # fmt: skip
        notebook.write(args.out, src, args.git_url, args.git_subdir, log=log)
        return 0
    if args.cmd == "standalone":
        from . import standalone

        done = [standalone.convert(p) for p in args.packages]  # convert every package, then report
        return 0 if all(done) else 1
    if args.cmd == "zoo":
        from . import zoo

        if args.json:
            from .jsonsafe import dumps

            rows = [{"op": n, "in_kinds": list(o.kin), "out": o.kout or "same",
                     "tags": sorted(o.tags), "source": o.source} for n, o in sorted(zoo.OPS.items())]  # fmt: skip
            print(dumps(rows, indent=2))
        else:
            print(zoo.describe())
        return 0
    if args.cmd == "run-script":
        return run_script(args.script, args.script_args)
    return _dispatch_rest(args)


def _need_leaderboard(out: str) -> None:
    from pathlib import Path

    if not (Path(out) / "leaderboard.json").is_file():
        raise CliError(
            f"{out}: no leaderboard.json here; run `dlnet design ... --out {out}` first",
            error_id="E-NO-LEADERBOARD",
        )


def _latex(args) -> int:
    from . import latex

    _need_leaderboard(args.out)
    path = latex.write(args.out)
    if args.json:
        from .jsonsafe import dumps

        print(dumps({"path": str(path), "tex": path.read_text(encoding="utf-8")}, indent=2))
    else:
        print(path.read_text(encoding="utf-8"), end="")
    return 0


def _dispatch_rest(args) -> int:
    from . import colab_cli, env_cli, gan_run, sweep_cli, trials_cli, ui_server, unfold_run

    if args.cmd == "advise":
        from . import explore

        return explore.run(args)
    if args.cmd == "plugins":
        from . import plugins_cli

        return plugins_cli.run(args)
    if args.cmd == "skills":
        from . import skills_cli

        return skills_cli.run(args)
    if args.cmd == "example":
        from . import example_cli

        return example_cli.run(args)
    if args.cmd == "ide":
        from . import ide

        return ide.run(args)
    if args.cmd == "ui":
        return ui_server.run(args)
    if args.cmd == "mcp":
        from . import mcp_cli

        return mcp_cli.run(args)
    if args.cmd == "serve":
        from . import mcp_http

        return mcp_http.run(args)
    if args.cmd == "chat":
        from .chat import cli as chat_cli

        return chat_cli.run(args)
    if args.cmd == "toolbox":
        from .toolbox import cli as toolbox_cli

        return toolbox_cli.run(args)
    if args.cmd == "vendor":
        from .vendor import cli as vendor_cli

        return vendor_cli.run(args)
    if args.cmd in ("project", "git", "worktree", "github", "version"):
        from .gitops import cli as gitops_cli

        return gitops_cli.run(args)
    if args.cmd == "exp":
        from .exp import cli as exp_cli

        return exp_cli.run(args)
    if args.cmd == "plot":
        from .toolbox.plot import cli as plot_cli

        return plot_cli.run(args)
    if args.cmd == "trials":
        return trials_cli.run(args)
    if args.cmd == "sweep":
        return sweep_cli.run(args)
    if args.cmd == "benchmark":
        from . import benchmark_cli

        return benchmark_cli.run(args)
    if args.cmd == "study":
        from . import study_cli

        return study_cli.run(args)
    if args.cmd == "novelty":
        from . import novelty_cli

        return novelty_cli.run(args)
    if args.cmd == "pack":
        from . import pack_cli

        return pack_cli.run(args)
    if args.cmd == "env":
        return env_cli.run(args)
    if args.cmd == "start":
        from . import start

        return start.run(args)
    if args.cmd == "import":
        from . import import_cli

        return import_cli.run(args)
    if args.cmd in ("update", "uninstall"):
        from . import selfmanage_cli

        return selfmanage_cli.run(args)
    if args.cmd == "colab":
        return colab_cli.run(args)
    if args.cmd == "mlflow":
        from . import mlflow_cli

        return mlflow_cli.run(args)
    if args.cmd == "unfold":
        return unfold_run.run(args)
    if args.cmd == "gan":
        return gan_run.run(args)
    return selfcheck() if args.cmd == "selfcheck" else design(args)


if __name__ == "__main__":
    raise SystemExit(main())
