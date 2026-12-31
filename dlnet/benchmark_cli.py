"""`dlnet benchmark`: your own network against the baselines of a run, in one table.

    dlnet benchmark --template hsi > mymodel.py                       a working file for a data kind
    dlnet benchmark check --model mymodel.py:Net --against runs/x --data data/d.csv --target y
                                                                      the preflight only: build, one forward and backward pass
    dlnet benchmark --model mymodel.py:Net --against runs/x --data data/d.csv --target y --seeds 5
    dlnet benchmark show|export|cancel NAME     dlnet benchmark list
    dlnet benchmark suite --template hsi-sr > suite.yaml       many scenes and conditions in one table
    dlnet benchmark suite check|run suite.yaml     dlnet benchmark suite show|export NAME     dlnet benchmark suite list

Every network (yours, the baselines of the run, the classical references) is compared on the same
split, preprocessing, epochs and seeds, through the ordinary trials. Run the same command again to
go on where a stopped benchmark was; a changed file is reported and never mixed with old results.
The validation score decides; test is reported. See doc/user-guide.md ("Benchmark your own network").
One flat command, so the dashboard's Commands page draws the same form.
"""

from __future__ import annotations

import json
import sys
import time

from . import benchmark, benchmark_model, benchmark_stats, service, sr_start, study, trials
from .cli_util import WORKSPACE_HELP, positive_int, workspace_default
from .service import ServiceError

ACTIONS = ("run", "check", "show", "export", "cancel", "list", "suite")
SUITE_ACTIONS = ("check", "run", "show", "export", "list")


def add_parser(sub):
    p = sub.add_parser("benchmark", help="your own network (a plain PyTorch file) against the baselines of a run: "
                       "same split, epochs and seeds, paired statistics, a table for the paper "
                       "(benchmarks/<name>/ of the workspace; also in the dashboard and as an MCP tool)")  # fmt: skip
    p.add_argument("action", nargs="?", default="run", choices=ACTIONS,
                   help="run (default) = train and compare, resumable; check = the preflight only; show | export | cancel NAME; list; "
                   "suite = many scenes and conditions in one table, from a file")  # fmt: skip
    p.add_argument("name", nargs="?", help="show | export | cancel: the benchmark name; suite: check (read all, estimate the time, "
                   "train nothing) | run (resumable) | show | export | list")  # fmt: skip
    p.add_argument("suite", nargs="?", metavar="SUITE", help="suite check | run: the suite file (.yaml or .json); suite show | export: "
                   "the name of the suite, or its file")  # fmt: skip
    p.add_argument("--workspace", default=workspace_default(), help=WORKSPACE_HELP)
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--template", choices=benchmark_model.KINDS,
                   help="print a working network file for this data kind (and the interface it follows), then stop; with "
                   "`suite`: print a commented suite file (hsi-sr or hsi)")  # fmt: skip
    p.add_argument("--model", action="append", metavar="FILE.py:Name",
                   help="your network: a class or function in a plain PyTorch file, called Name(in_dim, out_dim); "
                   "repeat for several (the first is the one the others are compared with)")  # fmt: skip
    p.add_argument("--model-arg", action="append", metavar="[Name:]key=value",
                   help="an argument your class or function declares, e.g. width=64")  # fmt: skip
    p.add_argument("--against", action="append", metavar="RUN_OR_PACKAGE",
                   help="the baselines: a run folder of `dlnet design` (its packages and classical references) or a package; "
                   "repeat for several; they must share one data recipe")  # fmt: skip
    p.add_argument(
        "--data", help="the data file of the workspace (the one the baselines were designed on)"
    )
    p.add_argument("--target", help="target column of a CSV")
    p.add_argument("--x-key", help="inputs of a .npz")
    p.add_argument("--y-key", help="targets of a .npz")
    p.add_argument("--cube-key", help="variable of the cube in a .mat")
    p.add_argument("--gt-key", help="variable of the ground truth")
    p.add_argument("--gt", help="ground-truth file of a hyperspectral cube")
    p.add_argument("--epochs", type=positive_int, help="epochs of EVERY network (default: the recipe of the first baseline)")  # fmt: skip
    p.add_argument("--device", help="auto | cpu | cuda | cuda:1 | mps")
    p.add_argument("--amp", choices=["auto", "off", "bf16", "fp16"], help="precision")
    p.add_argument("--seeds", type=positive_int, default=benchmark.DEFAULT_SEEDS,
                   help=f"seeds per network (default {benchmark.DEFAULT_SEEDS}, at least {benchmark.MIN_SEEDS})")  # fmt: skip
    p.add_argument("--lr", type=float, help="fix the learning rate of YOUR network (no search for it); the baselines are still "
                   "searched and the report says so")  # fmt: skip
    p.add_argument("--lr-grid", default=",".join(f"{g:g}" for g in benchmark.LR_GRID),
                   help="learning rates every network is tried at (validation only, on a tuning seed), comma separated; "
                   "with one rate nothing is searched, every network trains at it")  # fmt: skip
    p.add_argument("--no-tune", action="store_true", help="no learning-rate search: each baseline keeps the rate of its "
                   "design, yours the rate of the first baseline (or --lr)")  # fmt: skip
    p.add_argument("--wd", type=float, help="weight decay of every network (default: each baseline its own, yours the first baseline's)")  # fmt: skip
    p.add_argument("--batch", type=positive_int, help="batch size of every network")
    p.add_argument("--sr-base", choices=sr_start.CHOICES,
                   help="super-resolution: the image every network starts from, bicubic or back-projection (its iterations come "
                   "from the design, or are chosen on validation); yours gets it as the module `base`. Default: each baseline "
                   "as it was designed, yours like the first one. `both` is for `dlnet design` only")  # fmt: skip
    p.add_argument("--jobs", type=positive_int, default=1, help="trainings at the same time (a suite on a GPU: always one)")  # fmt: skip
    p.add_argument("--tables", choices=("metric", "scene"), default="metric",
                   help="suite show | export: one table per metric (a column per scene and condition), or one per scene")  # fmt: skip
    p.add_argument("--run-name", dest="run_name", help="benchmark name (default: made from the settings, so the same command goes on)")  # fmt: skip
    return p


def _hparams(args) -> dict:
    return {
        k: getattr(args, k) for k in benchmark.HP_KEYS if getattr(args, k, None) not in (None, "")
    }


def _out(args, obj, text: str) -> None:
    print(json.dumps(obj, indent=1, default=str) if args.json else text)


def _follow(bs: benchmark.Benchmarks, name: str, out) -> dict:
    last = -1
    g = bs.get(name)
    while g["status"] == "running":
        d = g["progress"]["decided"]
        if d != last:
            print(
                f"[benchmark] {name}: {d}/{g['progress']['total']} trainings decided",
                file=out,
                flush=True,
            )
            last = d
        time.sleep(bs.poll)
        g = bs.get(name)
    return g


def _need(args, *names) -> None:
    for n in names:
        if not getattr(args, n):
            raise ServiceError(
                f"{args.action} needs --{n.replace('_', '-')}", error_id="E-ARGS-INVALID"
            )


def _grid(text: str) -> tuple[float, ...]:
    try:
        grid = tuple(float(x) for x in text.split(",") if x.strip())
    except ValueError as e:
        raise ServiceError(
            f"--lr-grid {text!r}: numbers separated by commas", error_id="E-ARGS-INVALID"
        ) from e
    if not grid or not all(0 < g < float("inf") for g in grid):  # nan is refused too
        raise ServiceError(
            f"--lr-grid {text!r}: at least one learning rate above 0", error_id="E-ARGS-INVALID"
        )
    return grid


def _suite(args, bs: benchmark.Benchmarks) -> int:
    """`dlnet benchmark suite ...` (dlnet/benchmark_suite.py)."""
    from . import benchmark_suite, benchmark_suite_view, claims

    act = args.name
    if act not in SUITE_ACTIONS:
        raise ServiceError(
            f"dlnet benchmark suite {act or ''}: write check FILE, run FILE, show NAME, export NAME or list "
            "(a suite file to start from: dlnet benchmark suite --template hsi-sr)", error_id="E-ARGS-INVALID")  # fmt: skip
    out = sys.stderr if args.json else sys.stdout
    suites = benchmark_suite.Suites(bs, lambda line: print(f"[suite] {line}", file=out, flush=True))
    if act == "list":
        rows = suites.listing()
        _out(args, {"suites": rows}, "\n".join(f"{r['id']:<40} {r['done']}/{r['total']} cells done, {r['failed']} failed" for r in rows) or "no suites yet")  # fmt: skip
        return 0
    if not args.suite:
        raise ServiceError(f"suite {act} needs the {'suite file' if act in ('check', 'run') else 'name of the suite'}", error_id="E-ARGS-INVALID")  # fmt: skip
    if act == "check":
        res = suites.check(suites.load(args.suite))
        _out(args, res, benchmark_suite_view.check_text(res))
        return 1 if res["problems"] else 0
    if act == "run":
        try:
            g = suites.run(args.suite, args.jobs)
        except KeyboardInterrupt:
            print("stopped; run the same command again to go on", file=sys.stderr)
            return 130
    else:  # by its name, or by the file that `suite run` was given
        by_file = args.suite.lower().endswith((".yaml", ".yml", ".json"))
        g = suites.get(suites.load(args.suite)["name"] if by_file else args.suite)
    files = suites.export(g["id"], args.tables) if act != "show" else {"folder": None, "files": []}
    if act == "export":
        found = "\n".join(claims.lines(claims.findings(g)))
        _out(args, files, "\n".join(files["files"]) + f"\n\n{claims.TITLE}\n{found}")
        return 0
    said = f"\nfiles: {', '.join(files['files'])}" if files["files"] else ""
    _out(args, {**g, "files": files["files"]}, benchmark_suite_view.markdown(g, args.tables) + said)
    if act == "show" or all(c["status"] == "done" for c in g["cells"]):
        return 0
    late = [c["cell"] for c in g["cells"] if c["status"] != "done"]
    print(f"dlnet benchmark suite: not finished: {', '.join(late)}; the same command tries them again", file=sys.stderr)  # fmt: skip
    return 1


def _template(args) -> int:
    if args.action == "suite":
        from . import benchmark_suite_spec

        print(benchmark_suite_spec.template(args.template), end="")
        return 0
    head = "".join(f"# {line}".rstrip() + "\n" for line in benchmark_model.INTERFACE.splitlines())
    print(head + "\n" + benchmark_model.template(args.template), end="")
    return 0


def run(args) -> int:
    if args.template:
        try:
            return _template(args)
        except ServiceError as e:
            print(f"dlnet benchmark: {e}", file=sys.stderr)
            return 2
    ws = service.Workspace(args.workspace)
    jobs = service.Jobs(ws, args.jobs)
    bs = benchmark.Benchmarks(trials.Trials(ws, jobs, any_folder=service.at_terminal()))
    bs.poll = 1.0
    act = args.action
    try:
        if act == "suite":
            return _suite(args, bs)
        if act == "list":
            rows = bs.listing()
            _out(args, {"benchmarks": rows}, "\n".join(f"{r['id']:<40} {r['status']:<9} {r['decided']}/{r['total']}  {r['data']}" for r in rows) or "no benchmarks yet")  # fmt: skip
        elif act == "check":
            _need(args, "model", "against", "data")
            res = bs.check(
                args.model,
                args.against,
                args.data,
                _hparams(args),
                args.model_arg,
                sr_base=args.sr_base,
            )
            _out(args, {"checks": res}, "\n".join(f"{r['model']}: ok, batch {r['batch_shape']} -> output {r['out_shape']}"
                                                 + "".join(f"\n  warning: {w}" for w in r["warnings"]) for r in res))  # fmt: skip
        elif act == "run":
            _need(args, "model", "against", "data")
            g = bs.start(args.model, args.against, args.data, _hparams(args), args.seeds, args.model_arg,
                         args.lr, not args.no_tune, _grid(args.lr_grid), args.run_name, args.jobs, driver=False,
                         sr_base=args.sr_base)  # fmt: skip
            if not args.json:
                print(
                    f"[benchmark] {g['id']}: {len(g['items'])} trainings so far, folder benchmarks/{g['id']}",
                    flush=True,
                )
            try:
                g = _follow(bs, g["id"], sys.stderr if args.json else sys.stdout)
            except KeyboardInterrupt:
                bs.cancel(g["id"])
                print(f"stopped; run the same command again to go on ({g['id']})", file=sys.stderr)
                return 130
            files = bs.export(g["id"])
            _out(args, {**g, "files": files}, benchmark_stats.markdown(g, g["analysis"]) + f"\nfiles: {', '.join(files.values())}")  # fmt: skip
            if g["status"] != "done":
                print(f"dlnet benchmark: {g['error']}", file=sys.stderr)
            return 0 if g["status"] == "done" else 1
        else:
            if not args.name:
                raise ServiceError(f"{act} needs the benchmark name", error_id="E-ARGS-INVALID")
            if act == "show":
                g = bs.get(args.name)
                _out(args, g, benchmark_stats.markdown(g, g["analysis"]) + study.deleted_note(g))
            elif act == "export":
                files = bs.export(args.name)
                _out(args, files, "\n".join(files.values()))
            else:
                g = bs.cancel(args.name)
                _out(args, g, f"{args.name}: {g['status']}")
        return 0
    except ServiceError as e:
        print(f"dlnet benchmark: {e}", file=sys.stderr)
        return 2
    finally:
        jobs.shutdown()
