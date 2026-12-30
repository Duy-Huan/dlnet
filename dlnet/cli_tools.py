"""Commands that help a person (or an agent) start: welcome, quickstart, doctor, info, completion,
and the early validation of `design` / `plan` inputs. Registered by dlnet/cli.py `build_parser()`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __version__, core
from .cli_util import (
    EXIT_DATA,
    EXIT_FAIL,
    EXIT_OK,
    CliError,
    command_line,
    log,
    workspace_default,
)

SUPPORTED_SUFFIXES = (".csv", ".tsv", ".mat", ".npy", ".npz")
FILE_TYPES = "CSV/TSV (tabular), .mat / .npy / .npz (hyperspectral cubes, images, series, graphs)"

WELCOME = """DLNet {version}: from a dataset to a ranked Top-K of standalone PyTorch baselines.

  dlnet doctor                                   check the installation (python, torch, device)
  dlnet quickstart                               a first run on a synthetic CSV, offline, ~1 minute
  dlnet design --data FILE --target COL          design baselines for your data (-d, -t, -b, -o, -k)
  dlnet plan   --data FILE --target COL          estimate time and candidates before spending the budget
  dlnet <command> -h                             options of one command ('dlnet -h' lists all commands)
"""


def welcome() -> int:
    print(WELCOME.format(version=__version__), end="")
    return EXIT_OK


# ---------------------------------------------------------------- early validation


def check_design_inputs(args) -> None:
    """Fail BEFORE any startup noise: the plugin name, --data, and for CSV the --target column."""
    from . import importers, plugins

    names = sorted(plugins._registry())
    plugin = getattr(args, "plugin", "auto")
    if plugin != "auto" and plugins.ALIASES.get(plugin, plugin) not in names:
        raise CliError(
            f"--plugin {plugin!r}: use auto or one of: {' | '.join(names)}",
            error_id="E-PLUGIN-UNKNOWN",
        )
    path = Path(args.data)
    if not path.exists():
        raise CliError(
            f"--data {args.data!r}: file not found. Supported: {FILE_TYPES}",
            error_id="E-DATA-MISSING",
        )
    if path.is_file() and path.suffix.lower() not in SUPPORTED_SUFFIXES:
        if not importers.sniff_all(path):
            raise CliError(
                f"--data {args.data!r}: unsupported file type {path.suffix or '(none)'!r}. "
                f"Supported: {', '.join(SUPPORTED_SUFFIXES)} ({FILE_TYPES}), plus folders and "
                "Excel, Parquet, ENVI, GeoTIFF, HDF5/HE5, NIfTI (`dlnet import PATH`); "
                f"plugins: {' | '.join(names)}",
                error_id="E-DATA-TYPE",
            )
        return
    will_import = importers._needs_import(path, plugin)[0]
    tabular = (
        path.suffix.lower() in (".csv", ".tsv")
        and plugin in ("auto", "tabular")
        and not will_import
    )
    if not (tabular and path.is_file()):
        return
    cols = _csv_columns(path)
    target = getattr(args, "target", None)
    if not target:
        raise CliError(f"tabular data (CSV) needs --target <column>; columns: {name_some(cols)}; "
                       "the last is usually the label", error_id="E-TARGET-MISSING")  # fmt: skip
    bad = [t for t in core.target_names(target) if t not in cols]
    if bad:
        raise CliError(f"--target {bad[0]!r} is not a column of {args.data}; columns: "
                       f"{name_some(cols)}; the last is usually the label",
                       error_id="E-TARGET-UNKNOWN")  # fmt: skip


def name_some(names: list[str]) -> str:
    """The names in one line; of a table with hundreds of columns the first ones and the last."""
    if len(names) <= 40:
        return ", ".join(names)
    return f"{', '.join(names[:30])}, ... ({len(names) - 35} more), {', '.join(names[-5:])}"


def _csv_columns(path: Path) -> list[str]:
    from . import core

    try:
        return [str(c) for c in core.read_table(path, nrows=0).columns]
    except (ValueError, OSError) as e:  # EmptyDataError, ParserError are ValueErrors
        raise CliError(f"cannot read {path} as CSV: {e}. Check that it has a header row.",
                       EXIT_DATA, error_id="E-CSV-UNREADABLE") from None  # fmt: skip


# ---------------------------------------------------------------- quickstart / synthetic data


def make_synthetic_csv(path: Path, rows: int = 240) -> Path:
    """A small two-class table (label y = f0 + f1 > 0): the data of `selfcheck` and `quickstart`."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 6))
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["y"] = (X[:, 0] + X[:, 1] > 0).astype(int)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def quickstart(args) -> int:
    from . import cli

    out = Path(args.out)
    csv = make_synthetic_csv(out / "quickstart.csv")
    run_dir = out / "run"
    log(f"[quickstart] synthetic data: {csv}")
    rc = cli.main(["design", "--data", str(csv), "--target", "y", "--budget", "1m", "--topk", "2",
                   "--out", str(run_dir)])  # fmt: skip
    if rc != 0:
        return rc
    print(f"leaderboard: {run_dir / 'leaderboard.md'}")
    print("next:")
    own = ["--data", csv, "--target", "y", "--budget"]
    print("  " + command_line("dlnet", "plan", *own, "10m"))
    print("  " + command_line("dlnet", "design", *own, "5m", "--out", out / "run2"))
    print("  dlnet design --data YOUR.csv --target YOUR_LABEL_COLUMN")
    return EXIT_OK


# ---------------------------------------------------------------- info / doctor


def install_kind() -> str:
    """How DLNet was installed (deb, rpm, pkg, windows-setup, portable, pip, container, npm ...)."""
    from . import selfmanage

    return selfmanage.detect_install().kind


def _torch_version() -> str | None:
    from . import envsetup

    return envsetup.torch_version()


def _device_kind() -> str:
    from . import envsetup

    return envsetup.scan()["kind"]


def info(args) -> int:
    d = {
        "version": __version__,
        "python": sys.version.split()[0],
        "torch": _torch_version(),
        "device": _device_kind(),
        "workspace": str(Path(workspace_default()).expanduser().resolve()),
        "install": install_kind(),
    }
    if args.json:
        print(json.dumps(d, indent=2))
    else:
        print("\n".join(f"{k:<10} {v}" for k, v in d.items()))
    return EXIT_OK


def doctor(args) -> int:
    from . import doctor as doc

    rep = doc.report(doc.run_checks(smoke=not args.no_smoke, offline=args.offline))
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        for c in rep["checks"]:
            print(f"[{c['status']:<4}] {c['name']:<14} {c['detail']}" + (f"\n         fix: {c['fix']}" if c["fix"] and c["status"] != "ok" else ""))  # fmt: skip
        print(
            f"doctor: {'all good' if rep['ok'] else 'something needs fixing'} (dlnet {__version__})"
        )
    return EXIT_OK if rep["ok"] else EXIT_FAIL


# ---------------------------------------------------------------- completion


def completion_script(shell: str) -> str:
    """A completion script for bash, zsh or fish, generated from the same data as the dashboard."""
    from . import cli_schema

    cmds = cli_schema.commands()
    names = [c["name"] for c in cmds]
    parsers = cli_schema._subparsers(
        cli_schema._parser()
    )  # also of the commands without a form (`ui`)
    flags = {
        n: sorted({max(a.option_strings, key=len) for a in parsers[n]._actions if a.option_strings}
                  - {"--help"} | {"-h"})
        for n in names
    }  # fmt: skip
    if shell == "bash":
        cases = "\n".join(f'    {n}) opts="{" ".join(f)}" ;;' for n, f in flags.items())
        return (f'_dlnet() {{\n  local cur="${{COMP_WORDS[COMP_CWORD]}}" cmd="${{COMP_WORDS[1]}}" opts=""\n'
                f'  if [ "$COMP_CWORD" -eq 1 ]; then\n    COMPREPLY=($(compgen -W "{" ".join(names)}" -- "$cur")); return\n  fi\n'
                f'  case "$cmd" in\n{cases}\n  esac\n'
                '  # a value, not an option: no words, so bash completes file names (-o default)\n'
                '  if [[ $cur != -* && ( -n $cur || ${COMP_WORDS[COMP_CWORD-1]} == -* ) ]]; then return; fi\n'
                '  COMPREPLY=($(compgen -W "$opts" -- "$cur"))\n}\n'
                "complete -o default -F _dlnet dlnet\n")  # fmt: skip
    if shell == "zsh":
        cases = "\n".join(f'    {n}) _values "option" {" ".join(f)} ;;' for n, f in flags.items())
        return (f'#compdef dlnet\n_dlnet() {{\n  if (( CURRENT == 2 )); then\n    _values "command" {" ".join(names)}\n    return\n  fi\n'
                '  if [[ $words[CURRENT] != -* && ( -n $words[CURRENT] || $words[CURRENT-1] == -* ) ]]; then _files; return; fi\n'
                f'  case "$words[2]" in\n{cases}\n  esac\n}}\n_dlnet "$@"\n')  # fmt: skip
    lines = [f"complete -c dlnet -f -n '__fish_use_subcommand' -a '{n}'" for n in names]
    for n, fl in flags.items():
        for f in fl:
            flag = f.lstrip("-")
            kind = "-l" if f.startswith("--") else "-s"
            lines.append(f"complete -c dlnet -n '__fish_seen_subcommand_from {n}' {kind} {flag}")
    return "\n".join(lines) + "\n"


def completion(args) -> int:
    print(completion_script(args.shell), end="")
    return EXIT_OK


# ---------------------------------------------------------------- parsers


def add_parsers(sub) -> None:
    q = sub.add_parser(
        "quickstart",
        help="first run: design on a synthetic CSV, offline on the CPU (about a minute)",
    )
    q.add_argument(
        "--out", default="dlnet_quickstart", help="folder for the synthetic data and the run"
    )
    dc = sub.add_parser(
        "doctor",
        help="check the installation: python, torch, device, folders, disk, ports, CA store, updates, a 5 second smoke design",
    )
    dc.add_argument("--json", action="store_true", help="print the checks as JSON")
    dc.add_argument("--no-smoke", action="store_true", help="skip the 5 second smoke design")
    dc.add_argument("--offline", action="store_true",
                    help="skip the check that contacts the release server (nothing else leaves this machine)")  # fmt: skip
    i = sub.add_parser("info", help="version, python, torch, device, workspace and install kind")
    i.add_argument("--json", action="store_true", help="print as JSON")
    c = sub.add_parser("completion", help="print a shell completion script (bash, zsh or fish)")
    c.add_argument("shell", choices=["bash", "zsh", "fish"], help="the shell to generate for")


def run(args) -> int:
    return {"quickstart": quickstart, "doctor": doctor, "info": info, "completion": completion}[
        args.cmd
    ](args)
