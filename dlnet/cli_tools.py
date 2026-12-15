"""Commands that help a person (or an agent) start: welcome, quickstart, doctor, info, completion,
and the early validation of `design` / `plan` inputs. Registered by dlnet/cli.py `build_parser()`."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from . import __version__
from .cli_util import (
    EXIT_DATA,
    EXIT_FAIL,
    EXIT_OK,
    CliError,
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
    from . import plugins

    names = sorted(plugins._registry())
    plugin = getattr(args, "plugin", "auto")
    if plugin != "auto" and plugins.ALIASES.get(plugin, plugin) not in names:
        raise CliError(f"--plugin {plugin!r}: use auto or one of: {' | '.join(names)}")
    path = Path(args.data)
    if not path.exists():
        raise CliError(f"--data {args.data!r}: file not found. Supported: {FILE_TYPES}")
    if path.is_file() and path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise CliError(f"--data {args.data!r}: unsupported file type {path.suffix or '(none)'!r}. "
                       f"Supported: {', '.join(SUPPORTED_SUFFIXES)} ({FILE_TYPES}); plugins: "
                       f"{' | '.join(names)}")  # fmt: skip
    tabular = path.suffix.lower() in (".csv", ".tsv") and plugin in ("auto", "tabular")
    if not (tabular and path.is_file()):
        return
    cols = _csv_columns(path)
    target = getattr(args, "target", None)
    if not target:
        raise CliError(f"tabular data (CSV) needs --target <column>; columns: {', '.join(cols)}; "
                       "the last is usually the label")  # fmt: skip
    if target not in cols:
        raise CliError(f"--target {target!r} is not a column of {args.data}; columns: "
                       f"{', '.join(cols)}; the last is usually the label")  # fmt: skip


def _csv_columns(path: Path) -> list[str]:
    import pandas as pd

    try:
        return [str(c) for c in pd.read_csv(path, nrows=0).columns]
    except (ValueError, OSError) as e:  # EmptyDataError, ParserError are ValueErrors
        raise CliError(f"cannot read {path} as CSV: {e}. Check that it has a header row.",
                       EXIT_DATA) from None  # fmt: skip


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
    print(f"  dlnet plan   --data {csv} --target y --budget 10m")
    print(f"  dlnet design --data {csv} --target y --budget 5m --out {out / 'run2'}")
    print("  dlnet design --data YOUR.csv --target YOUR_LABEL_COLUMN")
    return EXIT_OK


# ---------------------------------------------------------------- info / doctor


def install_kind() -> str:
    if getattr(sys, "frozen", False):
        return "frozen"
    if Path("/run/.containerenv").exists() or Path("/.dockerenv").exists():
        return "container"
    return "pip"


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


def _check(name, status, detail, fix=""):
    return {"name": name, "status": status, "detail": detail, "fix": fix}


def _smoke() -> dict:
    import contextlib
    import io
    import tempfile

    from . import cli

    try:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):  # fmt: skip
            csv = make_synthetic_csv(Path(tmp) / "s.csv", rows=160)
            rc = cli.main(["design", "--data", str(csv), "--target", "y", "--budget", "5s",
                           "--topk", "1", "--per-family", "1", "--zoo", "2", "--evolve", "0",
                           "--out", str(Path(tmp) / "out")])  # fmt: skip
            ok = rc == 0 and (Path(tmp) / "out" / "leaderboard.json").exists()
        return _check("smoke design", "ok" if ok else "fail", "a 5 second design run "
                      + ("finished" if ok else f"failed (exit {rc})"),
                      "" if ok else "run `dlnet quickstart` and read the error above")  # fmt: skip
    except SystemExit as e:
        return _check("smoke design", "fail", f"a 5 second design run stopped: {e}",
                      "run `dlnet quickstart` and read the error")  # fmt: skip
    except Exception as e:  # noqa: BLE001 - a check reports, it never crashes doctor
        return _check("smoke design", "fail", f"{type(e).__name__}: {e}",
                      "reinstall: pip install -U dlnet")  # fmt: skip


def run_checks(smoke: bool = True) -> list[dict]:
    from . import envsetup

    checks = []
    py = sys.version_info
    checks.append(_check("python", "ok" if py >= (3, 10) else "fail", sys.version.split()[0],
                         "" if py >= (3, 10) else "DLNet needs Python 3.10 or newer"))  # fmt: skip
    tv = _torch_version()
    checks.append(_check("torch", "ok" if tv else "fail", tv or "not installed",
                         "" if tv else "pip install torch (or `dlnet env setup` for the GPU build)"))  # fmt: skip
    sc = envsetup.scan()
    has_gpu = sc["kind"] in ("cuda", "rocm")
    cuda_ok = False
    if tv:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            cuda_ok = False
    if has_gpu and not cuda_ok:
        checks.append(_check("device", "warn", f"a {sc['kind']} GPU is present but torch cannot use it",
                             "run `dlnet env setup` to install the matching torch build"))  # fmt: skip
    else:
        checks.append(_check("device", "ok", sc["kind"] + (" (GPU usable)" if cuda_ok else "")))
    ws = Path(workspace_default()).expanduser()
    try:
        ws.mkdir(parents=True, exist_ok=True)
        probe = ws / ".dlnet_doctor"
        probe.write_text("x")
        probe.unlink()
        checks.append(_check("output folder", "ok", f"{ws.resolve()} is writable"))
    except OSError as e:
        checks.append(_check("output folder", "fail", f"{ws}: {e}",
                             "pick a writable folder: set DLNET_WORKSPACE or use --out"))  # fmt: skip
    from . import colab

    cb = colab.binary()
    checks.append(_check("colab", "ok" if cb else "warn", cb or "not installed (optional)",
                         "" if cb else "pip install google-colab-cli (only for remote training)"))  # fmt: skip
    for tool in ("claude", "codex"):
        p = shutil.which(tool)
        checks.append(_check(tool, "ok" if p else "warn", p or "not on PATH (optional AI advisor)",
                             "" if p else f"install the {tool} CLI to use `--advisor {tool}`"))  # fmt: skip
    if smoke:
        checks.append(_smoke())
    return checks


def doctor(args) -> int:
    checks = run_checks(smoke=not args.no_smoke)
    ok = all(c["status"] != "fail" for c in checks)
    if args.json:
        print(json.dumps({"ok": ok, "version": __version__, "checks": checks}, indent=2))
    else:
        for c in checks:
            print(f"[{c['status']:<4}] {c['name']:<14} {c['detail']}" + (f"\n         fix: {c['fix']}" if c["fix"] and c["status"] != "ok" else ""))  # fmt: skip
        print(f"doctor: {'all good' if ok else 'something needs fixing'} (dlnet {__version__})")
    return EXIT_OK if ok else EXIT_FAIL


# ---------------------------------------------------------------- completion


def completion_script(shell: str) -> str:
    """A completion script for bash, zsh or fish, generated from the same data as the dashboard."""
    from . import cli_schema

    cmds = cli_schema.commands()
    names = [c["name"] for c in cmds]
    flags = {
        c["name"]: sorted({o["flag"] for o in c.get("options", []) if o["flag"]} | {"-h"})
        for c in cmds
    }
    if shell == "bash":
        cases = "\n".join(f'    {n}) opts="{" ".join(f)}" ;;' for n, f in flags.items())
        return (f'_dlnet() {{\n  local cur="${{COMP_WORDS[COMP_CWORD]}}" cmd="${{COMP_WORDS[1]}}" opts=""\n'
                f'  if [ "$COMP_CWORD" -eq 1 ]; then\n    COMPREPLY=($(compgen -W "{" ".join(names)}" -- "$cur")); return\n  fi\n'
                f'  case "$cmd" in\n{cases}\n  esac\n  COMPREPLY=($(compgen -W "$opts" -- "$cur"))\n}}\n'
                "complete -F _dlnet dlnet\n")  # fmt: skip
    if shell == "zsh":
        cases = "\n".join(f'    {n}) _values "option" {" ".join(f)} ;;' for n, f in flags.items())
        return (f'#compdef dlnet\n_dlnet() {{\n  if (( CURRENT == 2 )); then\n    _values "command" {" ".join(names)}\n    return\n  fi\n'
                f'  case "$words[2]" in\n{cases}\n  esac\n}}\n_dlnet "$@"\n')  # fmt: skip
    lines = [f"complete -c dlnet -f -n '__fish_use_subcommand' -a '{n}'" for n in names]
    for n, fl in flags.items():
        for f in fl:
            flag = f.lstrip("-")
            kind = "-l" if f.startswith("--") else "-s"
            lines.append(f"complete -c dlnet -f -n '__fish_seen_subcommand_from {n}' {kind} {flag}")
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
        help="check the installation: python, torch, device, folders, a 5 second smoke design",
    )
    dc.add_argument("--json", action="store_true", help="print the checks as JSON")
    dc.add_argument("--no-smoke", action="store_true", help="skip the 5 second smoke design")
    i = sub.add_parser("info", help="version, python, torch, device, workspace and install kind")
    i.add_argument("--json", action="store_true", help="print as JSON")
    c = sub.add_parser("completion", help="print a shell completion script (bash, zsh or fish)")
    c.add_argument("shell", choices=["bash", "zsh", "fish"], help="the shell to generate for")


def run(args) -> int:
    return {"quickstart": quickstart, "doctor": doctor, "info": info, "completion": completion}[
        args.cmd
    ](args)
