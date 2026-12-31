"""Check a research pack (`dlnet pack verify DIR`, or `python reproduce.py` inside the pack).

Standard library only, so the copy inside the pack (`tools/pack_verify.py`) runs with `python` and
the lock file: the exported packages and project scripts it starts need torch, nothing else of DLNet
(a design replay needs DLNet itself and says so). The checks, in order:

  hashes       every file of the pack against `MANIFEST.sha256.json` (the format of `manifest.py`); a
               changed result, split, package or weight file fails and is named. Nothing else runs on
               a changed pack.
  data         the data the reviewer has against the sha256 stored in `pack.json`; a different file
               stops the checks that need it.
  split        the split the package builds from that data against `protocol/splits.json`.
  re-evaluate  the stored weights give the stored validation and test scores.
  retrain      training again on the stored seeds gives the stored scores (not with `--quick`).

A number is compared by ONE of three rules, and the report names the rule of every line:

  exact   bit for bit, with the same torch build (device kind, torch and CUDA version equal to the
          run that made the number, read from the `env` stored with it): on the CPU with one thread,
          and for the stored weights also on the same GPU model. Training on a GPU is not repeated
          bit for bit (`scripts/verify_gpu_repeat.py` measures it), so it is never judged by `exact`.
  close   re-evaluation on any other machine: the weights are the same, so only the rounding of the
          arithmetic differs, and it can change the few predictions that were nearly undecided.
          Allowed is half a percentage point of a share (accuracy, F1, R2, ...), at least two
          predictions of the split; four times that for an average over classes (balanced accuracy,
          kappa, IoU), which one prediction of a small class moves more; 1 % of a number with a unit
          (RMSE, PSNR). It does not depend on how far the seeds are apart.
  mean    training again on a GPU or on any other machine: rounding grows during training, so a seed
          gives another network, as another seed would. The mean over the seeds of a network is compared
          with the stored mean (two-sample t test, equal variances, two-sided, level 0.01 divided by
          the number of numbers judged); a difference below the `close` tolerance is never a failure.
          With one seed there is nothing to test with: `unchecked`, not passed, unless every number
          is equal bit for bit.

A tolerance is never widened to make a check pass. Exit code: 0 every check passed (one that does not
apply, such as retraining under `--quick`, is `n/a` and said in the report), 1 a check failed,
3 INCOMPLETE: something could not run (no data, a design that cannot be replayed) or was run and
could not be judged (`unchecked`: one seed, a design run again with another Top-K). Only exit code 0
is `"ok": true`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

try:
    from . import manifest
except ImportError:  # pragma: no cover - the copy inside a pack: tools/manifest.py next to it
    import manifest  # type: ignore[no-redef]

FORMAT = 1
PASS, FAIL, SKIP, UNCHECKED, NA = "pass", "fail", "skip", "unchecked", "n/a"
SYMBOL = {PASS: "PASS", FAIL: "FAIL", SKIP: "SKIP", UNCHECKED: "????", NA: "n/a "}
# variables a re-run must not inherit: tracking servers and resumed trials change what is written
CLEAN = ("MLFLOW_TRACKING_URI", "DLNET_RESUME", "DLNET_TRIAL_ID", "DLNET_PACKAGE", "DLNET_PACK")


HASH_WORDS = (
    " is missing or unreadable",
    " was modified",
    " was added",
    " is missing",
)  # manifest.py


class PackError(Exception):
    """The folder is not a pack, or its `pack.json` cannot be read."""


def read_pack(folder: Path) -> dict:
    """`pack.json` of a pack folder."""
    try:
        doc = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
        if doc["format"] != FORMAT:
            raise PackError(f"pack format {doc['format']} is not understood (this reads {FORMAT})")
        return doc
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PackError(f"{folder} has no readable pack.json ({exc})") from None


# ------------------------------------------------------------------ rules


def same_machine(stored: dict | None, now: dict | None, training: bool = False) -> bool:
    """True when the number was made on the same kind of machine as the one that repeats it, so it
    must be the same bit for bit (rule `exact`, see the module text). `training`: the number comes
    from training again, which a GPU does not repeat bit for bit."""
    if not stored or not now:
        return False
    if any(stored.get(k) != now.get(k) for k in ("device", "torch", "cuda")):
        return False
    if now.get("device") == "cpu":
        return stored.get("threads") == 1 and now.get("threads") == 1
    return not training and bool(stored.get("gpu")) and stored["gpu"] == now.get("gpu")


def spread_of(values: list[float]) -> float | None:
    """Sample standard deviation (n - 1) of the stored numbers of a group; None below two."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


ROUNDING = 0.005  # `close`: half a percentage point of a share of the rows
CLASSWISE = 4.0  # times ROUNDING for an average over classes
SIZE = 0.01  # `close`: the relative difference of a number with a unit
ALPHA = 0.01  # `mean`: the level of all t tests of one verification together
_CLASSWISE = re.compile(r"balanced|kappa|macro|iou|dice")
_SHARE = re.compile(r"acc|f1|auroc|auc|precision|recall|^r2$|ssim")


def _kind(name: str, stored: Mapping[str, float]) -> str:
    """`share`, `classwise` (an average over classes) or `size` (a number with a unit). A `score`
    is of the kind of the number it repeats."""
    head, _, last = name.rpartition(".")
    if last == "score":
        for other, value in stored.items():
            h, _, tail = other.rpartition(".")
            if h == head and tail != "score" and abs(value) == abs(stored[name]):
                return _kind(other, stored)
    if _CLASSWISE.search(last):
        return "classwise"
    return "share" if _SHARE.search(last) else "size"


def rounding(name: str, stored: Mapping[str, float], rows: Mapping[str, int] | None) -> float:
    """What the `close` rule allows for the number `name` of `stored`; `rows`: the rows of the
    validation and the test split, when the pack stores them."""
    kind = _kind(name, stored)
    if kind == "size":
        return SIZE * abs(stored[name])
    n = (rows or {}).get(name.partition(".")[0])
    if any(k.endswith("miou") for k in stored):  # a label per pixel: a row is a whole image
        n = None
    share = max(ROUNDING, 2.001 / n if n else 0.0)  # two rows, not a rounding error less
    return share * (CLASSWISE if kind == "classwise" else 1.0)


def judge(pairs: list[tuple[str, float, float, float | None]]) -> tuple[str, str]:
    """`(status, text)` of numbers `(name, stored, got, allowed)`; `allowed` None: bit for bit."""
    bad = []
    for name, want, got, allowed in pairs:
        if got == want or (allowed is not None and abs(got - want) <= allowed):
            continue
        tol = "" if allowed is None else f", allowed +-{allowed:.6g}"
        bad.append(f"{name}: stored {want!r}, now {got!r}{tol}")
    return (FAIL, "; ".join(bad)) if bad else (PASS, f"{len(pairs)} number(s)")


def t_two_sided(t: float, dof: int) -> float:
    """P(|T| >= t) of Student's t distribution. With x = atan(t / sqrt(dof)) it is the integral of
    cos^(dof-1) from x to pi/2, normalised; Simpson's rule on a smooth function."""
    lo, hi, n = math.atan(t / math.sqrt(dof)), math.pi / 2, 2000
    h = (hi - lo) / n
    total = sum(
        (1 if i in (0, n) else 4 if i % 2 else 2) * math.cos(lo + i * h) ** (dof - 1)
        for i in range(n + 1)
    )
    scale = 2 * math.gamma((dof + 1) / 2) / (math.sqrt(math.pi) * math.gamma(dof / 2))
    return min(1.0, scale * total * h / 3)


def judge_means(
    runs: list[tuple[dict[str, float], dict[str, float]]], tests: int, rows=None
) -> tuple[str, str]:
    """`(status, text)` of the seeds of one network, trained again where it cannot repeat bit for
    bit: `runs` holds (stored numbers, new numbers) per seed, `tests` is the number of t tests of the
    verification."""
    n = len(runs)
    lost = [k for k in runs[0][0] if any(math.isnan(new[k]) for _, new in runs)]
    if lost:
        return FAIL, f"{', '.join(lost)}: not reported for every seed"
    if all(old == new for old, new in runs):
        return PASS, f"{len(runs[0][0])} number(s), every seed equal bit for bit"
    if n < 2:
        return UNCHECKED, "one seed, so no mean to compare on a GPU or another kind of machine"
    bad, said = [], []
    means = {k: sum(r[0][k] for r in runs) / n for k in runs[0][0]}
    for name, want in means.items():
        a, b = [r[0][name] for r in runs], [r[1][name] for r in runs]
        got = sum(b) / n
        se = math.sqrt((statistics.variance(a) + statistics.variance(b)) / n)
        diff = abs(got - want)
        p = t_two_sided(diff / se, 2 * n - 2) if se else float(diff == 0)
        text = f"{name} mean {want:.4f} stored, {got:.4f} now (p = {p:.2g})"
        said.append((not name.endswith("test.score"), p, text))
        if p < ALPHA / tests and diff > rounding(name, means, rows):
            bad.append(text)
    if bad:
        return FAIL, "; ".join(bad)
    return PASS, f"{len(said)} number(s); {min(said)[2]}"


def flatten(doc: dict, prefix: str = "") -> dict[str, float]:
    """Every finite number of a nested result, by dotted name (`test.score`)."""
    out: dict[str, float] = {}
    for key, value in doc.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "."))
        elif (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        ):
            out[name] = float(value)
    return out


# ------------------------------------------------------------------ data


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_data(pack: dict, folder: Path, given: list[Path]) -> tuple[dict, list[dict]]:
    """Locate every data file of the pack. Returns `({name: path}, checks)`: the data the pack
    carries, then the files or folders the reviewer gave (by name, by `rel` path, else by hash). Of
    several files with one name (a cube and a ground truth) the hash decides."""
    files = [g for g in given if g.is_file()]
    dirs = [g for g in given if g.is_dir()]
    found: dict[str, Path] = {}
    checks: list[dict] = []
    for entry in pack["data"]:
        name = entry["name"]
        rel, base = entry.get("rel") or name, Path(name).name
        candidates = [folder / entry["included"]] if entry.get("included") else []
        candidates += [f for f in files if f.name == base]
        candidates += [d / rel for d in dirs] + [d / base for d in dirs]
        candidates = [c for c in candidates if c.is_file()]
        if not candidates and files:  # renamed: the hash decides
            candidates = [f for f in files if _sha256(f) == entry["sha256"]]
        if not candidates:
            checks.append(_check("data", name, SKIP, "not given: pass the file with --data"))
            continue
        right = next((c for c in candidates if _sha256(c) == entry["sha256"]), None)
        if right is not None:
            found[entry["key"]] = right
            checks.append(_check("data", name, PASS, f"sha256 {entry['sha256'][:16]}"))
        else:
            checks.append(
                _check(
                    "data",
                    name,
                    FAIL,
                    f"{candidates[0]} has sha256 {_sha256(candidates[0])}, the "
                    f"pack was made with {entry['sha256']}: not the same data",
                )
            )
    return found, checks


def _check(check: str, subject: str, status: str, detail: str = "", rule: str = "") -> dict:
    return {"check": check, "subject": subject, "status": status, "rule": rule, "detail": detail}


# ------------------------------------------------------------------ running things


_PATH_GUARD = ["-P"] if sys.version_info >= (3, 11) else []  # drop cwd from sys.path (BUG-324)


def child_env(extra: dict | None = None) -> dict:
    """The environment of a re-run: one CPU thread, no tracking, nothing left over from a pack run."""
    env = {k: v for k, v in os.environ.items() if k not in CLEAN}
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.update(extra or {})
    return env


def python_cmd() -> list[str]:
    """Python for the scripts of a package or a project (`train.py`): the installed DLNet (frozen)
    has no separate python and runs them with `run-script`."""
    return [sys.executable, "run-script"] if getattr(sys, "frozen", False) else [sys.executable]


def dlnet_cmd() -> list[str]:
    """DLNet as a subprocess: `python -m dlnet`, or the installed program itself (frozen)."""
    return [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "dlnet"]


def fill(args: list[str], paths: Mapping[str, Path | str]) -> list[str]:
    """`args` with `{data}`, `{gt}` and `{out}` replaced by the files (also inside `--data={data}`)."""
    out = []
    for arg in args:
        for role, path in paths.items():
            arg = arg.replace("{" + role + "}", str(path))
        out.append(arg)
    return out


def fill_flags(flags: list[str], paths: Mapping[str, Path | str], device: str) -> list[str]:
    """The flags of a unit with `{data}` / `{gt}` replaced by files; the device is the one asked
    for here (a stored `--device` is never part of a unit)."""
    return [*fill(flags, paths), "--device", device]


def run_package(pack: Path, unit: dict, flags: list[str], scratch: Path, mode: str) -> dict:
    """Run `train.py` of the unit's package in a copy; `mode` `eval` scores the stored weights,
    `train` trains again. Returns the `result.json` of the run (`val`, `test`, `env`) or
    `{"error": text}`."""
    work = scratch / f"{mode}-{unit['id']}"
    pkg, track = work / "package", work / "track"
    shutil.copytree(pack / unit["package"], pkg)
    track.mkdir(parents=True)
    extra = {"DLNET_TRACK": str(track)}
    if mode == "eval":
        shutil.copy2(pack / unit["weights"], pkg / "model.pt")
        shutil.copy2(pack / unit["preprocess"], pkg / "preprocess.json")
        extra["DLNET_PACK"] = f"eval:{pkg / 'model.pt'}"
    proc = subprocess.run(
        [*python_cmd(), "train.py", *flags],
        cwd=pkg,
        env=child_env(extra),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    result = track / "result.json"
    if proc.returncode != 0 or not result.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {"error": f"train.py exited {proc.returncode}: " + " | ".join(tail)}
    doc = json.loads(result.read_text(encoding="utf-8"))
    shutil.rmtree(work, ignore_errors=True)  # a study can have hundreds of units
    return doc


def compare_units(units: list[dict], got: list[dict], check: str, rows=None) -> list[dict]:
    """The check lines of units whose runs gave `got` (one `result.json` each, or `{"error"}`).
    `check` is `re-evaluate` or `retrain`. A run that must repeat has its own line (`exact`);
    elsewhere a re-evaluation has its own line (`close`) and the retrained seeds of a network share
    one (`mean`)."""
    out: list[dict] = []
    groups: dict[str, list[tuple[dict, dict]]] = {}
    names: dict[str, str] = {}
    for unit, run in zip(units, got, strict=True):
        if "error" in run:
            out.append(_check(check, unit["label"], FAIL, run["error"]))
            continue
        stored = flatten(unit["stored"])
        now = flatten({k: run[k] for k in unit["stored"] if k in run})
        missing = [k for k in stored if k not in now]
        if missing:
            detail = f"the run did not report {missing[0]}"
            out.append(_check(check, unit["label"], FAIL, detail))
            continue
        exact = same_machine(unit.get("env"), run.get("env"), training=check == "retrain")
        if not exact and check == "retrain":
            groups.setdefault(unit["group"], []).append((stored, now))
            names.setdefault(unit["group"], unit["label"].rpartition(" seed ")[0])
            continue
        allowed = {k: None if exact else rounding(k, stored, rows) for k in stored}
        status, text = judge([(k, stored[k], now[k], allowed[k]) for k in stored])
        out.append(_check(check, unit["label"], status, text, "exact" if exact else "close"))
    tests = sum(len(runs[0][0]) for runs in groups.values())
    for group, runs in groups.items():
        status, text = judge_means(runs, tests, rows)
        subject = f"{names[group]}, {len(runs)} seed{'s' if len(runs) > 1 else ''}"
        out.append(_check(check, subject, status, text, "mean"))
    return out


def seconds_text(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"


def plan_text(pack: dict, quick: bool) -> str:
    """What the checks that follow will do and how long retraining takes (from the seconds the run
    recorded; this machine may be faster or slower)."""
    units = pack["units"]
    seconds = sum(u.get("seconds") or 0 for u in units)
    seconds += (pack.get("replay") or {}).get("seconds") or 0
    seconds += sum(r.get("seconds") or 0 for r in (pack.get("project") or {}).get("seeds", []))
    held = sum(1 for u in units if u.get("weights")) + len(
        (pack.get("project") or {}).get("seeds", [])
    )
    text = f"re-evaluation of {held} stored model(s) is quick"
    if quick:
        return text + "; --quick: retraining is not run"
    return f"{text}; retraining takes about {seconds_text(seconds)} (the seconds the runs recorded)"


# ------------------------------------------------------------------ the checks


def check_split(pack: dict, folder: Path, paths: dict, scratch: Path, device: str) -> list[dict]:
    """The split a package builds from the data against `protocol/splits.json`."""
    sp = pack.get("splits")
    if not sp:
        return [_check("split", "-", NA, "the pack stores no split")]
    if sp.get("indices") is None:
        return [
            _check(
                "split",
                sp["package"],
                NA,
                "this package or data kind keeps no row numbers: "
                "only the protocol (seed, fractions) is stored, and it is hashed with the pack",
            )
        ]
    work = scratch / "split"
    shutil.copytree(folder / sp["package"], work)
    out = scratch / "split.json"
    proc = subprocess.run(
        [*python_cmd(), "train.py", *fill_flags(sp["flags"], paths, device)],
        cwd=work,
        env=child_env({"DLNET_PACK": f"splits:{out}"}),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode != 0 or not out.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return [
            _check("split", sp["package"], FAIL, "could not build the split: " + " | ".join(tail))
        ]
    now = json.loads(out.read_text(encoding="utf-8"))
    want = json.loads((folder / sp["file"]).read_text(encoding="utf-8"))["indices"]
    bad = [k for k in ("train", "val", "test") if [int(i) for i in now.get(k, [])] != want.get(k)]
    if bad:
        return [
            _check(
                "split",
                sp["package"],
                FAIL,
                f"{', '.join(bad)} differ from "
                f"{sp['file']}: the data or the split code is not the one of the pack",
            )
        ]
    return [_check("split", sp["package"], PASS, "train, val and test rows are the stored ones")]


def check_units(
    pack: dict, folder: Path, paths: dict, scratch: Path, device: str, mode: str, say
) -> list[dict]:
    """`eval`: stored weights give the stored scores. `train`: training again does."""
    out, units, got = [], [], []
    for i, unit in enumerate(pack["units"], 1):
        if mode == "eval" and not unit.get("weights"):
            out.append(
                _check(
                    "re-evaluate",
                    unit["label"],
                    SKIP,
                    "no usable stored weights (the "
                    "package was exported before DLNet 2.17.0, or has none)",
                )
            )
            continue
        say(f"  {mode} {i}/{len(pack['units'])}: {unit['label']}")
        units.append(unit)
        got.append(
            run_package(folder, unit, fill_flags(unit["flags"], paths, device), scratch, mode)
        )
    check = "re-evaluate" if mode == "eval" else "retrain"
    return out + compare_units(units, got, check, split_rows(pack, folder))


def split_rows(pack: dict, folder: Path) -> dict[str, int] | None:
    """The number of validation and test rows, when the pack stores the split."""
    sp = pack.get("splits")
    if not sp or sp.get("indices") is None:
        return None
    ind = json.loads((folder / sp["file"]).read_text(encoding="utf-8"))["indices"]
    return {k: len(ind[k]) for k in ("val", "test") if ind.get(k)}


def lr_best(scores: dict) -> float | None:
    """The learning rate the search of a benchmark keeps: the best validation score, the smaller
    rate on a tie (the rule of `Benchmarks._settle`)."""
    ok = {float(k): v for k, v in scores.items() if v is not None}
    return max(ok, key=lambda k: (ok[k], -k)) if ok else None


def _view_scores(view: dict) -> tuple[float | None, float | None]:
    """Validation and test score of a stored trial view, read as `Studies._runs` reads them."""
    final = view.get("final") or {}
    val = (final.get("val") or {}).get("score", view.get("best_val"))
    return val, (final.get("test") or {}).get("score")


REL_TOL = 1e-9  # the table's numbers: another scipy or numpy may differ in the 12th digit or so
STRICT = ("verdict", "words", "name", "id", "kind")  # what the table says and about which network


def _leaves(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _leaves(v, (*path, k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _leaves(v, (*path, i))
    else:
        yield path, node


def _network_of(stored: dict, path: tuple) -> str:
    """The name of the network a path of the stored table is about (its row), or `-`."""
    node, name = stored, "-"
    for step in path:
        try:
            node = node[step]
        except (KeyError, IndexError, TypeError):  # pragma: no cover - a path of `_leaves`
            break
        if isinstance(node, dict) and isinstance(node.get("name"), str):
            name = node["name"]
    return name


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare_tables(stored: dict, again: dict, same_version: bool) -> list[str]:
    """Differences between the stored `benchmark.json` and the one built again: numbers must be
    equal within a relative `REL_TOL`; the verdict, its words and the network meant must be equal;
    any other text (a headline, a note) and the fields one side lacks count only when the DLNet
    version is the one that wrote the pack."""
    a, b = dict(_leaves(stored)), dict(_leaves(again))
    out: list[str] = []
    words_only = True
    for path in sorted(set(a) | set(b), key=str):
        dotted = ".".join(f"[{p}]" if isinstance(p, int) else str(p) for p in path).replace(
            ".[", "["
        )
        who = _network_of(stored, path[:-1])
        if path not in a or path not in b:
            if same_version:
                where = "stored" if path in a else "rebuilt"
                out.append(f"{who}: {dotted} exists only in the {where} table")
                words_only = False
            continue
        x, y = a[path], b[path]
        if _is_number(x) or _is_number(y):
            same = (
                _is_number(x)
                and _is_number(y)
                and (
                    x == y
                    or (math.isnan(x) and math.isnan(y))
                    or (
                        math.isfinite(x)
                        and math.isfinite(y)
                        and abs(x - y) <= REL_TOL * max(abs(x), abs(y))
                    )
                )
            )
            if not same:
                out.append(
                    f"{who}: {dotted} is {x!r}, rebuilt {y!r} (allowed relative {REL_TOL:g})"
                )
                words_only = False
        elif x != y:
            if path[-1] in STRICT:
                out.append(f"{who}: {dotted} says {x!r}, rebuilt {y!r}")
            elif same_version:
                out.append(f"{who}: {dotted} is {x!r}, rebuilt {y!r}")
                words_only = False
    if out and words_only and not same_version:
        out.append(
            "only the words differ and the DLNet versions differ: another version may word the "
            "verdict differently"
        )
    return out


def _unlabelled(path: Path) -> bytes:
    """The table without its LaTeX `\\label`: the label is made of the name of the benchmark, which the
    pack may write as `<user>`."""
    return re.sub(rb"\\label\{[^}]*\}", b"", path.read_bytes())


def rebuilt_table(pack: dict, folder: Path) -> tuple[dict, dict, list[str], bool]:
    """`(stored, rebuilt, text files that differ, same version)`: the table DLNet builds again from
    the stored state and per-seed scores (`Benchmarks.export`: `benchmark_stats`, `study_stats`)
    against the stored `benchmark.json`, `.md` and `.tex`."""
    from types import SimpleNamespace

    import dlnet
    from dlnet import benchmark  # needs DLNet: the statistics are not copied into the pack

    info = pack["benchmark"]
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", info["name"]) or "benchmark"
    with tempfile.TemporaryDirectory(prefix="dlnet-table-") as tmp:
        root = Path(tmp)
        again = root / benchmark.DIR / safe
        again.mkdir(parents=True)
        shutil.copy2(folder / "benchmark" / "state.json", again / "state.json")
        if (folder / "benchmark" / benchmark.SAMPLES).is_dir():
            shutil.copytree(folder / "benchmark" / benchmark.SAMPLES, again / benchmark.SAMPLES)
        views = info["views"]
        ws = SimpleNamespace(root=root, rel=lambda path: str(Path(path).relative_to(root)))
        shim = SimpleNamespace(ws=ws, get=lambda tid: dict(views[tid]))
        benchmark.Benchmarks(shim).export(safe)
        stored = json.loads((folder / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
        built = json.loads((again / "benchmark.json").read_text(encoding="utf-8"))
        text = [
            f"benchmark/{n}"
            for n in ("benchmark.md", "benchmark.tex")
            if _unlabelled(again / n) != _unlabelled(folder / "benchmark" / n)
        ]
        return stored, built, text, pack["dlnet"] == dlnet.__version__


def check_benchmark(pack: dict, folder: Path) -> list[dict]:
    """What a benchmark pack adds: the rate each network uses is the best of its stored search, the
    scores the table was built from are the stored scores, the classical references are stored
    numbers, and the table (numbers and words) is rebuilt with DLNet's own functions."""
    info, out = pack["benchmark"], []
    for net, st in info["lr_stage"].items():
        best = lr_best(st["scores"])
        scores = ", ".join(f"{k}: {v}" for k, v in st["scores"].items())
        if best is None and st["chosen"] is None:
            detail = f"it trained at no learning rate of the search ({scores}): it has no numbers to check"
            out.append(_check("lr stage", net, NA, detail))
        # a benchmark of 2.19.1 or older wrote the rates of its search with six digits
        elif None not in (best, st["chosen"]) and best in (
            st["chosen"],
            float(f"{st['chosen']:g}"),
        ):
            detail = (
                f"{st['chosen']:g} is the best of the stored search (seed {st['seed']}: {scores})"
            )
            out.append(_check("lr stage", net, PASS, detail))
        else:
            detail = f"{st['chosen']} is not the best of the stored search ({scores})"
            out.append(_check("lr stage", net, FAIL, detail))
    for ref in info["references"]:
        out.append(_check("references", ref["name"], NA, "stored number of the design run, not "
                          "repeated here (its hash is checked); everything else is repeated"))  # fmt: skip
    bad = []
    for unit in pack["units"]:
        val, test = _view_scores(info["views"][unit["trial"]])
        stored = unit["stored"]
        if (val, test) != (stored["val"].get("score"), stored["test"].get("score")):
            bad.append(unit["label"])
    if bad:
        out.append(_check("table", ", ".join(bad), FAIL, "the stored score of this run differs from "
                          "the one the table was built from"))  # fmt: skip
    if _no_dlnet():
        out.append(_check("table", "benchmark.json", SKIP, f"needs DLNet {pack['dlnet']} to rebuild "
                          "the table with its own functions (the statistics are not copied here)"))  # fmt: skip
        return out
    stored, built, text, same = rebuilt_table(pack, folder)
    problems = compare_tables(stored, built, same)
    if same:
        problems += [f"{f}: is not what DLNet builds again (byte for byte)" for f in text]
    if problems:
        out.append(_check("table", "benchmark.json", FAIL, "; ".join(problems)))
        return out
    said = f"numbers equal within a relative {REL_TOL:g}, the words of every verdict equal"
    if same:
        out.append(_check("table", "benchmark.json", PASS, f"{said}; benchmark.md and benchmark.tex "
                          "equal byte for byte"))  # fmt: skip
        return out
    import dlnet

    out.append(_check("table", "benchmark.json", PASS, said))
    out.append(_check("table", "benchmark.md, benchmark.tex", NA, f"written by DLNet {pack['dlnet']}, "
                      f"this is {dlnet.__version__}: not compared byte for byte (the numbers of "
                      "benchmark.json were)"))  # fmt: skip
    return out


def probe_env(device: str) -> dict:
    """The `env` of a run made here: device kind, threads, torch and CUDA build, GPU name (a
    child process with the same environment as a re-run)."""
    code = (
        "import json, sys, torch;"
        "d = torch.device(sys.argv[1]);"
        "print(json.dumps({'device': d.type, 'threads': torch.get_num_threads(),"
        " 'torch': torch.__version__, 'cuda': torch.version.cuda,"
        " 'gpu': torch.cuda.get_device_name(d) if d.type == 'cuda' else None}))"
    )
    proc = subprocess.run(
        [sys.executable, *_PATH_GUARD, "-c", code, device],
        env=child_env(),
        cwd=Path(
            sys.executable
        ).anchor,  # nobody plants a torch.py there, unlike the workspace (BUG-324)
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    return json.loads(proc.stdout) if proc.returncode == 0 else {}


def check_project(
    pack: dict, folder: Path, paths: dict, scratch: Path, device: str, mode: str, say
) -> list[dict]:
    """An experiment of a project. `eval` scores the stored models with the project's own
    `scripts/eval.py` and compares the test scores; `train` runs `scripts/train.py` again
    (`--allow-dirty`: a copy has no git) and compares every stored metric."""
    proj, check = pack["project"], "re-evaluate" if mode == "eval" else "retrain"
    tested = any(k.startswith("test") for r in proj["seeds"] for k in r["metrics"])
    if mode == "eval" and not tested:
        return [
            _check(
                check,
                proj["exp"],
                NA,
                "no test score is stored (scripts/eval.py was not run for this experiment)",
            )
        ]
    work = scratch / f"project-{mode}"
    shutil.copytree(folder / proj["root"], work)
    for entry in pack["data"]:
        target = work / "data" / entry["rel"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths[entry["key"]], target)
    if mode == "train":
        shutil.rmtree(work / "runs" / proj["exp"])
    seeds = [str(s["seed"]) for s in proj["seeds"]]
    steps = [["scripts/train.py", proj["exp"], "--allow-dirty"]] if mode == "train" else []
    steps += [["scripts/eval.py", proj["exp"]]] if tested else []
    for step in steps:
        say(f"  {mode}: python {' '.join(step)} --seeds {' '.join(seeds)}")
        cmd = [*python_cmd(), *step, "--seeds", *seeds, "--device", device]
        proc = subprocess.run(
            cmd,
            cwd=work,
            env=child_env(),
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
            return [
                _check(
                    check,
                    proj["exp"],
                    FAIL,
                    f"{step[0]} exited {proc.returncode}: " + " | ".join(tail),
                )
            ]
    now = probe_env(device)
    keep = (lambda k: k.startswith("test")) if mode == "eval" else (lambda k: True)
    units = [
        {
            "group": proj["exp"],
            "stored": {"metrics": {k: v for k, v in r["metrics"].items() if keep(k)}},
        }
        for r in proj["seeds"]
    ]
    got = []
    for run, unit in zip(proj["seeds"], units, strict=True):
        info = work / "runs" / proj["exp"] / f"seed-{run['seed']}" / "run.json"
        unit |= {"label": f"{proj['exp']} seed {run['seed']}", "env": run.get("env")}
        metrics = json.loads(info.read_text(encoding="utf-8"))["metrics"]
        got.append({"metrics": metrics, "env": now})
    return compare_units(units, got, check)


def candidate_numbers(row: dict) -> dict[str, float]:
    """The numbers of one Top-K entry of a leaderboard: mean validation, test score and the
    validation and test score of every run (`runs.val.0`, ...)."""
    runs = row.get("runs") or {}
    flat = {"val_mean": row.get("val_mean"), "test.score": (row.get("test") or {}).get("score")}
    for split in ("val", "test"):
        flat.update({f"runs.{split}.{i}": v for i, v in enumerate(runs.get(split) or [])})
    return flatten(flat)


def check_replay(pack: dict, paths: dict, scratch: Path, device: str, say) -> list[dict]:
    """Run the design again (`dlnet design`, an epoch budget) and compare the leaderboard."""
    rep = pack["replay"]
    if not rep["replayable"]:
        return [
            _check("retrain", "design", SKIP, "cannot be run again: " + "; ".join(rep["reasons"]))
        ]
    if _no_dlnet():
        return [
            _check(
                "retrain",
                "design",
                SKIP,
                f"needs DLNet {pack['dlnet']} "
                f"(the release of that number): the search itself is not standalone",
            )
        ]
    out_dir = scratch / "replay"
    argv = fill(rep["argv"], {**paths, "out": out_dir})
    say(f"  retrain: dlnet design (budget {rep['budget']})")
    proc = subprocess.run(
        [*dlnet_cmd(), *argv, "--device", device],
        env=child_env(),
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    board = out_dir / "leaderboard.json"
    if proc.returncode != 0 or not board.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return [
            _check(
                "retrain",
                "design",
                FAIL,
                f"dlnet design exited {proc.returncode}: " + " | ".join(tail),
            )
        ]
    return compare_replay(rep, json.loads(board.read_text(encoding="utf-8")))


def compare_replay(rep: dict, got: dict) -> list[dict]:
    """The check lines of a design run again: `got` is its `leaderboard.json`."""
    exact = same_machine(rep.get("env"), (got.get("budget") or {}).get("env"), training=True)
    names, now_names = [r["name"] for r in rep["stored"]], [r["name"] for r in got["top_k"]]
    if names != now_names:
        text = f"the Top-K is {now_names}, the pack stores {names}"
        if exact:
            return [_check("retrain", "design", FAIL, text, "exact")]
        text += ": on a GPU or another kind of machine close candidates can change places, so not judged"
        return [_check("retrain", "design", UNCHECKED, text)]
    out = []
    for stored, row in zip(rep["stored"], got["top_k"], strict=True):
        old, now = stored["numbers"], candidate_numbers(row)
        if exact:
            status, text = judge([(k, v, now.get(k, math.nan), None) for k, v in old.items()])
        else:
            runs = [
                (
                    {s: old[f"runs.{s}.{i}"] for s in ("val", "test")},
                    {s: now.get(f"runs.{s}.{i}", math.nan) for s in ("val", "test")},
                )
                for i in range(sum(k.startswith("runs.val.") for k in old))
            ]
            status, text = judge_means(runs, 2 * len(names))
        rule = "exact" if exact else "mean"
        out.append(_check("retrain", f"design {stored['name']}", status, text, rule))
    return out


def _no_dlnet() -> bool:
    if getattr(sys, "frozen", False):  # the installed program is DLNet
        return False
    proc = subprocess.run(
        [sys.executable, *_PATH_GUARD, "-c", "import dlnet"],
        cwd=Path(sys.executable).anchor,
        capture_output=True,
        check=False,
    )  # BUG-324
    return proc.returncode != 0


# ------------------------------------------------------------------ verify


def verify(folder, data=(), quick: bool = False, device: str = "cpu", say=None) -> dict:
    """Run the checks on the pack in `folder`; returns the report (see `format_report`)."""
    say = say or (lambda text: None)
    folder = Path(folder).resolve()
    if not (folder / manifest.NAME).is_file():
        raise PackError(f"{folder} is not a pack: it has no {manifest.NAME}")
    checks: list[dict] = []
    problems = manifest.tree_problems(folder)
    for text in problems:
        name, what = next(
            (text[: -len(sfx)], sfx.strip()) for sfx in HASH_WORDS if text.endswith(sfx)
        )
        checks.append(_check("hashes", name, FAIL, what))
    if problems:
        checks.append(_check("re-evaluate", "-", SKIP, "the pack was changed: nothing was run"))
        return _report(folder.name, "?", checks)
    n = len(json.loads((folder / manifest.NAME).read_text(encoding="utf-8"))["sha256"])
    checks.append(_check("hashes", f"{n} files", PASS, "every file is the one that was packed"))
    pack = read_pack(folder)
    if pack["kind"] == "benchmark":
        checks += check_benchmark(pack, folder)
    given = [Path(p).resolve() for p in data]
    paths, data_checks = find_data(pack, folder, given)
    checks += data_checks
    if any(c["status"] == FAIL for c in data_checks):
        checks.append(_check("re-evaluate", "-", SKIP, "the data is not the data of the pack"))
        return _report(pack["name"], pack["kind"], checks)
    if len(paths) < len(pack["data"]):
        checks.append(_check("re-evaluate", "-", SKIP, "needs the data: --data FILE"))
        return _report(pack["name"], pack["kind"], checks)
    say(f"plan: {plan_text(pack, quick)}")
    with tempfile.TemporaryDirectory(prefix="dlnet-pack-") as tmp:
        scratch = Path(tmp)
        if pack["kind"] == "experiment":
            checks += check_project(pack, folder, paths, scratch, device, "eval", say)
        else:
            checks += check_split(pack, folder, paths, scratch, device)
            checks += check_units(pack, folder, paths, scratch, device, "eval", say)
            if not pack["units"]:
                checks.append(
                    _check(
                        "re-evaluate",
                        "-",
                        NA,
                        "a design run keeps no weights: its "
                        "numbers come from the search, which is run again below",
                    )
                )
        if quick:
            checks.append(_check("retrain", "-", NA, "--quick"))
        elif pack["kind"] == "experiment":
            checks += check_project(pack, folder, paths, scratch, device, "train", say)
        elif pack.get("replay"):
            checks += check_replay(pack, paths, scratch, device, say)
        else:
            checks += check_units(pack, folder, paths, scratch, device, "train", say)
    return _report(pack["name"], pack["kind"], checks)


def _report(name: str, kind: str, checks: list[dict]) -> dict:
    failed = any(c["status"] == FAIL for c in checks)
    skipped = [c for c in checks if c["status"] in (SKIP, UNCHECKED)]
    return {
        "pack": name,
        "kind": kind,
        "checks": checks,
        "ok": not failed and not skipped,
        "failed": failed,
        "complete": not skipped,
    }


def format_report(report: dict) -> str:
    """The report as text: one line per check, the rule of each number, the verdict last."""
    lines = [f"pack {report['pack']} ({report['kind']})"]
    for c in report["checks"]:
        rule = f" [{c['rule']}]" if c["rule"] else ""
        lines.append(f"{SYMBOL[c['status']]}  {c['check']:<11} {c['subject']}{rule}: {c['detail']}")
    n = len(report["checks"])
    count = {s: sum(1 for c in report["checks"] if c["status"] == s) for s in SYMBOL}
    tail = ", ".join(f"{count[s]} {s}" for s in SYMBOL if count[s])
    if report["failed"]:
        verdict = "FAILED: " + tail
    elif not report["complete"]:
        verdict = f"INCOMPLETE: {tail}; what was skipped could not run, what is unchecked could not be judged"
    else:
        verdict = f"OK: {tail} ({n} checks)"
    return "\n".join([*lines, verdict])


def exit_code(report: dict) -> int:
    return 1 if report["failed"] else (0 if report["complete"] else 3)


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    """`python reproduce.py [--data FILE ...] [--quick]` (inside a pack: `root` is its folder)."""
    ap = argparse.ArgumentParser(prog="reproduce.py", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "folder", nargs="?", help="the pack folder (default: the folder of this script)"
    )
    ap.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="FILE",
        help="the data file (or the folder that holds it); repeat for several files",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="skip retraining (hashes, data, split, re-evaluation only)",
    )
    ap.add_argument("--device", default="cpu", help="cpu (default, repeatable bit for bit) | cuda")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    args = ap.parse_args(argv)
    folder = Path(args.folder) if args.folder else (root or Path(__file__).resolve().parent.parent)
    try:
        report = verify(
            folder,
            args.data,
            args.quick,
            args.device,
            say=lambda t: print(t, file=sys.stderr, flush=True),
        )
    except PackError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return exit_code(report)


if (
    __name__ == "__main__"
):  # pragma: no cover - the copy inside a pack runs as `python reproduce.py`
    raise SystemExit(main())
