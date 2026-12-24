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

A number is compared by ONE of two rules, and the report names the rule of every number:

  exact   bit for bit. Holds on the CPU with one thread and on one GPU, with the same torch build
          (device kind, torch version, CUDA version and GPU name all equal to the run that made the
          number, read from the `env` stored with it).
  spread  anywhere else: the new number may differ from the stored one by at most the standard
          deviation (n - 1) of the stored numbers of the same group over their seeds. With one seed
          there is no spread: the number is `unchecked`, not passed.

A tolerance is never widened to make a check pass. Exit code: 0 everything that ran passed and
everything was run (`--quick` and `unchecked` numbers are said in the report), 1 a check failed,
3 something could not run (no data, a design that cannot be replayed).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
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


def rule_of(stored: dict | None, now: dict | None) -> str:
    """`exact` when the number was made on the same kind of machine as the one that repeats it
    (see the module text), else `spread`."""
    if not stored or not now:
        return "spread"
    keys = ("device", "torch", "cuda")
    if any(stored.get(k) != now.get(k) for k in keys):
        return "spread"
    if now.get("device") == "cpu":
        return "exact" if stored.get("threads") == 1 and now.get("threads") == 1 else "spread"
    gpu = stored.get("gpu")
    return "exact" if gpu and gpu == now.get("gpu") else "spread"


def spread_of(values: list[float]) -> float | None:
    """Sample standard deviation (n - 1) of the stored numbers of a group; None below two."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def judge(pairs: list[tuple[str, float, float, float | None]], rule: str) -> tuple[str, str]:
    """`(status, text)` of numbers `(name, stored, got, spread)` under `rule`. `exact`: equal.
    `spread`: within the spread; no spread (one seed) leaves the number `unchecked`."""
    bad, unknown = [], []
    for name, want, got, spread in pairs:
        if rule == "exact":
            ok = got == want
        elif spread is None:
            unknown.append(name)
            continue
        else:
            ok = abs(got - want) <= spread
        if not ok:
            tol = "" if rule == "exact" else f", allowed +-{spread:.6g}"
            bad.append(f"{name}: stored {want!r}, now {got!r}{tol}")
    if bad:
        return FAIL, "; ".join(bad)
    if unknown:
        return UNCHECKED, f"one seed, so no spread to compare with: {', '.join(unknown)}"
    return PASS, f"{len(pairs)} number(s)"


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
    carries, then the files or folders the reviewer gave (by name, by `rel` path, else by hash)."""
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
        digest = _sha256(candidates[0])
        if digest == entry["sha256"]:
            found[entry["key"]] = candidates[0]
            checks.append(_check("data", name, PASS, f"sha256 {digest[:16]}"))
        else:
            checks.append(
                _check(
                    "data",
                    name,
                    FAIL,
                    f"{candidates[0]} has sha256 {digest}, the "
                    f"pack was made with {entry['sha256']}: not the same data",
                )
            )
    return found, checks


def _check(check: str, subject: str, status: str, detail: str = "", rule: str = "") -> dict:
    return {"check": check, "subject": subject, "status": status, "rule": rule, "detail": detail}


# ------------------------------------------------------------------ running things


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
        check=False,
    )
    result = track / "result.json"
    if proc.returncode != 0 or not result.is_file():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-4:]
        return {"error": f"train.py exited {proc.returncode}: " + " | ".join(tail)}
    doc = json.loads(result.read_text(encoding="utf-8"))
    shutil.rmtree(work, ignore_errors=True)  # a study can have hundreds of units
    return doc


def group_spreads(units: list[dict], unit: dict) -> dict[str, float | None]:
    """Spread of each stored number of `unit`'s group over the seeds of the group. With three seeds
    or more the number being judged is left out of its own tolerance: a forged outlier would
    otherwise widen the spread that has to catch it."""
    group = [u for u in units if u["group"] == unit["group"]]
    others = [u for u in group if u["stored"] is not unit["stored"]]
    same = [flatten(u["stored"]) for u in (others if len(group) >= 3 else group)]
    return {k: spread_of([s[k] for s in same if k in s]) for k in flatten(unit["stored"])}


def compare_unit(units: list[dict], unit: dict, got: dict) -> dict:
    """The check line of one unit: its stored numbers against `got` (a `result.json`)."""
    if "error" in got:
        return _check("run", unit["label"], FAIL, got["error"])
    stored, now = flatten(unit["stored"]), flatten({k: got[k] for k in unit["stored"] if k in got})
    rule = rule_of(unit.get("env"), got.get("env"))
    spreads = group_spreads(units, unit)
    missing = [k for k in stored if k not in now]
    if missing:
        return _check("run", unit["label"], FAIL, f"the run did not report {missing[0]}", rule)
    status, text = judge([(k, stored[k], now[k], spreads[k]) for k in stored], rule)
    return _check("run", unit["label"], status, text, rule)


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
    out = []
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
        got = run_package(folder, unit, fill_flags(unit["flags"], paths, device), scratch, mode)
        line = compare_unit(pack["units"], unit, got)
        line["check"] = "re-evaluate" if mode == "eval" else "retrain"
        out.append(line)
    return out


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


def rebuilt_table(pack: dict, folder: Path) -> tuple[dict, dict, list[str], bool]:
    """`(stored, rebuilt, text files that differ, same version)`: the table DLNet builds again from
    the stored state and per-seed scores (`Benchmarks.export`: `benchmark_stats`, `study_stats`)
    against the stored `benchmark.json`, `.md` and `.tex`."""
    from types import SimpleNamespace

    import dlnet
    from dlnet import benchmark  # needs DLNet: the statistics are not copied into the pack

    info = pack["benchmark"]
    with tempfile.TemporaryDirectory(prefix="dlnet-table-") as tmp:
        root = Path(tmp)
        again = root / benchmark.DIR / info["name"]
        again.mkdir(parents=True)
        shutil.copy2(folder / "benchmark" / "state.json", again / "state.json")
        views = info["views"]
        ws = SimpleNamespace(root=root, rel=lambda path: str(Path(path).relative_to(root)))
        shim = SimpleNamespace(ws=ws, get=lambda tid: dict(views[tid]))
        benchmark.Benchmarks(shim).export(info["name"])
        stored = json.loads((folder / "benchmark" / "benchmark.json").read_text(encoding="utf-8"))
        built = json.loads((again / "benchmark.json").read_text(encoding="utf-8"))
        text = [
            f"benchmark/{n}"
            for n in ("benchmark.md", "benchmark.tex")
            if (again / n).read_bytes() != (folder / "benchmark" / n).read_bytes()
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
        if best == st["chosen"]:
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
        [sys.executable, "-c", code, device],
        env=child_env(),
        capture_output=True,
        text=True,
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
            cmd, cwd=work, env=child_env(), capture_output=True, text=True, check=False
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
    out = []
    for run, unit in zip(proj["seeds"], units, strict=True):
        info = work / "runs" / proj["exp"] / f"seed-{run['seed']}" / "run.json"
        got = json.loads(info.read_text(encoding="utf-8"))
        line = compare_unit(
            units,
            {**unit, "label": f"{proj['exp']} seed {run['seed']}", "env": run.get("env")},
            {"metrics": got["metrics"], "env": now},
        )
        out.append({**line, "check": check})
    return out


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
    got = json.loads(board.read_text(encoding="utf-8"))
    rule = rule_of(rep.get("env"), (got.get("budget") or {}).get("env"))
    names, now_names = [r["name"] for r in rep["stored"]], [r["name"] for r in got["top_k"]]
    if names != now_names:
        return [
            _check(
                "retrain",
                "design",
                FAIL,
                f"the Top-K is {now_names}, the pack stores {names}",
                rule,
            )
        ]
    out = []
    for stored, row in zip(rep["stored"], got["top_k"], strict=True):
        now = candidate_numbers(row)
        pairs = [
            (k, v, now.get(k, math.nan), stored["spread"][k]) for k, v in stored["numbers"].items()
        ]
        status, text = judge(pairs, rule)
        out.append(_check("retrain", f"design {stored['name']}", status, text, rule))
    return out


def _no_dlnet() -> bool:
    if getattr(sys, "frozen", False):  # the installed program is DLNet
        return False
    proc = subprocess.run([sys.executable, "-c", "import dlnet"], capture_output=True, check=False)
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
    n = len(json.loads((folder / manifest.NAME).read_text())["sha256"])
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
    skipped = [c for c in checks if c["status"] == SKIP]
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
        verdict = f"INCOMPLETE: {tail}; what was skipped could not run"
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
