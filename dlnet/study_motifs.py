"""`dlnet study motifs`: which ops, op pairs and skip patterns recur in the well ranked designs of
the stored runs, per kind of data.

The store is the run folders `dlnet design` leaves behind: `leaderboard.json` (the exported top-K,
by rank) and the `config.yaml` of each package (the ArchSpec). A design is "well ranked" because it
is in the top-K of its run. Per kind of data (`plugin/input kind`, e.g. `image_classification/map`)
the unit is the RUN, not the design (the top-K of one run are relatives: one search, often parents
and children), so a motif is counted once per run whose top-K contains it, and the interval is the
Wilson score interval (95%) of runs-with-the-motif / runs of that kind.

Motifs of one design (`ops` of the spec in the order of the spec; the glue every network has,
`act`, `norm`, `dropout`, `tokens`, `pos`, is left out so it does not drown the rest):
  `op`          the op occurs
  `a -> b`      b follows a (consecutive in the order of the spec, glue skipped)
  `res(op)`     the op sits inside a skip connection (also `moe(op)`, `rep(op)`, `par(op)`)

With fewer runs of a kind than `min_runs` (default 5) the kind says "too few runs" and lists no
motif: no ranking from a handful of runs. What this does NOT show: only the top-K are stored, not
the candidates that lost, so there is no base rate: a motif that is in every winner may be in every
candidate too (it is then a common building block, not a reason to win). The words say
"recurs", never "causes" or "makes better".
"""

from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path
from typing import Any

from . import latex
from .service import ServiceError
from .study_stats import tex
from .zoo.core import OPS
from .zoo.space import walk

GLUE = frozenset({"act", "norm", "dropout", "tokens", "pos"})
WRAP = ("res", "moe", "rep", "par")
MIN_RUNS = 5
Z = 1.959964  # two-sided 95%


def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    """Wilson score interval of a share k / n (Wilson 1927): better than the normal one for small n."""
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def motifs_of(spec) -> set[str]:
    """Every motif of one spec (see the module docstring)."""
    leaves, found = [], set()
    for _, node in walk(spec):
        if node["op"] in OPS and node["op"] not in GLUE:
            leaves.append(node["op"])
    wrapped = _wrapped(spec)
    found |= set(leaves) | {f"{a} -> {b}" for a, b in pairwise(leaves)} | wrapped
    return found


def _wrapped(spec, inside=()) -> set[str]:
    """`res(op)`-style motifs: a leaf below a skip, mixture, repeat or parallel node."""
    if isinstance(spec, list):
        return {m for s in spec for m in _wrapped(s, inside)}
    out = set()
    op = spec["op"]
    if op in OPS and op not in GLUE:
        out |= {f"{w}({op})" for w in inside}
    for key in ("body", "branches", "experts", "stages"):
        sub = spec.get(key)
        if isinstance(sub, dict) and key == "experts":
            sub = sub["body"]
        if isinstance(sub, (dict, list)):
            out |= _wrapped(sub, (*inside, op) if op in WRAP else inside)
    return out


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _runs_in(roots) -> list[Path]:
    out = []
    for root in map(Path, roots):
        if (root / "leaderboard.json").exists():
            out.append(root)
        else:
            out += (
                sorted(d for d in root.iterdir() if (d / "leaderboard.json").exists())
                if root.is_dir()
                else []
            )
    return out


def package_in(run: Path, name) -> Path:
    """The package folder `name` of the run folder `run`. The name comes from a file
    (`leaderboard.json`), which a client may have written: only a folder of the run itself is taken,
    never a path that leaves it."""
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".."):
        raise ServiceError(
            f"{run.name}/leaderboard.json names the package {name!r}, which is not a folder of the run",
            error_id="E-PACKAGE-INVALID",
        )
    return run / name


def scan(roots) -> dict:
    """`{"designs": [...], "skipped": [...]}` from run folders (a run folder itself, or a folder of them).
    A design: run, kind, rank, k (designs exported by the run), motifs. A run that cannot be read is
    in `skipped` with the reason, never dropped silently."""
    designs, skipped = [], []
    for run in _runs_in(roots):
        try:
            rows = _read(run / "leaderboard.json")["top_k"]
            mine = []
            for r in rows:
                cfg = _read(package_in(run, r["name"]) / "config.yaml")
                kind = f"{cfg['plugin']}/{cfg['arch']['input']['kind']}"
                mine.append({"run": str(run), "kind": kind, "rank": int(r["rank"]),
                             "motifs": sorted(motifs_of(cfg["arch"]["spec"]))})  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError) as e:
            skipped.append({"run": str(run), "reason": f"{type(e).__name__}: {str(e)[:120]}"})
            continue
        designs += [{**d, "k": len(mine)} for d in mine]
    return {"designs": designs, "skipped": skipped}


def analyze(found: dict, min_runs: int = MIN_RUNS) -> dict:
    """Per kind: runs, designs, `status` (`ok` | `too few runs`) and the motifs by the lower end of
    their interval (`low`), then runs, then name. A motif row: motif, runs, of, share, low, high,
    top1 (runs whose rank 1 has it), designs, rank_with / rank_without (mean relative rank of the
    designs with and without it; 0 is the best, descriptive only)."""
    if min_runs < 2:
        raise ServiceError(
            "--min-runs must be at least 2: a share of one run says nothing",
            error_id="E-ARGS-INVALID",
        )
    kinds: dict = {}
    for d in found["designs"]:
        kinds.setdefault(d["kind"], []).append(d)
    out = {}
    for kind, ds in sorted(kinds.items()):
        runs = sorted({d["run"] for d in ds})
        row: dict[str, Any] = {"runs": len(runs), "designs": len(ds), "status": "ok", "motifs": []}
        if len(runs) < min_runs:
            row["status"] = "too few runs"
            out[kind] = row
            continue
        rel = {id(d): (d["rank"] - 1) / (d["k"] - 1) if d["k"] > 1 else 0.0 for d in ds}
        names = sorted({m for d in ds for m in d["motifs"]})
        for m in names:
            has = [d for d in ds if m in d["motifs"]]
            no = [d for d in ds if m not in d["motifs"]]
            in_runs = {d["run"] for d in has}
            low, high = wilson(len(in_runs), len(runs))
            row["motifs"].append({
                "motif": m, "runs": len(in_runs), "of": len(runs), "share": len(in_runs) / len(runs),
                "low": low, "high": high, "designs": len(has),
                "top1": len({d["run"] for d in has if d["rank"] == 1}),
                "rank_with": sum(rel[id(d)] for d in has) / len(has),
                "rank_without": sum(rel[id(d)] for d in no) / len(no) if no else None,
            })  # fmt: skip
        row["motifs"].sort(key=lambda r: (-r["low"], -r["runs"], r["motif"]))
        out[kind] = row
    return {"kinds": out, "skipped": found["skipped"], "min_runs": min_runs}


NOTE = (
    "A motif is counted once per run whose top-K contains it; the interval is the Wilson 95% "
    "interval of runs-with-the-motif / runs of that kind. Only the top-K of each run are stored, "
    "not the candidates that lost, so these counts do not show whether a motif helps: a motif in "
    "every winner may be in every candidate. It recurs; no cause is claimed."
)


def markdown(res: dict, top: int = 15) -> str:
    lines = ["# Motifs of the well ranked designs", "", NOTE, ""]
    for kind, k in res["kinds"].items():
        lines += [f"## {kind}", ""]
        if k["status"] != "ok":
            few = f"Only {k['runs']} run(s) ({k['designs']} designs): too few runs"
            lines += [f"{few} (at least {res['min_runs']} are needed), so no ranking.", ""]
            continue
        lines += [f"{k['runs']} runs, {k['designs']} designs.", "",
                  "| motif | runs | share | 95% interval | rank 1 in | mean rank with / without |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for m in k["motifs"][:top]:
            wo = "-" if m["rank_without"] is None else f"{m['rank_without']:.2f}"
            lines.append(f"| {m['motif']} | {m['runs']}/{m['of']} | {m['share']:.2f} | "
                         f"[{m['low']:.2f}, {m['high']:.2f}] | {m['top1']} | {m['rank_with']:.2f} / {wo} |")  # fmt: skip
        lines.append("")
    if res["skipped"]:
        lines += ["## Runs that could not be read", ""]
        lines += [f"- `{s['run']}`: {s['reason']}" for s in res["skipped"]]
    return "\n".join(lines) + "\n"


def latex_table(res: dict, top: int = 10) -> str:
    """One booktabs table: the leading motifs of every kind that has enough runs."""
    lines = [r"% generated by dlnet study motifs; needs \usepackage{booktabs}", r"\begin{table}[t]",
             r"\centering", r"\begin{tabular}{llcc}", r"\toprule",
             r"Data kind & Motif & Runs & 95\% interval \\", r"\midrule"]  # fmt: skip
    for kind, k in res["kinds"].items():
        if k["status"] != "ok":
            lines.append(f"{latex.esc(kind)} & too few runs ({k['runs']}) & -- & -- \\\\")
            continue
        for m in k["motifs"][:top]:
            lines.append(f"{latex.esc(kind)} & {tex(m['motif'])} & {m['runs']}/{m['of']} & "
                         f"[{m['low']:.2f}, {m['high']:.2f}] \\\\")  # fmt: skip
    cap = latex.esc(NOTE)
    lines += [r"\bottomrule", r"\end{tabular}", f"\\caption{{{cap}}}", r"\label{tab:motifs}",
              r"\end{table}"]  # fmt: skip
    return "\n".join(lines) + "\n"
