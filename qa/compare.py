"""Compare two QA runs: what got worse between releases.

    python qa/compare.py 2.12.0 2.15.0              # reads qa/reports/<version>/
    python qa/compare.py 2.12.0 2.15.0 --out diff.md

A run is read from `results.json` (the format of `qa/release_qa.py`) or, for the releases before it,
from the Markdown reports `matrix-*-container.md`, `matrix-*-installed.md` and `stress.md`. Reported:

* PASS -> FAIL, SKIPPED, NOT RUN, BLOCKED: a row that worked and does not any more;
* gone: a row of the old run that the new run does not have;
* time growth: a row that took at least `TIME_RATIO` times as long and at least `TIME_ABS_S` seconds
  longer (a smaller change is the noise of a loaded machine; the rule is printed in the report);
* memory growth: a measured `rss` / `_mb` / `_pct` value that grew by `MEM_RATIO` and `MEM_ABS`.

Exit code 1 when a PASS row became FAIL or disappeared, else 0. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE / "reports"
TIME_RATIO, TIME_ABS_S = 1.5, 20.0  # noise: below both, a row is "the same speed"
MEM_RATIO, MEM_ABS = 1.25, 50.0  # megabytes (or percent points for *_pct)
STATES = ("PASS", "FAIL", "SKIPPED", "NOT RUN", "BLOCKED", "PENDING", "UNEXPECTED PASS")
WORSE = {"FAIL", "SKIPPED", "NOT RUN", "BLOCKED"}
MEM_KEY = re.compile(r"(rss|_mb$|_pct$)")


def _seconds(text: str) -> float | None:
    m = re.match(r"\s*(\d+(?:\.\d+)?)s\b", text)
    return float(m.group(1)) if m else None


def parse_markdown_rows(text: str) -> dict[str, dict]:
    """Rows of a `| ID | ... | Result | Detail |` table of a matrix or stress report."""
    rows: dict[str, dict] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not line.startswith("|") or cells[0] in ("ID", "---", ""):
            continue
        state = next((c for c in cells[1:-1] if c in STATES), None)
        if state:
            rows[cells[0]] = {"state": state, "seconds": _seconds(cells[-1]), "metrics": {}}
    return rows


def parse_measured(text: str) -> dict[str, dict]:
    """`### S5: title` followed by `- measured: a=1, b=2` of a stress report."""
    out: dict[str, dict] = {}
    sid = None
    for line in text.splitlines():
        m = re.match(r"### (S\d+):", line)
        if m:
            sid = m.group(1)
        elif sid and line.startswith("- measured:"):
            vals = {}
            for part in line.removeprefix("- measured:").split(","):
                k, _, v = part.strip().partition("=")
                try:
                    vals[k] = float(v)
                except ValueError:
                    continue
            out[sid] = vals
    return out


def load(version: str, reports: Path = REPORTS) -> dict[str, dict]:
    d = reports / version
    if not d.is_dir():
        raise FileNotFoundError(f"no report folder {d}")
    rows: dict[str, dict] = {}
    js = d / "results.json"
    if js.is_file():
        for r in json.loads(js.read_text(encoding="utf-8")).get("rows", []):
            rows[r["id"]] = {
                "state": r["state"],
                "seconds": r.get("seconds"),
                "metrics": r.get("metrics") or {},
            }
        return rows
    for f in sorted(d.glob("matrix-*-container.md")) + sorted(d.glob("matrix-*-installed.md")):
        rows.update(parse_markdown_rows(f.read_text(encoding="utf-8")))
    stress = d / "stress.md"
    if stress.is_file():
        text = stress.read_text(encoding="utf-8")
        rows.update(parse_markdown_rows(text))
        for sid, vals in parse_measured(text).items():
            if sid in rows:
                rows[sid]["metrics"] = vals
    if not rows:
        raise FileNotFoundError(f"{d} has no results.json, matrix-*.md or stress.md")
    return rows


def compare(old: dict[str, dict], new: dict[str, dict]) -> dict:
    out: dict[str, list] = {
        "worse": [],
        "gone": [],
        "new": [],
        "fixed": [],
        "slower": [],
        "memory": [],
    }
    for rid, o in sorted(old.items()):
        n = new.get(rid)
        if n is None:
            if o["state"] == "PASS":
                out["gone"].append((rid, o["state"]))
            continue
        if o["state"] == "PASS" and n["state"] in WORSE:
            out["worse"].append((rid, o["state"], n["state"]))
        if o["state"] == "FAIL" and n["state"] == "PASS":
            out["fixed"].append((rid, "FAIL", "PASS"))
        a, b = o.get("seconds"), n.get("seconds")
        if (
            o["state"] == n["state"] == "PASS"
            and a
            and b
            and b >= a * TIME_RATIO
            and b - a >= TIME_ABS_S
        ):
            out["slower"].append((rid, a, b))
        for k, v in sorted((n.get("metrics") or {}).items()):
            ov = (o.get("metrics") or {}).get(k)
            grew = isinstance(ov, (int, float)) and isinstance(v, (int, float)) and ov > 0
            floor = 5.0 if k.endswith("_pct") else MEM_ABS
            if MEM_KEY.search(k) and grew and v >= ov * MEM_RATIO and v - ov >= floor:
                out["memory"].append((f"{rid} {k}", ov, v))
    out["new"] = [(rid, n["state"]) for rid, n in sorted(new.items()) if rid not in old]
    return out


def render(old_v: str, new_v: str, diff: dict, n_old: int, n_new: int) -> str:
    lines = [f"# QA comparison: {old_v} -> {new_v}", "",
             (f"{n_old} rows in {old_v}, {n_new} in {new_v}. Noise rule: a row is slower only when it took "
             f"x{TIME_RATIO} as long and at least {TIME_ABS_S:.0f} s more; memory grows when x{MEM_RATIO} and "
             f"{MEM_ABS:.0f} MB (5 points for percentages) more."), ""]  # fmt: skip

    def table(title, head, rows, fmt):
        lines.append(f"## {title} ({len(rows)})")
        lines.append("")
        if not rows:
            lines.extend(["none", ""])
            return
        lines.extend([f"| {head} |", "|" + "---|" * (head.count("|") + 1)])
        lines.extend(f"| {fmt(*r)} |" for r in rows)
        lines.append("")

    table(
        "Rows that worked and do not any more",
        "Row | Before | Now",
        diff["worse"],
        lambda r, a, b: f"{r} | {a} | {b}",
    )
    table("Rows that are gone", "Row | Before", diff["gone"], lambda r, a: f"{r} | {a}")
    table(
        "Slower",
        "Row | Before (s) | Now (s)",
        diff["slower"],
        lambda r, a, b: f"{r} | {a:g} | {b:g}",
    )
    table(
        "More memory",
        "Measure | Before | Now",
        diff["memory"],
        lambda r, a, b: f"{r} | {a:g} | {b:g}",
    )
    table(
        "Fixed (FAIL -> PASS)",
        "Row | Before | Now",
        diff["fixed"],
        lambda r, a, b: f"{r} | {a} | {b}",
    )
    table("New rows", "Row | Now", diff["new"], lambda r, b: f"{r} | {b}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--reports", type=Path, default=REPORTS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    try:
        old, new = load(args.old, args.reports), load(args.new, args.reports)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    diff = compare(old, new)
    text = render(args.old, args.new, diff, len(old), len(new))
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return (
        1 if diff["worse"] and any(s == "FAIL" for _, _, s in diff["worse"]) or diff["gone"] else 0
    )


if __name__ == "__main__":  # pragma: no cover - script entry
    sys.exit(main())
