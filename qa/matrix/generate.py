"""Generate the QA matrix: all-pairs rows, exhaustive sub-matrices, the scenario list, the proof.

    python qa/matrix/generate.py            # rewrite qa/matrix/matrix.json and matrix.md
    python qa/matrix/generate.py --check    # exit 1 when the committed files are stale

Input: `axes.yaml` (axes, which values can be combined, exhaustive sub-matrices), the flow
inventory (`inventory.json`, built from the code by `inventory.py`) and `scenarios.py` (what each
scenario does). Output is deterministic: the same inputs give the same bytes.

Pairwise: a greedy all-pairs generator (stdlib only). A pair of values of two axes is *valid*
unless `requires` forbids it; every valid pair must appear in some row, and every row is valid as
a whole. `coverage()` re-checks that from the rows alone; tests/test_qa_matrix.py calls it.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AXES = HERE / "axes.yaml"
MATRIX_JSON = HERE / "matrix.json"
MATRIX_MD = HERE / "matrix.md"
sys.path.insert(0, str(HERE))

# ------------------------------------------------------------------ the small YAML subset


def _scalar(text: str):
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [_scalar(p) for p in _split(text[1:-1])] if text[1:-1].strip() else []
    if text.startswith("{") and text.endswith("}"):
        out = {}
        for part in _split(text[1:-1]):
            k, _, v = part.partition(":")
            out[k.strip()] = _scalar(v)
        return out
    return text.strip("\"'")


def _split(text: str) -> list[str]:
    """Split on commas that are not inside [] or {}."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return parts


def parse_yaml(text: str) -> dict:
    """Block mappings (2-space indent), flow lists/maps on one line, `- item` lists, # comments."""
    root: dict = {}
    # (indent of the key that opened it, container, the container it sits in, its key)
    stack: list[tuple[int, object, object, str]] = [(-1, root, None, "")]
    for raw in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", raw).rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        while stack[-1][0] >= indent:
            stack.pop()
        _, node, parent, pkey = stack[-1]
        if body.startswith("- "):
            if isinstance(node, dict) and not node and parent is not None:
                node = []  # an empty block that turns out to hold `- items`: it is a list
                parent[pkey] = node
                stack[-1] = (stack[-1][0], node, parent, pkey)
            if not isinstance(node, list):
                raise ValueError(f"list item outside a list: {raw!r}")
            node.append(_scalar(body[2:]))
            continue
        key, sep, value = body.partition(":")
        if not sep or not isinstance(node, dict):
            raise ValueError(f"bad line: {raw!r}")
        if value.strip():
            node[key.strip()] = _scalar(value)
        else:
            node[key.strip()] = {}
            stack.append((indent, node[key.strip()], node, key.strip()))
    return root


def load_axes() -> dict:
    return parse_yaml(AXES.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ pairwise


def allowed(spec: dict, a: str, v: str, b: str, w: str) -> bool:
    """May value v of axis a be combined with value w of axis b?"""
    rules = spec.get("requires", {})
    for x, xv, y, yw in ((a, v, b, w), (b, w, a, v)):
        rule = rules.get(x, {}).get(xv, {})
        if y in rule and yw not in rule[y]:
            return False
    return True


def valid_pairs(spec: dict) -> set[tuple]:
    axes = spec["axes"]
    names = list(axes)
    out = set()
    for a, b in itertools.combinations(names, 2):
        for v in axes[a]:
            for w in axes[b]:
                if allowed(spec, a, v, b, w):
                    out.add((a, v, b, w))
    return out


def _key(names: list[str], a: str, v: str, b: str, w: str) -> tuple:
    """The pair (a=v, b=w) in the canonical axis order."""
    return (a, v, b, w) if names.index(a) < names.index(b) else (b, w, a, v)


def _row_pairs(row: dict, names: list[str]) -> set[tuple]:
    return {(a, row[a], b, row[b]) for a, b in itertools.combinations(names, 2)}


def _complete(spec: dict, row: dict, names: list[str]) -> dict | None:
    """Backtracking completion of a partial row into a valid row (None when impossible)."""
    todo = [n for n in names if n not in row]
    if not todo:
        return dict(row)
    axis = todo[0]
    for v in spec["axes"][axis]:
        if all(allowed(spec, axis, v, k, row[k]) for k in row):
            got = _complete(spec, {**row, axis: v}, names)
            if got:
                return got
    return None


def pairwise(spec: dict) -> tuple[list[dict], list[tuple]]:
    """(rows, unreachable pairs). Deterministic greedy: seed with the first uncovered pair."""
    axes = spec["axes"]
    names = list(axes)
    uncovered = sorted(valid_pairs(spec))
    unreachable: list[tuple] = []
    rows: list[dict] = []
    todo = set(uncovered)
    for seed in uncovered:
        if seed not in todo:
            continue
        a, v, b, w = seed
        row: dict = {a: v, b: w}
        for axis in names:
            if axis in row:
                continue
            best, gain = None, -1
            for cand in axes[axis]:
                if not all(allowed(spec, axis, cand, k, row[k]) for k in row):
                    continue
                g = sum(_key(names, axis, cand, k, row[k]) in todo for k in row)
                if g > gain:
                    best, gain = cand, g
            if best is None:
                break
            row[axis] = best
        if len(row) < len(names):
            full = _complete(spec, {a: v, b: w}, names)
            if full is None:
                unreachable.append(seed)
                todo.discard(seed)
                continue
            row = full
        rows.append({n: row[n] for n in names})
        todo -= _row_pairs(row, names)
    return rows, unreachable


def coverage(spec: dict, rows: list[dict]) -> dict:
    """What the rows cover, recomputed from the rows alone (the proof the test relies on)."""
    names = list(spec["axes"])
    need = valid_pairs(spec)
    have = set()
    bad_rows = []
    for r in rows:
        have |= _row_pairs(r, names)
        if any(not allowed(spec, a, r[a], b, r[b]) for a, b in itertools.combinations(names, 2)):
            bad_rows.append(r)
    return {"valid_pairs": len(need), "uncovered": sorted(need - have), "invalid_rows": bad_rows}


# ------------------------------------------------------------------ the scenario list


def build(spec: dict | None = None) -> dict:
    """The whole matrix as data: rows, exhaustive sets, scenarios, coverage numbers."""
    import scenarios

    spec = spec or load_axes()
    rows, unreachable = pairwise(spec)
    cov = coverage(spec, rows)
    scs = scenarios.all_scenarios(spec, rows)
    return {
        "axes": spec["axes"],
        "pairwise": {
            "rows": len(rows),
            "valid_pairs": cov["valid_pairs"],
            "uncovered_pairs": len(cov["uncovered"]),
            "unreachable_pairs": [list(p) for p in unreachable],
        },
        "rows": rows,
        "journeys": spec.get("journeys", {}),
        "scenarios": scs,
    }


def dumps(matrix: dict) -> str:
    return json.dumps(matrix, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def render_md(matrix: dict, inventory: dict) -> str:
    scs = matrix["scenarios"]
    tiers: dict[str, int] = {}
    for s in scs:
        tiers[s["tier"]] = tiers.get(s["tier"], 0) + 1
    covered = {c for s in scs for c in s["covers"]}
    by_group: dict[str, list[dict]] = {}
    for s in scs:
        by_group.setdefault(s["group"], []).append(s)
    p = matrix["pairwise"]
    lines = [
        "# QA matrix",
        "",
        "Generated by `python qa/matrix/generate.py` from `axes.yaml`, `inventory.json` and",
        "`scenarios.py`; do not edit. `tests/test_qa_matrix.py` proves the coverage below.",
        "",
        (
            f"- Inventory: {len(inventory)} flow items, {len(covered & set(inventory))} covered by "
            "at least one scenario (the test fails below 100%)."
        ),
        (
            f"- Pairwise: {p['rows']} rows cover {p['valid_pairs']} valid pairs of "
            f"{len(matrix['axes'])} axes ({p['uncovered_pairs']} uncovered, "
            f"{len(p['unreachable_pairs'])} unreachable)."
        ),
        (
            f"- Journeys: {len(matrix['journeys'])} ("
            + ", ".join(matrix["journeys"])
            + ") through "
            f"{sum(len(v) for v in matrix['journeys'].values())} journey x entry scenarios (`J-<journey>-<entry>`)."
        ),
        f"- Scenarios: {len(scs)} ({', '.join(f'{v} {k}' for k, v in sorted(tiers.items()))}).",
        "",
        "Tiers: `automated` run by `run_matrix.py` on a real install; `agent` need a logged-in AI CLI;",
        "`human` cannot run on this machine (listed with the exact steps).",
        "",
        "## Axes",
        "",
    ]
    for a, vals in matrix["axes"].items():
        lines.append(f"- **{a}** ({len(vals)}): {', '.join(vals)}")
    lines += ["", "## Scenarios", ""]
    for g in sorted(by_group):
        lines += [
            f"### {g} ({len(by_group[g])})",
            "",
            "| ID | Tier | Title | Covers |",
            "|---|---|---|---|",
        ]
        for s in by_group[g]:
            cov = ", ".join(s["covers"][:3]) + (
                f" (+{len(s['covers']) - 3})" if len(s["covers"]) > 3 else ""
            )
            lines.append(f"| {s['id']} | {s['tier']} | {s['title'].replace('|', '/')} | {cov} |")
        lines.append("")
    pend = [s for s in scs if s.get("pending")]
    if pend:
        lines += ["## Pending features", "",
                  ("Written before the feature exists. They run, must fail cleanly and are reported "
                  "PENDING; the runner flags UNEXPECTED PASS when the mark should be removed."), ""]  # fmt: skip
        lines += [f"- **{s['id']}** {s['pending']}" for s in pend] + [""]
    lines += ["## Not automated (human tier)", ""]
    for s in scs:
        if s["tier"] == "human":
            lines.append(f"- **{s['id']}** {s['title']}: {s.get('reason', '')}")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    import inventory

    matrix = build()
    js, md = dumps(matrix), render_md(matrix, inventory.load())
    if args.check:
        stale = [
            p.name
            for p, t in ((MATRIX_JSON, js), (MATRIX_MD, md))
            if not p.is_file() or p.read_text(encoding="utf-8") != t
        ]
        if stale:
            print(f"stale: {', '.join(stale)}; run `python qa/matrix/generate.py`")
            return 1
        return 0
    MATRIX_JSON.write_text(js, encoding="utf-8")
    MATRIX_MD.write_text(md, encoding="utf-8")
    print(f"{len(matrix['scenarios'])} scenarios, {matrix['pairwise']['rows']} pairwise rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
