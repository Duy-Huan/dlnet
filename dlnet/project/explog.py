"""The experiment log: `experiments/LOG.md`, one markdown table that tools and people both edit.

Columns (fixed order): ID, hypothesis, config, commit, data, result, mlflow, status. Text before and
after the table is kept. Standard library only; copied into generated projects as `lib/explog.py`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

COLUMNS = ("ID", "hypothesis", "config", "commit", "data", "result", "mlflow", "status")
# `merged` and `rejected` are written by the experiment merge and close of v2.11.0.
STATUSES = ("planned", "running", "done", "failed", "abandoned", "merged", "rejected")
EMPTY = "-"
ID_RE = re.compile(r"^E(\d{3,})$")
HEADER = "| " + " | ".join(COLUMNS) + " |"
SEPARATOR = "|" + "|".join("---" for _ in COLUMNS) + "|"
_CELL_SPLIT = re.compile(r"(?<!\\)\|")

INTRO = """# Experiment log

One row per experiment. The table is machine-readable: keep the columns and their order, one row
per line. Create rows with `dlnet project exp new "hypothesis"`; `scripts/train.py` fills commit,
data, result and status. A row whose status is `done` must name a clean commit.

"""


class LogError(ValueError):
    """The log is missing its table, a row is malformed, or an update names something unknown."""


def _escape(value: Any) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|") or EMPTY


def _cells(line: str) -> list[str]:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")) or len(stripped) < 2:
        raise LogError(f"not a table row: {line!r}")
    parts = _CELL_SPLIT.split(stripped[1:-1])
    return [p.strip().replace("\\|", "|") for p in parts]


def render_row(row: dict[str, str]) -> str:
    """One table line for `row` (missing columns become `-`)."""
    return "| " + " | ".join(_escape(row.get(c, EMPTY)) for c in COLUMNS) + " |"


def split(text: str) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """`(lines before the table, rows, lines after the table)`; `LogError` when malformed."""
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("|") and _cells(line) == list(COLUMNS):
            start = i
            break
    if start is None:
        raise LogError("experiments/LOG.md has no table with the columns " + ", ".join(COLUMNS))
    sep = lines[start + 1] if start + 1 < len(lines) else ""
    if not sep.strip().startswith("|") or set(sep.replace("|", "").replace(" ", "")) - {"-", ":"}:
        raise LogError("the line under the table header must be the |---| separator")
    rows: list[dict[str, str]] = []
    end = start + 2
    while end < len(lines) and lines[end].lstrip().startswith("|"):
        cells = _cells(lines[end])
        if len(cells) != len(COLUMNS):
            raise LogError(f"line {end + 1}: expected {len(COLUMNS)} cells, found {len(cells)}")
        rows.append(dict(zip(COLUMNS, cells, strict=True)))
        end += 1
    return lines[:start], rows, lines[end:]


def read_rows(path: Path | str) -> list[dict[str, str]]:
    """Every row of the log at `path`."""
    return split(Path(path).read_text(encoding="utf-8"))[1]


def write_rows(path: Path | str, rows: list[dict[str, str]]) -> None:
    """Rewrite the table of the log at `path`, keeping the text around it."""
    path = Path(path)
    head, _, tail = split(path.read_text(encoding="utf-8"))
    body = [HEADER, SEPARATOR, *(render_row(r) for r in rows)]
    path.write_text("\n".join([*head, *body, *tail]) + "\n", encoding="utf-8")


def new_log(path: Path | str) -> None:
    """Write an empty log (intro text and the table header) at `path`."""
    Path(path).write_text(INTRO + HEADER + "\n" + SEPARATOR + "\n", encoding="utf-8")


def next_id(rows: list[dict[str, str]]) -> str:
    """The next free experiment ID: `E001`, `E002`, ... (three digits, more after E999)."""
    nums = [int(m.group(1)) for r in rows if (m := ID_RE.match(r.get("ID", "")))]
    return f"E{max(nums, default=0) + 1:03d}"


def append_row(path: Path | str, row: dict[str, str]) -> None:
    """Add `row` at the end of the table."""
    if not ID_RE.match(row.get("ID", "")):
        raise LogError(f"bad experiment ID {row.get('ID')!r}; expected E001, E002, ...")
    rows = read_rows(path)
    if any(r["ID"] == row["ID"] for r in rows):
        raise LogError(f"experiment {row['ID']} is already in the log")
    write_rows(path, [*rows, row])


def update_row(path: Path | str, exp_id: str, **fields: str) -> dict[str, str]:
    """Change cells of the row `exp_id`; returns the new row."""
    unknown = sorted(set(fields) - set(COLUMNS[1:]))
    if unknown:
        raise LogError(f"unknown or fixed column(s): {', '.join(unknown)}")
    if "status" in fields and fields["status"] not in STATUSES:
        raise LogError(f"bad status {fields['status']!r}; one of {', '.join(STATUSES)}")
    rows = read_rows(path)
    for row in rows:
        if row["ID"] == exp_id:
            row.update({k: _escape(v) for k, v in fields.items()})
            write_rows(path, rows)
            return row
    raise LogError(f"experiment {exp_id} is not in the log")
