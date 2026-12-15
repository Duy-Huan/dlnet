"""The error catalog: an id, a cause and a next step for every error a person can hit.

One table serves the three front ends. `CliError` (command line) and `ServiceError` (MCP tools and
dashboard) take an `error_id`; the CLI prints the next step under the message, an MCP tool error
carries it in its text and the dashboard API returns it as `error_id` and `next`.
tests/test_error_catalog.py fails when a raise site names an id that is missing here, when an entry
has no next step, or when an entry is never raised.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    cause: str
    next: str


CATALOG: dict[str, Entry] = {
    "E-PLUGIN-UNKNOWN": Entry(
        "The --plugin name is not one of the installed data plugins.",
        "Use --plugin auto, or one of the names listed in the message.",
    ),
    "E-DATA-MISSING": Entry(
        "The file given with --data does not exist.",
        "Check the path (relative to the current folder), or run `dlnet start` to try a built-in sample.",
    ),
    "E-DATA-TYPE": Entry(
        "The data file has an extension DLNet cannot read.",
        "Convert it to .csv, .npz, .npy or .mat (see doc/user-guide.md, data formats).",
    ),
    "E-TARGET-MISSING": Entry(
        "A CSV needs to know which column holds the label.",
        "Add --target <column>; the message lists the columns (the label is usually the last one).",
    ),
    "E-TARGET-UNKNOWN": Entry(
        "The --target name is not a column of the CSV.",
        "Pick one of the columns listed in the message; names are case-sensitive.",
    ),
    "E-CSV-UNREADABLE": Entry(
        "The CSV could not be parsed.",
        "Check that it has a header row and the same number of fields on every line.",
    ),
    "E-BUDGET-BAD": Entry(
        "The budget is not a time or an epoch count DLNet understands.",
        "Write it as 90s, 5m, 2h, 1h30m, or 400ep for a number of training epochs.",
    ),
    "E-BUDGET-ZERO": Entry(
        "A budget of zero leaves no time to train anything.",
        "Give a budget above zero, for example --budget 5m.",
    ),
    "E-BUDGET-LIMIT": Entry(
        "The server was started with a ceiling on the budget of one run.",
        "Ask for a shorter budget, or restart `dlnet serve` with a larger --max-budget.",
    ),
    "E-DEVICE-BAD": Entry(
        "The requested --device is not available on this machine.",
        "Use --device auto or cpu, or run `dlnet doctor` to see which accelerators torch can use.",
    ),
    "E-DATA-UNUSABLE": Entry(
        "The file was read but cannot be used for training (too few rows, no usable label).",
        "Fix the data as the message says; about 30 labelled rows are the minimum for a split.",
    ),
    "E-NO-CANDIDATE-LIMITS": Entry(
        "No network survived generation, or all were over the size limits.",
        "Loosen --max-params / --max-flops / --max-vram, or raise --per-family / --zoo.",
    ),
    "E-ALL-FAILED": Entry(
        "Every candidate failed or diverged during training.",
        "Check the data (scaling, label column) and read the [search] lines above for the cause.",
    ),
    "E-BUDGET-EXHAUSTED": Entry(
        "The budget ended before one candidate finished training, so there is no Top-1.",
        "Raise --budget as the message suggests, or lower --zoo / --per-family / --seeds.",
    ),
    "E-PAPER-NO-CARD": Entry(
        "`dlnet paper` was called without a card file.",
        "Pass one or more .yaml/.json cards, for example `dlnet paper check card.yaml`.",
    ),
    "E-NO-LEADERBOARD": Entry(
        "The folder has no leaderboard.json, so it is not a finished design run.",
        "Run `dlnet design ... --out <folder>` first, or point --out at a finished run.",
    ),
    "E-FILE-MISSING": Entry(
        "A file or folder named on the command line (a dataset, a card, a config) does not exist.",
        "Check the path (relative to the current folder) and the spelling.",
    ),
    "E-DISK-WRITE": Entry(
        "DLNet could not write its output (the disk is full, the folder is read-only or not yours).",
        "Free space or choose another --out folder; nothing half-written is left behind.",
    ),
    "E-DATA-EMPTY": Entry(
        "The data file has a header but no rows.",
        "Add rows to the file, or point --data at the right file.",
    ),
    "E-TARGET-REQUIRED": Entry(
        "Tabular data needs a target column and none was given.",
        "Add --target <column>; for .npz arrays leave --plugin auto.",
    ),
}


def lookup(error_id: str) -> Entry:
    """The entry of `error_id`; a KeyError for an id that is not in the catalog (a typo)."""
    return CATALOG[error_id]


def describe(error_id: str) -> dict:
    """`{"id", "cause", "next"}`, ready for JSON (dashboard and MCP)."""
    e = lookup(error_id)
    return {"id": error_id, "cause": e.cause, "next": e.next}


def next_step(exc: BaseException) -> str:
    """` next: ... [E-ID]` for an exception that carries an `error_id`, else an empty string."""
    eid = getattr(exc, "error_id", None)
    return f"next: {lookup(eid).next} [{eid}]" if eid else ""
