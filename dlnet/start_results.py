"""Step 4 of `dlnet start`: what came out, for a reader who trains networks for the first time.

The decision is the one of `export.verdict` (paired, on the samples both share); this module only says it
in plain words, names what limits it, and prints commands for these data that work when copied."""

from __future__ import annotations

import sys
from pathlib import Path

from .cli_util import command_line, parse_budget_mode
from .plain_words import metric, several, shown

JSON_KEYS = (
    "measured",
    "better",
    "network",
    "baseline",
    "verdict",
    "advice",
    "statistics",
    "cautions",
)
LONGER, LONGER_SECONDS = "10m", 600
PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _score(row: dict) -> float | None:
    test = row.get("test")
    return test.get("score") if isinstance(test, dict) else test


def _entry(row: dict | None, val: str, name: str) -> dict | None:
    if not row:
        return None
    test = _score(row)
    out = {"name": row["name"], "val": row[val], "test": test, "val_shown": shown(name, row[val])}
    return {**out, "test_shown": "-" if test is None else shown(name, test)}


def _best_reference(board: dict) -> dict | None:
    named = (board.get("verdict") or {}).get("best_reference")
    rows = board.get("reference") or []
    best = max(rows, key=lambda r: r["val"], default=None)
    return next((r for r in rows if r["name"] == named), best)


def verdict_words(board: dict, facts: dict) -> tuple[str, str]:
    """(who is better, what to do now)."""
    from . import paired
    from .export import _worse

    v = board["verdict"]
    ref = v.get("best_reference")
    noun = "tile" if facts.get("split_by") in ("region", "tile") else facts.get("sample", "sample")
    if v.get("test_optimistic") or v.get("leaky_split"):
        return ("no decision: the test resembles the training data too much, so all scores are too good.",
                "leaderboard.md says how to run a fair test.")  # fmt: skip
    if v.get("few_units"):
        n = min(p["units"] for p in [v["paired"]["val"], *v["paired"]["test"]])
        margins = (v["val_margin"], v["test_margin"])
        ahead = "the network" if min(margins) > 0 else ref if max(margins) < 0 else "neither"
        few = f"no decision: {several(n, 'independent ' + noun)} to compare on is too few, at least 10 are needed."
        return (f"{few} On these few {ahead} is ahead.",
                "Give more data; the numbers can change a lot with the next few.")  # fmt: skip
    if v.get("beats_reference"):
        return (
            f"the network is better than the best simple method ({ref}), by more than chance explains.",
            "",
        )
    if "val_margin" in v and _worse(v):
        return (f"the simple method {ref} is better than every network found here.",
                f"Use {ref}, or give the networks more time (the first command below) or more data.")  # fmt: skip
    if v.get("single_seed") and v.get("indicative_win"):
        return (f"the network looks better than the best simple method ({ref}), but it was trained only once.",
                "A longer run (the first command below) trains it several times and decides.")  # fmt: skip
    if any(
        paired.side(p) == "worse"
        for p in (v.get("paired") or {}).get("test", [])
        if p["reference"] == ref
    ):
        return (f"on the unseen part the simple method {ref} is better than the best network, by more than chance.",
                f"Use {ref}, or give the networks more time (the first command below) or more data.")  # fmt: skip
    return (f"no clear difference between the network and the simple method {ref}.",
            f"Prefer {ref}, which is simpler, or give the networks more time (the first command below).")  # fmt: skip


def cautions(board: dict, facts: dict) -> list[str]:
    """What changes the meaning of the numbers, the most important first, at most three."""
    out = []
    warnings = board.get("warnings") or []
    if copies := next(
        (w for w in warnings if "duplicates of training" in w or "exact copies" in w), None
    ):
        out.append(copies.split(": ")[0] + ": the scores are too good.")
    if facts.get("date_column"):
        out.append(f"the rows have dates (`{facts['date_column']}`) and were split at random, so the network saw rows "
                   f"from after the test rows: on new data expect worse; `--time {facts['date_column']}` tests it.")  # fmt: skip
    if facts.get("split_by") == "region":
        out.append(
            f"all numbers come from {several(facts['samples'], facts['sample'])}: they say little about others."
        )
    top = (board.get("top_k") or [{}])[0]
    full = (top.get("hyperparameters") or {}).get("epochs")
    if full and 3 * top["epochs"] < full:
        out.append(f"the time ended after {several(top['epochs'], 'round')} of training, a full training has {full}: "
                   "the networks can do better than this.")  # fmt: skip
    return out[:3]


def summary(board: dict, facts: dict, out: Path) -> dict:
    """What step 4 says, as fields."""
    from . import paired

    name = str(board.get("metric"))
    v = board.get("verdict") or {}
    measured = facts.get("judged") or f"{metric(name).name}; {metric(name).better}"
    said: dict = {
        "measured": measured.rpartition("; ")[0],
        "better": metric(name).better,
        "verdict": "",
        "advice": "",
    }
    said["network"] = _entry((board.get("top_k") or [None])[0], "val_mean", name)
    said["baseline"] = _entry(_best_reference(board), "val", name)
    if v:
        said["verdict"], said["advice"] = verdict_words(board, facts)
    ref = str(v.get("best_reference"))
    said["statistics"] = [x for x in paired.verdict_lines(v) if f"top1 minus {ref}:" in x]
    said["cautions"] = cautions(board, facts)
    return said


def _table(said: dict) -> list[str]:
    rows = [(title, said[key]) for title, key in (("best network", "network"), ("best simple method", "baseline"))
            if said[key]]  # fmt: skip
    if not rows:
        return []
    wide = max(len(r["test_shown"]) for _, r in rows)
    width = max(len(r["val_shown"]) for _, r in rows)
    return [f"      {title:<18}  {r['test_shown']:>{wide}} on the unseen part, {r['val_shown']:>{width}} on the part that chose it"
            f"  ({r['name']})" for title, r in rows]  # fmt: skip


def lines(said: dict, out: Path) -> list[str]:
    text = [f"\n[4/4] results: {said['measured']}, {said['better']}", *_table(said)]
    if said["verdict"]:
        text.append(
            f"      verdict: {said['verdict']}{' ' if said['advice'] else ''}{said['advice']}"
        )
    if said["statistics"]:
        text.append("        in numbers (above 0: the network is better):")
        text += [f"        {x}" for x in said["statistics"]]
    text += [f"      note: {x}" for x in said["cautions"]]
    text.append(f"      full report: {out / 'leaderboard.md'}")
    text.append("\nnext:")
    for n in said["next"]:
        text += [f"  # {n['why']}"] * bool(n["why"]) + [f"  {n['command']}"]
    return text


# ------------------------------------------------------------------------------- next


def _longer(budget: str | None) -> str:
    """Ten minutes, or twice the budget of this run when that is more."""
    if not budget:
        return LONGER
    from .design_run import _suggest_budget

    value, mode = parse_budget_mode(budget)
    return LONGER if mode == "time" and 2 * value <= LONGER_SECONDS else _suggest_budget(budget)


def _python() -> list[str]:
    """How a person starts the scripts of a package: the installed program runs them itself."""
    return ["dlnet", "run-script"] if getattr(sys, "frozen", False) else ["python"]


def _new_data(facts: dict) -> tuple[str, str]:
    """(a file the best package can be tried on, where it writes): one of the user's own pictures for a
    restoration, else the data of this run."""
    from . import importers

    read_from = facts["read_from"]
    if facts["plugin"] == "image_restoration":
        used = [s["path"] for s in importers.read_origin(read_from).get("sources") or []]
        if used and Path(used[0]).suffix.lower() in PICTURES:
            return used[0], "restored.png"
        return read_from, "restored.npy"
    one_value = facts["classes"] is not None or facts["task"] == "regression"
    return read_from, "predictions.csv" if one_value and facts[
        "task"
    ] != "segmentation" else "predictions.npy"


def next_commands(board: dict, facts: dict, out: Path, path: Path, target: str | None, asked: dict,
                  budget: str | None = None, sample: bool = False) -> list[dict]:  # fmt: skip
    """`[{"why", "command"}]` for these data."""
    from .start import _options

    tgt = ["--target", target] if target else []
    longer = _longer(budget)
    say = lambda why, *argv: {"why": why, "command": command_line(*argv)}
    todo = [say("a longer search, which finds better networks and trains the best ones several times", "dlnet", "design",
                "--data", path, *tgt, "--budget", longer, "--out", Path(out).parent / f"run{longer}", *_options(asked))]  # fmt: skip
    if board.get("top_k") and facts.get("read_from"):
        package = Path(out) / board["top_k"][0]["name"]
        new, to = _new_data(facts)
        todo.append(say("train the best network fully; then use it (put your new file after --data)",
                        *_python(), package / "train.py", "--data", facts["read_from"]))  # fmt: skip
        todo.append(
            say(
                "",
                *_python(),
                package / "predict.py",
                "--data",
                new,
                "--out",
                Path(out).parent / to,
            )
        )
    if sample:
        todo.append(
            say(
                "the same for your own data: a file or a folder",
                "dlnet",
                "start",
                "--data",
                "YOUR_FILE",
            )
        )
    todo.append(say("the dashboard, to read and compare runs", "dlnet", "ui"))
    return todo
