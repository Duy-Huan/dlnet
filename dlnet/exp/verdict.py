"""The verdict of the merge gate: E012 against a baseline, multi-seed, through `dlnet.stats`.

Protocol (`skills/evaluate-honestly`): the metric that decides is a VALIDATION metric (`val_*`);
test metrics are reported next to it and never select anything. Both sides need at least
`MIN_SEEDS` runs and the verdict pairs run i with run i of the same seed (`stats.paired`, the same
paired t-test `design` uses, Holm-adjusted with `stats.holm`; one comparison, so the adjustment is
the identity but the code path is the one of the leaderboard). "better" needs the paired test to
reject at 0.05 AND a mean difference larger than the seed noise (the larger standard deviation of
the two sides), the rule of the acceptance section of that skill. "worse" is the mirror image.
Everything else is "tie": it never passes by itself (`--accept tie --reason`). Fewer than
`MIN_SEEDS` seeds on a side, or fewer than `MIN_SEEDS` seeds both sides share, is "too_few_seeds".

What this does NOT do: it cannot see the sampling noise of the validation set itself (the split is
fixed, so seeds only vary the model), and it cannot know how many ideas were tried before this
one. The report says so (`notes`) and counts how often the same experiment was validated.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .. import stats
from ..gitops import project as gitproject
from . import lifecycle
from .errors import ExpError

MIN_SEEDS = 3
ALPHA = 0.05
LOWER_IS_BETTER = ("loss", "error", "err", "rmse", "mae", "mse", "nll", "perplexity", "wer", "cer")
GOOD = ("merged", "done")  # statuses of a log row that can serve as a baseline
ARCHIVE_REL = "runs/archive"


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def metric_mode(metric: str, mode: str | None = None, config: str | None = None) -> str:
    """`max` or `min`: the explicit mode, else the project's `metric_mode`, else by the name."""
    chosen = (mode or config or "").strip().lower()
    if chosen:
        if chosen not in ("max", "min"):
            raise ExpError(f"bad metric mode {chosen!r}: use max or min")
        return chosen
    low = metric.lower()
    return "min" if any(word in low for word in LOWER_IS_BETTER) else "max"


def pick_metric(
    root: Path, runs: list[dict[str, Any]], metric: str | None = None, mode: str | None = None
) -> tuple[str, str]:
    """`(metric, mode)` that decide: `--metric`, else `metric` of `dlnet.project.yaml`, else the
    first `val_*` key every run has. A `test_*` metric is refused: test never selects."""
    cfg = gitproject.read_config(root)
    name = (metric or str(cfg.get("metric") or "")).strip()
    if not name:
        keys = [set(r["metrics"]) for r in runs if r["status"] == "done"]
        common = sorted(
            k for k in (set.intersection(*keys) if keys else set()) if k.startswith("val")
        )
        if not common:
            raise ExpError(
                "no validation metric to decide on: the runs have no val_* metric in common; "
                "name one with --metric val_acc (or `metric:` in dlnet.project.yaml)"
            )
        name = common[0]
    if name.lower().startswith("test"):
        raise ExpError(
            f"{name!r} is a test metric: the test split is reported, never used to decide; "
            "choose a validation metric (val_*)"
        )
    return name, metric_mode(name, mode, str(cfg.get("metric_mode") or ""))


def archive_dir(root: Path | str, exp_id: str) -> Path:
    """`<project>/runs/archive/<ID>`: where the runs of a merged or closed experiment are kept."""
    return Path(root) / ARCHIVE_REL / exp_id


def runs_of(root: Path, exp_id: str) -> list[dict[str, Any]]:
    """The runs of a finished experiment on main: `runs/<ID>` of the project, else its archive,
    else the worktree of that experiment when it still exists."""
    for folder in (root / "runs" / exp_id, archive_dir(root, exp_id)):
        found = lifecycle.read_runs(folder, root)
        if found:
            return found
    return []


def _values(runs: list[dict[str, Any]], metric: str) -> tuple[dict[int, float], list[str]]:
    """`{seed: value}` of the finished runs that have the metric, and the problems found."""
    out: dict[int, float] = {}
    problems: list[str] = []
    for run in runs:
        value = run["metrics"].get(metric)
        if (
            run["status"] != "done"
            or not isinstance(value, (int, float))
            or isinstance(value, bool)
        ):
            continue
        if not math.isfinite(float(value)):
            problems.append(f"{run['path']}: {metric} is {value}")
        elif not isinstance(run["seed"], int) or isinstance(run["seed"], bool):
            problems.append(f"{run['path']}: no integer seed")
        elif run["seed"] in out:
            problems.append(f"{run['path']}: seed {run['seed']} appears twice")
        else:
            out[run["seed"]] = float(value)
    return out, problems


def score(root: Path, row: dict[str, str], metric: str) -> float | None:
    """What ranks a finished experiment on main: the mean of the metric over its runs, else the
    number in its log row (`val_acc=0.9100; ...`), else None."""
    values, _ = _values(runs_of(root, row["ID"]), metric)
    if values:
        return _mean(list(values.values()))
    for part in row["result"].split(";"):
        name, _, text = part.strip().partition("=")
        if name == metric:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def declared_baseline(hypothesis: str) -> str | None:
    """The baseline named in the hypothesis of the log row: `baseline: E007`, `baseline E007`."""
    found = re.search(r"\bbaseline\s*[:=]?\s*(E\d{3,})\b", hypothesis, flags=re.IGNORECASE)
    return found.group(1).upper() if found else None


def choose_baseline(
    root: Path,
    main_rows: list[dict[str, str]],
    exp_id: str,
    hypothesis: str,
    metric: str,
    mode: str,
    explicit: str | None = None,
) -> dict[str, Any]:
    """`{id, source, score, best_id, best_score}`: the baseline and how it was chosen.

    `source` is `explicit` (`--baseline`), `declared` (the hypothesis in the log says `baseline:
    E007`) or `best_on_main` (the default). `ExpError` when main's log has no finished experiment
    to compare with or the named one is not a finished row of main."""
    sign = 1.0 if mode == "max" else -1.0
    scored = {
        r["ID"]: s
        for r in main_rows
        if r["ID"] != exp_id and r["status"] in GOOD and (s := score(root, r, metric)) is not None
    }
    if not scored:
        raise ExpError(
            f"no baseline: the log of main has no finished experiment with {metric}. Land a "
            "baseline first (train it on main, record it in the log)"
        )
    best_id = max(scored, key=lambda i: (sign * scored[i], i))
    named, source = (
        (explicit, "explicit") if explicit else (declared_baseline(hypothesis), "declared")
    )
    if named is None:
        named, source = best_id, "best_on_main"
    if named == exp_id:
        raise ExpError(f"{exp_id} cannot be its own baseline")
    if named not in scored:
        raise ExpError(
            f"baseline {named} is not a finished experiment of main with {metric} "
            f"(finished: {', '.join(sorted(scored))})"
        )
    return {"id": named, "source": source, "score": scored[named], "best_id": best_id,
            "best_score": scored[best_id]}  # fmt: skip


def run_problems(
    runs: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    exp_id: str,
    is_ancestor: Any,
) -> list[dict[str, str]]:
    """What is wrong with the runs behind a verdict: `[{"run", "problem"}]` (empty = fine).

    Every experiment run must be finished, trained from a clean commit that `is_ancestor(sha)` says
    is on the experiment branch, made in this experiment, and agree with the baseline's runs on the
    data version, the split and the number of epochs (the baseline's own runs must agree among
    themselves and be clean)."""
    out: list[dict[str, str]] = []

    def bad(run: dict[str, Any], text: str) -> None:
        out.append({"run": run["path"], "problem": text})

    if not runs:
        out.append({"run": "", "problem": f"{exp_id} has no runs: train it first (runs/{exp_id}/)"})
    for run in runs:
        if run["status"] != "done":
            bad(
                run, f"status is {run['status'] or 'empty'!r}, not 'done': finish or remove the run"
            )
        if run["dirty"] or str(run["commit"]).endswith("+dirty"):
            bad(run, "trained from a dirty tree: commit first, then train again")
        elif not run["commit"] or not is_ancestor(run["commit"]):
            bad(
                run, f"commit {str(run['commit'])[:12] or '(none)'} is not on the experiment branch"
            )
        if run["exp"] != exp_id:
            bad(run, f"made in {run['exp'] or 'no experiment worktree'}, not in {exp_id}")
    for label, group in (("experiment", runs), ("baseline", baseline)):
        for key, name in (("data", "data version"), ("epochs", "epochs"),
                          ("split_sha256", "split")):  # fmt: skip
            have = {run[key] for run in group if run[key] not in ("", None)}
            if any(run[key] in ("", None) for run in group):
                missing = next(r for r in group if r[key] in ("", None))
                bad(missing, f"the {label} run does not record its {name}: train it again")
            if len(have) > 1:
                out.append({"run": "", "problem": f"the {label} runs disagree on the {name}"})
    for run in baseline:
        if run["dirty"] or str(run["commit"]).endswith("+dirty"):
            bad(run, "baseline run trained from a dirty tree")
    for key, name in (("data", "data version"), ("epochs", "epochs"), ("split_sha256", "split")):
        mine = {r[key] for r in runs if r[key] not in ("", None)}
        theirs = {r[key] for r in baseline if r[key] not in ("", None)}
        if mine and theirs and mine != theirs:
            out.append(
                {"run": "", "problem": f"the {name} of {exp_id} differs from the baseline's"}
            )
    return out


def decide(
    runs: list[dict[str, Any]], baseline: list[dict[str, Any]], metric: str, mode: str
) -> dict[str, Any]:
    """The verdict. Keys: `verdict` (`better`, `tie`, `worse`, `too_few_seeds`), `words` (what
    `stats.verdict` said), `metric`, `mode`, `n` (paired seeds), `seeds`, `exp_seeds`,
    `baseline_seeds`, `mean_exp`, `mean_baseline`, `delta` (exp - baseline, in the metric's own
    units), `p`, `p_adj`, `noise`, `reason` and `test` (`{key: {exp, baseline}}`, reported only)."""
    mine, p1 = _values(runs, metric)
    theirs, p2 = _values(baseline, metric)
    shared = sorted(mine.keys() & theirs.keys())
    out: dict[str, Any] = {
        "verdict": "too_few_seeds", "words": "-", "metric": metric, "mode": mode,
        "n": len(shared), "seeds": shared, "exp_seeds": sorted(mine),
        "baseline_seeds": sorted(theirs), "mean_exp": _mean(list(mine.values())) if mine else None,
        "mean_baseline": _mean(list(theirs.values())) if theirs else None, "delta": None,
        "p": None, "p_adj": None, "noise": None, "reason": "",
        "test": _test_numbers(runs, baseline), "problems": [*p1, *p2],
    }  # fmt: skip
    if out["mean_exp"] is not None and out["mean_baseline"] is not None:
        out["delta"] = out["mean_exp"] - out["mean_baseline"]
    if len(mine) < MIN_SEEDS or len(theirs) < MIN_SEEDS or len(shared) < MIN_SEEDS:
        out["reason"] = (
            f"at least {MIN_SEEDS} seeds on each side and {MIN_SEEDS} in common are needed "
            f"(experiment {sorted(mine)}, baseline {sorted(theirs)}): train the missing seeds, the "
            "baseline's seeds included"
        )
        return out
    sign = 1.0 if mode == "max" else -1.0
    a = [sign * mine[s] for s in shared]
    b = [sign * theirs[s] for s in shared]
    res = stats.paired(a, b)
    adj = stats.holm([res["p"]])[0]
    words = stats.verdict(res["diff"], adj, ALPHA)
    noise = float(max(np.std(a, ddof=1), np.std(b, ddof=1)))
    out.update(words=words, p=res["p"], p_adj=adj, noise=noise)
    if words == "better" and res["diff"] > noise:
        out["verdict"] = "better"
    elif words == "worse" or (res["p"] is None and res["diff"] < 0):
        out["verdict"] = "worse"  # a constant loss has no variance to test, and is still a loss
    else:
        out["verdict"] = "tie"
        out["reason"] = (
            "the difference is within the seed noise"
            if words == "better"
            else "the difference cannot be told from noise"
            if words == "no significant difference"
            else "the paired test cannot be computed (identical differences)"
        )
    return out


def _test_numbers(runs: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for r in [*runs, *baseline] for k in r["metrics"] if k.startswith("test")})
    out: dict[str, Any] = {}
    for key in keys:
        side = {}
        for label, group in (("exp", runs), ("baseline", baseline)):
            vals = [
                float(r["metrics"][key])
                for r in group
                if isinstance(r["metrics"].get(key), (int, float))
                and not isinstance(r["metrics"].get(key), bool)
            ]
            side[label] = _mean(vals) if vals else None
        out[key] = side
    return out


def result_text(v: dict[str, Any], baseline_id: str, validations: int) -> str:
    """The `result` cell of the merged row: numbers, baseline, test, how often it was validated."""
    parts = [f"{v['metric']}={v['mean_exp']:.4f} vs {baseline_id} {v['mean_baseline']:.4f}"
             f" (delta {v['delta']:+.4f}, n={v['n']}"
             + (f", p={v['p_adj']:.3g}" if v["p_adj"] is not None else "") + ")"]  # fmt: skip
    for key, side in v["test"].items():
        if side["exp"] is not None:
            parts.append(f"{key}={side['exp']:.4f}")
    parts.append(f"validated {validations}x")
    return "; ".join(parts)
