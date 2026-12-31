"""The verdict of the merge gate: E012 against a baseline, multi-seed, through `dlnet.stats`.

Protocol (`skills/evaluate-honestly`): the metric that decides is a VALIDATION metric (`val_*`);
test metrics are reported next to it and never select anything. Both sides need at least
`MIN_SEEDS` runs and the verdict pairs run i with run i of the same seed (`stats.paired`, the same
paired t-test `design` uses, Holm-adjusted with `stats.holm`; one comparison, so the adjustment is
the identity but the code path is the one of the leaderboard). "better" needs the paired test to
reject at 0.05 AND a mean difference larger than the seed noise (the larger standard deviation of
the two sides), the rule of the acceptance section of that skill. "worse" is the mirror image.
Everything else is "tie": it never passes by itself (`--accept tie --reason`). Fewer than
`MIN_SEEDS` seeds on a side is "too_few_seeds"; two sides that do not have exactly the same seeds
are "seeds_differ" (no mean, difference or p is reported for runs the test did not use). No run
disappears silently: a run without the metric, with a non-finite value, without an integer seed,
a seed twice, a `run.json` that cannot be read or a run that did not finish is a problem that
`run_problems` names (step 5 of the gate fails). The direction of the metric comes from the
words of its name (`HIGHER`, `LOWER`), and a name in neither list or in both is refused.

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
from ..gitops import guard
from ..gitops import project as gitproject
from ..project.runinfo import LOG
from . import lifecycle
from .errors import ExpError
from .paths import is_experiment_branch

MIN_SEEDS = 3
ALPHA = 0.05
# whole words of a metric name (split at anything that is not a letter or a digit); a name with
# words from only one list has a direction, any other name is refused: a wrong guess turns a loss
# into a win
HIGHER = frozenset({
    "acc", "accuracy", "oa", "aa", "kappa", "f1", "fscore", "auc", "auroc", "ap", "map", "iou",
    "miou", "dice", "psnr", "ssim", "r2", "precision", "recall", "mcc", "top1", "top5", "bleu",
    "rouge", "sensitivity", "specificity",
})  # fmt: skip
LOWER = frozenset({
    "loss", "error", "err", "rmse", "mae", "mse", "mape", "nll", "sam", "ergas", "fid", "lpips",
    "ece", "perplexity", "ppl", "wer", "cer", "rmsd", "epe",
})  # fmt: skip
VALIDATION_RE = re.compile(r"^(val|validation)([_.\-]|$)")
GOOD = ("merged", "done")  # statuses of a log row that can serve as a baseline
ARCHIVE_REL = "runs/archive"
# the number a result cell starts with: `0.9503 vs E001 0.9000 (...)`, as `result_text` writes it
_LEADING = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?(?=\s|$)")


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def mode_words(mode: str) -> str:
    """`higher is better` for `max`, `lower is better` for `min`."""
    return "higher is better" if mode == "max" else "lower is better"


def metric_mode(metric: str, mode: str | None = None, config: str | None = None) -> str:
    """`max` or `min`: the explicit mode, else the project's `metric_mode`, else by the WORDS of
    the name (`val_sam` is an angle, lower is better; `val_cancer_auc` is higher). A name with no
    known word, or words of both kinds, is refused: nothing is guessed."""
    chosen = (mode or config or "").strip().lower()
    if chosen:
        if chosen not in ("max", "min"):
            raise ExpError(f"bad metric mode {chosen!r}: use max or min")
        return chosen
    words = {w for w in re.split(r"[^a-z0-9]+", metric.lower()) if w}
    high, low = sorted(words & HIGHER), sorted(words & LOWER)
    if high and not low:
        return "max"
    if low and not high:
        return "min"
    why = (
        f"it has words of both kinds ({', '.join(high)} and {', '.join(low)})"
        if high and low
        else "none of its words says which way is better"
    )
    raise ExpError(
        f"cannot tell whether higher or lower is better for {metric!r}: {why}. Say it: "
        "--mode max|min or metric_mode in dlnet.project.yaml"
    )


def is_validation(name: str) -> bool:
    """True for `val_acc`, `val.acc`, `val-acc`, `validation_acc` (and `val`)."""
    return bool(VALIDATION_RE.match(name.lower()))


def pick_metric(
    root: Path, runs: list[dict[str, Any]], metric: str | None = None, mode: str | None = None
) -> tuple[str, str]:
    """`(metric, mode)` that decide: `--metric`, else `metric` of `dlnet.project.yaml`, else the
    first `val_*` key every run has. Only a validation metric decides (`is_validation`): `test_*`,
    `train_*`, `OA` and `oa_test` are refused; they are reported, never used."""
    cfg = gitproject.read_config(root)
    name = (metric or str(cfg.get("metric") or "")).strip()
    if not name:
        seen: dict[str, int] = {}
        for run in runs:
            if run["status"] == "done":
                for key in run["metrics"]:
                    if is_validation(key):
                        seen[key] = seen.get(key, 0) + 1
        if not seen:
            raise ExpError(
                "no validation metric to decide on: the runs have no val_* metric; "
                "name one with --metric val_acc (or `metric:` in dlnet.project.yaml)"
            )
        # the one most runs have: a run that lacks it is named by step 5, not skipped
        name = min(seen, key=lambda k: (-seen[k], k))
    if not is_validation(name):
        raise ExpError(
            f"{name!r} is not a validation metric (val_*): the test split is reported, never used "
            "to decide, and neither is a training number; choose a val_* metric"
        )
    return name, metric_mode(name, mode, str(cfg.get("metric_mode") or ""))


def archive_dir(root: Path | str, exp_id: str) -> Path:
    """`<project>/runs/archive/<ID>`: where the runs of a merged or closed experiment are kept."""
    return Path(root) / ARCHIVE_REL / exp_id


def runs_of(root: Path, exp_id: str) -> list[dict[str, Any]]:
    """The runs of a finished experiment on main: `runs/<ID>` of the project, else its archive
    `runs/archive/<ID>` (what `merge` and `close` leave); empty when neither has a `run.json`."""
    for folder in (root / "runs" / exp_id, archive_dir(root, exp_id)):
        found = lifecycle.read_runs(folder, root)
        if found:
            return found
    return []


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _values(runs: list[dict[str, Any]], metric: str) -> dict[int, float]:
    """`{seed: value}` of the finished runs that have a finite metric and an integer seed (the
    first run of a seed wins; `group_problems` names every run left out and why)."""
    out: dict[int, float] = {}
    for run in runs:
        value, seed = run["metrics"].get(metric), run["seed"]
        if run["status"] != "done" or not _number(value) or not math.isfinite(float(value)):
            continue
        if _number(seed) and isinstance(seed, int) and seed not in out:
            out[seed] = float(value)
    return out


def group_problems(
    runs: list[dict[str, Any]], metric: str, prefix: str = ""
) -> list[dict[str, str]]:
    """Every run that cannot be counted, named with the reason: unreadable, not finished, no
    metric, a non-finite metric, no integer seed, a seed that appeared before."""
    out: list[dict[str, str]] = []
    first: dict[int, str] = {}
    for run in runs:

        def bad(text: str, run: dict[str, Any] = run) -> None:
            out.append({"run": run["path"], "problem": prefix + text})

        if run["status"] == "unreadable":
            bad(
                f"run.json cannot be parsed ({run.get('error', '?')}): fix it, or delete it with "
                "the reason noted in the log"
            )
        elif run["status"] != "done":
            bad(
                f"status is {run['status'] or 'empty'!r}, not 'done': finish it (a crashed run may "
                "be deleted only with its reason noted in the log)"
            )
        else:
            value, seed = run["metrics"].get(metric), run["seed"]
            if not _number(value):
                bad(f"has no {metric}: a finished run must record it")
            elif not math.isfinite(float(value)):
                bad(f"{metric} is {value}: a diverged run is a result, not a gap to skip")
            elif not isinstance(seed, int) or isinstance(seed, bool):
                bad("no integer seed")
            elif seed in first:
                bad(f"seed {seed} appears twice (also {first[seed]}): one run per seed")
            else:
                first[seed] = run["path"]
    return out


def score(root: Path, row: dict[str, str], metric: str) -> float | None:
    """What ranks a finished experiment on main: the mean of the metric over its runs, else the
    number in its log row (`val_acc=0.9100; ...`, or `val_acc=0.9503 vs E001 0.9000 (...); ...` as
    `result_text` writes it), else None."""
    values = _values(runs_of(root, row["ID"]), metric)
    if values:
        return _mean(list(values.values()))
    for part in row["result"].split(";"):
        name, _, text = part.strip().partition("=")
        if name == metric:
            found = _LEADING.match(text.strip())
            return float(found.group()) if found else None
    return None


def declared_baseline(hypothesis: str) -> str | None:
    """The baseline named in the hypothesis of the log row: `baseline: E007`, `baseline E007`."""
    found = re.search(r"\bbaseline\s*[:=]?\s*(E\d{3,})\b", hypothesis, flags=re.IGNORECASE)
    return found.group(1).upper() if found else None


def _finished_elsewhere(root: Path, main: str, metric: str | None = None) -> str:
    """The finished experiment that only another branch has, and how it gets to `main`; "" for none."""
    for place, row in lifecycle.rows_elsewhere(root):
        done = row["status"] in GOOD and (metric is None or score(root, row, metric) is not None)
        if done and not is_experiment_branch(place):
            where = f"on {place}" if place else "in the working copy"
            return f"{row['ID']} is finished {where}: {lifecycle.bring(place, main)}"
    return ""


def waiting_baseline(path: Path | str) -> str:
    """Said when an experiment starts, not only after its training: main has nothing to compare with, but
    another branch has. "" when main has a finished experiment, or nobody has one."""
    root = lifecycle.project_root(path)
    if any(r["status"] in GOOD for r in lifecycle.log_rows(root)):
        return ""
    main = guard.default_branch(root)
    found = _finished_elsewhere(root, main)
    return f"{main} has no finished experiment to compare with. {found}" if found else ""


def with_note(path: Path | str, entry: dict[str, Any]) -> dict[str, Any]:
    """The started experiment plus `note`, when its baseline has to get to main first."""
    text = waiting_baseline(path)
    return {**entry, "note": f"{text}, then `dlnet exp update {entry['id']}`"} if text else entry


def _no_baseline(root: Path, metric: str, named: str | None = None) -> str:
    """What to do when main has nothing to compare with. A new project is checked out on its work
    branch, so a finished baseline is often there and only has to be merged."""
    main = guard.default_branch(root)
    text = (
        f"{f'{named} cannot be the baseline yet' if named else 'no baseline'}: the log of {main} has no finished "
        f"experiment with {metric}. Land a "
        "baseline first (train it on main, record it in the log)"
    )
    if found := _finished_elsewhere(root, main, metric):
        return f"{text}. {found}"
    return (
        f'{text}: `git switch {main}`, `dlnet project exp new "baseline"`, commit, '
        f"`python scripts/train.py <its ID>`, commit {LOG}"
    )


def choose_baseline(
    root: Path,
    main_rows: list[dict[str, str]],
    exp_id: str,
    hypothesis: str,
    metric: str,
    mode: str,
    explicit: str | None = None,
) -> dict[str, Any]:
    """`{id, source, score, best_id, best_score, unscored}`: the baseline and how it was chosen;
    `unscored` names the finished rows of main without a value of the metric (nobody compared them).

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
        raise ExpError(_no_baseline(root, metric, explicit))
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
            "best_score": scored[best_id],
            "unscored": [r["ID"] for r in main_rows
                         if r["ID"] not in (exp_id, *scored) and r["status"] in GOOD]}  # fmt: skip


def run_problems(
    runs: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    exp_id: str,
    is_ancestor: Any,
    metric: str,
    stale: Any = None,
    on_main: Any = None,
) -> list[dict[str, str]]:
    """What is wrong with the runs behind a verdict: `[{"run", "problem"}]` (empty = fine).

    Every run on both sides must be countable (`group_problems`: no run disappears silently).
    Every experiment run must be trained from a clean commit that `is_ancestor(sha)` says is on
    the experiment branch, made in this experiment, from the code that is merged (`stale(sha)` is
    `(file, short_sha)` of the first change of the experiment's own to code after that run, or
    None) and agree with the baseline's runs on the data version, the split and the number of
    epochs. The baseline's own runs must agree among themselves, be clean and be on main
    (`on_main(sha)`)."""
    out: list[dict[str, str]] = []

    def bad(run: dict[str, Any], text: str) -> None:
        out.append({"run": run["path"], "problem": text})

    if not runs:
        out.append({"run": "", "problem": f"{exp_id} has no runs: train it first (runs/{exp_id}/)"})
    out.extend(group_problems(runs, metric))
    out.extend(group_problems(baseline, metric, "baseline run: "))
    for run in runs:
        if run["status"] == "unreadable":
            continue
        if run["dirty"] or str(run["commit"]).endswith("+dirty"):
            bad(run, "trained from a dirty tree: commit first, then train again")
        elif not run["commit"] or not is_ancestor(run["commit"]):
            bad(
                run, f"commit {str(run['commit'])[:12] or '(none)'} is not on the experiment branch"
            )
        elif stale is not None and (hit := stale(run["commit"])):
            bad(run, f"trained before {hit[0]} changed in {hit[1]}: train again")
        if run["exp"] != exp_id:
            bad(run, f"made in {run['exp'] or 'no experiment worktree'}, not in {exp_id}")
    for label, group in (("experiment", runs), ("baseline", baseline)):
        for key, name in (("data", "data version"), ("epochs", "epochs"),
                          ("split_sha256", "split")):  # fmt: skip
            group = [r for r in group if r["status"] != "unreadable"]
            have = {run[key] for run in group if run[key] not in ("", None)}
            if any(run[key] in ("", None) for run in group):
                missing = next(r for r in group if r[key] in ("", None))
                bad(missing, f"the {label} run does not record its {name}: train it again")
            if len(have) > 1:
                out.append({"run": "", "problem": f"the {label} runs disagree on the {name}"})
    for run in baseline:
        if run["status"] == "unreadable":
            continue
        if run["dirty"] or str(run["commit"]).endswith("+dirty"):
            bad(run, "baseline run trained from a dirty tree")
        elif on_main is not None and not on_main(run["commit"]):
            bad(run, f"baseline run commit {str(run['commit'])[:12] or '(none)'} is not on main")
    for key, name in (("data", "data version"), ("epochs", "epochs"), ("split_sha256", "split")):
        mine = {r[key] for r in runs if r[key] not in ("", None)}
        theirs = {r[key] for r in baseline if r[key] not in ("", None)}
        if mine and theirs and mine != theirs:
            out.append(
                {"run": "", "problem": f"the {name} of {exp_id} differs from the baseline's"}
            )
    return out


def judge(
    diff: float, p: float | None, p_adj: float | None, noise: float, symmetric: bool = False
) -> tuple[str, str]:
    """`(verdict, reason)` of one paired comparison, a - b with `a` the side that may win: `better`,
    `worse` or `tie` (the reason says why a tie). The one rule of this package: the merge gate
    (`decide`) and `dlnet study` both call it.

    `better` needs the paired test to reject after the Holm adjustment (`p_adj`, `stats.verdict`)
    AND a difference larger than the seed `noise`. `worse` needs the rejection; with `symmetric`
    it needs the margin too (a study must not call a part important because of a difference the
    seeds alone can make), without it a loss is a loss (the gate), also when the differences are
    constant and there is no variance to test against (`p` is None and the difference negative)."""
    words = stats.verdict(diff, p_adj, ALPHA)
    if words == "better" and diff > noise:
        return "better", ""
    if words == "worse" and (not symmetric or -diff > noise):
        return "worse", ""
    if not symmetric and p is None and diff < 0:
        return "worse", ""
    reason = (
        "the difference is within the seed noise"
        if words in ("better", "worse")
        else "the difference cannot be told from noise"
        if words == "no significant difference"
        else "the paired test cannot be computed (identical differences)"
    )
    return "tie", reason


def decide(
    runs: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    metric: str,
    mode: str,
    names: tuple[str, str] = ("the experiment", "the baseline"),
) -> dict[str, Any]:
    """The verdict. Keys: `verdict` (`better`, `tie`, `worse`, `too_few_seeds`, `seeds_differ`),
    `words` (what `stats.verdict` said), `metric`, `mode`, `n` (paired seeds), `seeds`,
    `exp_seeds`, `baseline_seeds`, `mean_exp`, `mean_baseline`, `delta` (exp - baseline, in the
    metric's own units; None unless both sides have the same seeds), `p`, `p_adj`, `noise`,
    `reason` and `test` (`{key: {exp, baseline}}`, reported only). The mean, the difference and
    the verdict always describe the same runs: exactly the seeds both sides have."""
    mine = _values(runs, metric)
    theirs = _values(baseline, metric)
    shared = sorted(mine.keys() & theirs.keys())
    out: dict[str, Any] = {
        "verdict": "too_few_seeds", "words": "-", "metric": metric, "mode": mode,
        "n": len(shared), "seeds": shared, "exp_seeds": sorted(mine),
        "baseline_seeds": sorted(theirs), "mean_exp": None, "mean_baseline": None,
        "delta": None, "p": None, "p_adj": None, "noise": None, "reason": "",
        "test": _test_numbers(runs, baseline),
    }  # fmt: skip
    if len(mine) < MIN_SEEDS or len(theirs) < MIN_SEEDS:
        out["reason"] = (
            f"at least {MIN_SEEDS} seeds on each side are needed "
            f"(experiment {sorted(mine)}, baseline {sorted(theirs)}): train the missing seeds, the "
            "baseline's seeds included"
        )
        return out
    if mine.keys() != theirs.keys():
        out["verdict"] = "seeds_differ"
        lacks = [
            f"the baseline {names[1]} lacks seeds {sorted(mine.keys() - theirs.keys())}"
            if mine.keys() - theirs.keys()
            else "",
            f"the experiment {names[0]} lacks seeds {sorted(theirs.keys() - mine.keys())}"
            if theirs.keys() - mine.keys()
            else "",
        ]
        out["reason"] = (
            "both sides must have the same seeds: "
            + "; ".join(x for x in lacks if x)
            + ": train them on the baseline (runs are never removed once the numbers are known)"
        )
        return out
    out["mean_exp"] = _mean([mine[s] for s in shared])
    out["mean_baseline"] = _mean([theirs[s] for s in shared])
    out["delta"] = out["mean_exp"] - out["mean_baseline"]
    sign = 1.0 if mode == "max" else -1.0
    a = [sign * mine[s] for s in shared]
    b = [sign * theirs[s] for s in shared]
    res = stats.paired(a, b)
    adj = stats.holm([res["p"]])[0]
    words = stats.verdict(res["diff"], adj, ALPHA)
    noise = float(max(np.std(a, ddof=1), np.std(b, ddof=1)))
    out.update(words=words, p=res["p"], p_adj=adj, noise=noise)
    out["verdict"], out["reason"] = judge(res["diff"], res["p"], adj, noise)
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


def result_text(v: dict[str, Any], baseline: dict[str, Any], validations: int) -> str:
    """The `result` cell of the merged row: numbers, baseline, test, how often it was validated."""
    baseline_id = baseline["id"]
    parts = [f"{v['metric']}={v['mean_exp']:.4f} vs {baseline_id} {v['mean_baseline']:.4f}"
             f" (delta {v['delta']:+.4f}, n={v['n']}"
             + (f", p={v['p_adj']:.3g}" if v["p_adj"] is not None else "") + ")"]  # fmt: skip
    if baseline["best_id"] != baseline_id:
        parts.append(
            f"chosen baseline {baseline_id}, best on main {baseline['best_id']} "
            f"{baseline['best_score']:.4f}"
        )
    for key, side in v["test"].items():
        if side["exp"] is not None:
            parts.append(f"{key}={side['exp']:.4f}")
    parts.append(f"validated {validations}x")
    return "; ".join(parts)
