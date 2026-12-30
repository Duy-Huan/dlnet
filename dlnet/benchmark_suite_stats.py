"""Statistics over the scenes of a benchmark suite (`dlnet benchmark suite`).

Method: Demsar, Statistical comparisons of classifiers over multiple data sets, JMLR 7 (2006):
the Friedman test on the ranks (sec. 3.2.2) with the correction of Iman and Davenport (1980), then
Wilcoxon signed-rank tests (sec. 3.1.3) of the first method against every other one, with Holm's
correction. The unit is the SCENE: the scores of one scene under several conditions (scale, blur, noise)
come from the same ground and the same training pixels, so they are averaged first and count once.

Below `MIN_SCENES` = 6 no test is made and no p value is given: with 5 scenes the smallest two-sided p
of the signed-rank test is 2 / 2^5 = 0.0625, so even a method that wins everywhere cannot reach 0.05.

Every score here is "higher is better" (the score that decides, on validation or test).
"""

from __future__ import annotations

import math

import numpy as np

from . import stats

MIN_SCENES = 6


def ranks(scores) -> list[float]:
    """1 = the best (highest) score; equal scores share the mean of their ranks."""
    from scipy.stats import rankdata

    return [float(r) for r in rankdata(-np.asarray(scores, dtype=float))]


def friedman(table) -> dict:
    """The Friedman statistic of a (scenes, methods) table of scores and F_F of Iman and Davenport
    (Demsar 2006, eq. in sec. 3.2.2): chi2 = 12 N / (k (k + 1)) (sum R_j^2 - k (k + 1)^2 / 4),
    F = (N - 1) chi2 / (N (k - 1) - chi2) with k - 1 and (k - 1)(N - 1) degrees of freedom. When every
    scene gives the same order F is infinite and p = (1 / k!)^(N - 1) (Conover, Practical
    Nonparametric Statistics, 1999, sec. 5.8)."""
    from scipy.stats import f as f_dist

    x = np.asarray(table, dtype=float)
    n, k = x.shape
    mean = np.mean([ranks(row) for row in x], axis=0)
    chi2 = float(max(12 * n / (k * (k + 1)) * (np.sum(mean**2) - k * (k + 1) ** 2 / 4), 0.0))
    df = [k - 1, (k - 1) * (n - 1)]
    rest = n * (k - 1) - chi2
    if rest <= 1e-9 * n * k:
        big, p = math.inf, (1 / math.factorial(k)) ** (n - 1)
    else:
        big = (n - 1) * chi2 / rest
        p = float(f_dist.sf(big, *df))
    return {"chi2": chi2, "F": big, "df": df, "p": p, "scenes": n, "methods": k}


def wilcoxon(diffs) -> dict:
    """The signed-rank test of paired differences: `plus` and `minus` are the rank sums (the ranks
    of zero differences are shared, Demsar 2006), `p` the exact two-sided p value: the share of all sign
    patterns of the non-zero differences whose smaller rank sum is not larger than the one seen."""
    d = np.asarray(diffs, dtype=float)
    # twice the ranks are whole numbers, so the distribution of the sum is counted exactly
    twice = [round(2 * r) for r in ranks(-np.abs(d))]
    zero = sum(r for r, v in zip(twice, d, strict=True) if v == 0) / 2
    plus = sum(r for r, v in zip(twice, d, strict=True) if v > 0) + zero
    minus = sum(r for r, v in zip(twice, d, strict=True) if v < 0) + zero
    move = [r for r, v in zip(twice, d, strict=True) if v != 0]
    count = [1] + [0] * sum(move)
    for r in move:  # the number of patterns with every possible sum
        count = [c + (count[i - r] if i >= r else 0) for i, c in enumerate(count)]
    seen = min(plus, minus) - zero
    p = min(1.0, 2 * sum(c for i, c in enumerate(count) if i <= seen) / 2 ** len(move))
    return {"plus": plus / 2, "minus": minus / 2, "n": len(d), "p": p}


def _note(scenes: int, methods: int) -> str | None:
    """Why there is no test over the scenes, or None when there is one."""
    if methods < 2:
        return "No test over the scenes: only one method has a score everywhere."
    if scenes >= MIN_SCENES:
        return None
    return (
        f"No test over the scenes is possible: {scenes} scene{'' if scenes == 1 else 's'} with every score, at least "
        f"{MIN_SCENES} are needed (with 5 even a method that is best everywhere cannot reach p < 0.05; "
        "conditions of one scene are not independent, so they do not count as more scenes). The table shows "
        "how the methods do on these scenes, with the paired interval of every cell; it does not say that the "
        "order holds on other scenes."
    )


def over_scenes(cells: dict, methods: list[str]) -> dict:
    """`cells[(scene, condition)][method]` = the score (None: missing) -> what the suite says over its scenes.

    `scenes` (every method has a score in every condition), `left_out`, `mean_rank` (over the cells of
    these scenes), `spread` (the mean rank of a method in each condition, its best and worst: do the
    rankings change with the degradation, as HyperBench, arXiv:2605.21671, found?), `friedman` and
    `wilcoxon` (the first method against each other one; None and [] without a test) and `note`."""
    names = list(dict.fromkeys(s for s, _ in cells))
    conditions = list(dict.fromkeys(c for _, c in cells))
    whole = [
        s for s in names
        if all(cells.get((s, c), {}).get(m) is not None for c in conditions for m in methods)
    ]  # fmt: skip
    out: dict = {"scenes": whole, "left_out": [s for s in names if s not in whole], "mean_rank": {},
                 "spread": {}, "friedman": None, "wilcoxon": [], "note": _note(len(whole), len(methods))}  # fmt: skip
    if not whole:
        return out
    score = np.array([[[cells[s, c][m] for m in methods] for c in conditions] for s in whole])
    rank = np.array([[ranks(row) for row in scene] for scene in score])
    out["mean_rank"] = dict(zip(methods, rank.mean((0, 1)).tolist(), strict=True))
    for m, row in zip(methods, rank.mean(0).T.tolist(), strict=True):
        by = dict(zip(conditions, row, strict=True))
        out["spread"][m] = {"by_condition": by, "best": min(row), "worst": max(row),
                            "spread": max(row) - min(row)}  # fmt: skip
    if out["note"] is None:
        table = score.mean(1)
        out["friedman"] = friedman(table)
        tests = [wilcoxon(table[:, 0] - table[:, j]) for j in range(1, len(methods))]
        adj = stats.holm([t["p"] for t in tests])
        out["wilcoxon"] = [{"method": m, **t, "p_adj": a}
                           for m, t, a in zip(methods[1:], tests, adj, strict=True)]  # fmt: skip
    return out
