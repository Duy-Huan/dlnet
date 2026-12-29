"""The numbers and the words of a study (`dlnet study ablate`), and its tables.

Input: per variant the validation and test score of every seed that finished (`runs[id][seed] =
{"val", "test"}`), the seeds that crashed, and the variants of `study_variants`. Every variant is
paired with the original on the seeds both have (`dlnet.stats.paired`, seed i with seed i, the
same split), the p-values of ALL compared variants are Holm-adjusted together
(`dlnet.stats.holm`) and the verdict is the one rule of the merge gate (`exp.verdict.judge`, asked
to apply the noise margin in both directions). The validation score decides; the test score is
carried along and never selects, ranks or judges anything.

Per variant: the mean difference to the original (variant - original, in the units of the score),
its standard deviation over the seeds, the paired effect size (Cohen's d_z = mean / sd of the
differences, with Hedges' small-sample factor J = 1 - 3 / (4 (n - 1) - 1), so `g`), the paired t
test, the Holm-adjusted p and the words. The words describe a number in this network and never say
why: `lower` / `higher` than the original, `not distinguishable`, or why no number exists.
"""

from __future__ import annotations

import numpy as np

from . import latex, stats
from .exp import verdict as gate

MIN_SEEDS = gate.MIN_SEEDS
SEEDS = {"lower": "lower than the original", "higher": "higher than the original"}
SKIPPED = {"not_possible": "not possible", "duplicate": "duplicate", "not_run": "not run",
           "not_compared": "not compared"}  # fmt: skip


def _mean(xs) -> float:
    return float(np.mean(xs))


def _sd(xs) -> float | None:
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else None


def min_effect(seeds: int, variants: int) -> float | None:
    """The smallest |mean difference| / sd of the differences that can pass the paired test with
    `seeds` seeds when `variants` p-values are adjusted together (Holm): the smallest p must be
    below alpha / variants, so t must reach the two-sided critical value of that level with
    `seeds - 1` degrees of freedom, and the ratio is that t divided by sqrt(seeds). None without
    variants or with fewer than 2 seeds."""
    if variants < 1 or seeds < 2:
        return None
    from scipy import stats as sp

    return float(sp.t.ppf(1 - gate.ALPHA / variants / 2, seeds - 1) / np.sqrt(seeds))


def weak_words(seeds: int, variants: int) -> str:
    """The sentence a user reads before and after training: how large a difference must be to count."""
    d = min_effect(seeds, variants)
    if d is None:
        return ""
    return (
        f"With {seeds} seeds and {variants} variants a difference is only called lower or higher if "
        f"its mean is at least {d:.2f} times the standard deviation of its per-seed differences "
        "(Holm over all variants); a smaller one almost always ends `not distinguishable`. For a smaller "
        "effect use more --seeds, or --only for the parts that matter, decided before any result is "
        "seen: seeds added after a look at the results are a second look."
    )


def _row(v: dict) -> dict:
    keys = ("id", "change", "path", "op", "text", "plain_op", "why", "status", "reason", "params",
            "flops")  # fmt: skip
    return {**{k: v.get(k) for k in keys}, "verdict": None, "words": "", "n": 0, "seeds": [],
            "n_failed": 0, "failed_seeds": {}, "val_mean": None, "diff": None, "sd_diff": None, "g": None, "p": None,
            "p_adj": None, "noise": None, "test_mean": None, "test_diff": None}  # fmt: skip


def _compare(row: dict, got: dict, orig: dict) -> None:
    both = sorted(set(got) & set(orig))
    row.update(n=len(both), seeds=both)
    if len(both) < MIN_SEEDS:
        return
    a = np.array([got[s]["val"] for s in both])
    b = np.array([orig[s]["val"] for s in both])
    res = stats.paired(a, b)
    sd = float(np.std(a - b, ddof=1))
    g = None
    if res["t"] is not None:  # there is a spread to divide by (the tie rule of `stats.paired`)
        g = res["diff"] / sd * (1 - 3 / (4 * (len(both) - 1) - 1))
    ta = [got[s]["test"] for s in both if got[s].get("test") is not None]
    tb = [orig[s]["test"] for s in both if orig[s].get("test") is not None]
    row.update(val_mean=_mean(a), diff=res["diff"], sd_diff=sd, g=g, p=res["p"],
               noise=float(max(np.std(a, ddof=1), np.std(b, ddof=1))))  # fmt: skip
    if ta and len(ta) == len(tb) == len(both):
        row.update(test_mean=_mean(ta), test_diff=_mean(ta) - _mean(tb))


def _words(r: dict) -> str:
    v = r["verdict"]
    if v in ("lower", "higher"):
        return SEEDS[v] + " on validation (beyond the seed noise)"
    if v == "not distinguishable":
        return "not distinguishable from the original: " + r["reason"]
    if v == "identical scores":
        return "identical scores on every seed: no difference to test"
    if v == "constant difference":
        return (
            f"constant difference of {_signed(r['diff'])} on every seed: no variance to test, "
            "so no test was possible (the size of the difference is the only evidence)"
        )
    if v == "too few seeds":
        return f"{r['n']} paired seed(s) finished, {MIN_SEEDS} are needed for a paired test"
    return f"{v}: {r['reason']}" if r["reason"] else v


def analyze(variants: list[dict], runs: dict, failed: dict, seeds: list[int]) -> dict:
    """The study table: `original`, `variants` (one row per variant, in order, none dropped),
    `ranking` (compared rows by mean difference, the largest drop first), `family` (the number of
    p-values the Holm adjustment covers) and `seeds`."""
    orig = runs.get("original", {})
    rows = []
    for v in variants:
        r = _row(v)
        rows.append(r)
        if v["status"] != "ok":
            r["verdict"] = SKIPPED[v["status"]]
            continue
        got, bad = runs.get(v["id"], {}), failed.get(v["id"], {})
        r["n_failed"], r["failed_seeds"] = len(bad), dict(bad)
        _compare(r, got, orig)
        if not got and bad:
            r["verdict"], r["reason"] = "failed", next(iter(bad.values()))
        elif r["diff"] is None:
            r["verdict"] = "too few seeds"
    adj = stats.holm([r["p"] for r in rows])
    for r, p_adj in zip(rows, adj, strict=True):
        r["p_adj"] = p_adj
        if r["diff"] is not None and r["p"] is None:
            r["verdict"] = "identical scores" if r["diff"] == 0 else "constant difference"
        elif r["diff"] is not None:
            kind, why = gate.judge(r["diff"], r["p"], p_adj, r["noise"], symmetric=True)
            r["verdict"] = {"better": "higher", "worse": "lower", "tie": "not distinguishable"}[
                kind
            ]
            r["reason"] = why
        r["words"] = _words(r)
    vals = [x["val"] for x in orig.values()]
    tests = [x["test"] for x in orig.values() if x.get("test") is not None]
    original = {"n": len(vals), "seeds": sorted(orig), "val_mean": _mean(vals) if vals else None,
                "val_sd": _sd(vals), "test_mean": _mean(tests) if tests else None}  # fmt: skip
    ranked = sorted((r for r in rows if r["diff"] is not None), key=lambda r: (r["diff"], r["id"]))
    return {"original": original, "variants": rows, "ranking": ranked,
            "family": sum(r["p"] is not None for r in rows), "seeds": list(seeds)}  # fmt: skip


# ------------------------------------------------------------------------------------ the tables


def _num(x, nd=4) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _signed(x, nd=4) -> str:
    return "-" if x is None else f"{x:+.{nd}f}"


def _p(x) -> str:
    return "-" if x is None else f"{x:.3g}"


def count(n) -> str:
    """12345 -> `12.3K`, 2.5e6 -> `2.50M`, 3e9 -> `3.00G`; None -> `-`."""
    if n is None:
        return "-"
    for unit, size in (("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.{2 if unit != 'K' else 1}f}{unit}"
    return str(int(n))


def _change(r: dict) -> str:
    return r["text"]


def tex(text) -> str:
    """LaTeX text of a change: escaped, with `->` as an arrow (`>` alone prints as an upside-down
    question mark in the default font) and a leading minus as a minus sign."""
    return _minus(latex.esc(text).replace("->", r"$\to$"))


def _minus(text: str) -> str:
    """A leading minus of a number as a minus sign (a hyphen in text mode is too short)."""
    return "$-$" + text[1:] if text.startswith("-") else text


def notes(study: dict, res: dict) -> list[str]:
    """What the table does and does not say (the same sentences in Markdown and in LaTeX)."""
    n, m = len(res["seeds"]), res["family"]
    out = [
        (
            "Each row changes one part of this network and shows what happens in this network when "
            "that part is gone, replaced or smaller. It does not measure what the part is worth "
            "elsewhere. The differences of different rows do not add up: parts interact."
        ),
        (
            f"The decision metric is the {study['metric']}; the test score is only reported. "
            f"Every variant and the original are trained for {study['epochs']} epochs with the same "
            f"recipe, split and seeds ({n} seeds: {', '.join(map(str, res['seeds']))}); a seed changes "
            "the initialisation and the batch order, the split is fixed, so the validation sampling "
            "noise is not in the standard deviations."
        ),
        (
            f"Seed i of a variant is paired with seed i of the original (paired t test); the p-values of "
            f"the {m} compared variants are adjusted together (Holm). `lower` / `higher` need an "
            "adjusted p below 0.05 and a mean difference larger than the seed noise (the larger "
            "standard deviation of the two sides). The effect size is the paired Cohen d_z with "
            "Hedges' small-sample factor."
        ),
        (
            "`not distinguishable` means the data cannot tell the variant from the original with "
            "these seeds. It is not evidence that the part is equal, and not evidence that it is useless."
        ),
    ]
    out.append(
        "`constant difference` means every seed lost (or gained) exactly the same amount, and "
        "`identical scores` that every seed scored exactly the same as the original: there is no "
        "variance, so no paired test and no p-value exist. The first is a measured difference of "
        "that size on these seeds, not a tested finding; the second is no evidence of a difference."
    )
    if res["family"]:
        out.append(weak_words(len(res["seeds"]), res["family"]))
    ranked = study.get("ranked_epochs")
    if ranked and ranked > study["epochs"]:
        out.append(
            f"The design was ranked on {ranked} epochs; this study trains every network for only "
            f"{study['epochs']}, so the original scores below its leaderboard value."
        )
    if ranked and ranked < study["epochs"]:
        out.append(
            f"The design was ranked on a short recipe ({study['ranked_epochs']} epochs); this "
            f"study trains every network for {study['epochs']} epochs, so the original may not "
            "score what the ranking showed."
        )
    return out


def markdown(study: dict, res: dict) -> str:
    """study.md: the table, the variants that could not be compared, and the notes."""
    o = res["original"]
    head = [
        f"# Ablation study: {study['package']}",
        "",
        (
            f"Data: `{study['data']}`. Original: validation {_num(o['val_mean'])} "
            f"(sd {_num(o['val_sd'])}, {o['n']} seeds), test {_num(o['test_mean'])}, "
            f"{count(study.get('params'))} parameters, {count(study.get('flops'))} FLOPs."
        ),
        "",
        (
            "| # | variant | change | n | mean val | diff to original | sd of diff | effect g | p (Holm) | "
            "verdict | params | FLOPs | test (reported) |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(res["ranking"], 1):
        head.append(
            f"| {i} | {r['id']} | {_change(r)} | {r['n']} | {_num(r['val_mean'])} | {_signed(r['diff'])} | "
            f"{_num(r['sd_diff'])} | {_signed(r['g'], 2)} | {_p(r['p_adj'])} | {r['verdict']} | "
            f"{count(r['params'])} | {count(r['flops'])} | {_num(r['test_mean'])} |"
        )
    rest = [r for r in res["variants"] if r["diff"] is None]
    if rest:
        head += ["", "## Variants without a comparison", "", "| variant | change | verdict | why |",
                 "|---|---|---|---|"]  # fmt: skip
        head += [
            f"| {r['id']} | {r['text']} | {r['verdict']} | {r['reason'] or r['words']} |"
            for r in rest
        ]
    bad = [r for r in res["variants"] if r["failed_seeds"]]
    if bad:
        head += ["", "## Seeds that did not train", ""]
        head += [
            f"- {r['id']} ({_change(r)}): "
            + "; ".join(f"seed {s}: {w}" for s, w in r["failed_seeds"].items())
            for r in bad
        ]
    head += ["", "## How to read this", ""] + [f"- {t}" for t in notes(study, res)]
    why = [r for r in res["variants"] if r["plain_op"] or r["change"] == "replace"]
    if why:
        head += ["", "## Replacements", ""]
        head += [f"- {r['id']}: {r['text']}. {r['why']}" for r in why]
    return "\n".join(head) + "\n"


def short_n(row: dict, seeds: int) -> str:
    """` ($n=3$)` for a comparison on fewer seeds than the caption says, else ''."""
    return f" ($n={row['n']}$)" if 0 < row["n"] < seeds else ""


def short_note(rows: list[dict], seeds: int) -> str:
    """The caption's sentence about rows with fewer seeds, when there are any."""
    if not any(short_n(r, seeds) for r in rows):
        return ""
    return " A row with $n$ was compared on $n$ seeds only: the others did not train."


def latex_table(study: dict, res: dict, label: str = "tab:ablation") -> str:
    """The LaTeX (booktabs) table of the compared variants and the original; needs `booktabs`."""
    o = res["original"]
    lines = [
        r"% generated by dlnet study from study.json; needs \usepackage{booktabs}",
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{llcccrr}",
        r"\toprule",
        r"Variant & Verdict & $\Delta$ val & $g$ & $p$ (Holm) & Params & FLOPs \\",
        r"\midrule",
        (
            f"original & -- & {latex.pm(o['val_mean'], o['val_sd'])} & -- & -- & "
            f"{latex.esc(count(study.get('params')))} & {latex.esc(count(study.get('flops')))} \\\\"
        ),
        r"\midrule",
    ]
    for r in res["ranking"]:
        delta = _minus(latex.pm(r["diff"], r["sd_diff"]))
        if r["diff"] >= 0:
            delta = "$+$" + delta
        g = "--" if r["g"] is None else _minus(f"{r['g']:.2f}")
        p_adj = "--" if r["p_adj"] is None else f"{r['p_adj']:.3g}"
        lines.append(
            f"{tex(_change(r))} & {latex.esc(r['verdict'])}{short_n(r, len(res['seeds']))} & {delta} & {g} & {p_adj} & "
            f"{latex.esc(count(r['params']))} & {latex.esc(count(r['flops']))} \\\\"
        )
    n = len(res["seeds"])
    caption = (
        f"Ablation of {latex.esc(study['package'])}: mean difference of the validation score to "
        f"the original ($\\pm$ sd of the paired differences over {n} seeds), paired effect size $g$, "
        f"paired $t$ test with Holm adjustment over {res['family']} variants. A difference inside "
        "the seed noise is not distinguishable from zero. Each row is one change to this network; "
        "differences between rows do not add up." + short_note(res["ranking"], n)
    )
    lines += [r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
              r"\end{table}"]  # fmt: skip
    return "\n".join(lines) + "\n"
