"""The numbers and the words of a benchmark of the user's own network (`dlnet benchmark`).

Nothing new is decided here. Yours is the `original` of `study_stats.analyze`: every other network
(a baseline of the run, another `--model`, a classical reference) is paired with it on the seeds
both have (seed i with seed i, the same split), the p-values of ALL of them are Holm-adjusted
together, and the words come from the one verdict rule (`exp.verdict.judge`, symmetric: a loss
needs the margin over the seed noise too). The score that decides is the VALIDATION score; test is
reported next to it. A classical reference is one fixed number (it has no seed): it enters as a
network that scores that number on every seed, so the paired test is a one-sample test of your
per-seed scores against it.

The seeds say whether another training would give the same answer; they do not say whether another
validation set would. So a difference is called better or worse only when BOTH agree: the test over the
seeds and the paired bootstrap over the validation samples (`paired.compare`, the rule of `dlnet design`;
`val_interval` and `test_interval` of a row). It needs what every network did on every sample
(`samples.npz` of a trial); without it (a training or a design made before v2.20.0) the seeds decide alone
and the notes say so.

`analyze` returns `rows` (one per other network, in table order), the `headline` (what the reader
must see first: who beat yours) and the totals. `markdown` and `latex_table` write the files.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import latex, paired, sr_start, study_stats

YOURS = {"lower": "better", "higher": "worse", "not distinguishable": "not distinguishable"}
COMPARED = ("better", "worse", "not distinguishable", "constant difference", "identical scores")
KINDS = {"yours": "yours", "baseline": "baseline", "reference": "classical reference"}
CLASSICAL_NOTE = (
    "A classical reference is trained once on the same split (no seeds): it is compared with the "
    "per-seed scores of your network by a one-sample test."
)

OPTIMISM_NOTE = (
    "Validation scores are a little optimistic: a network keeps its best epoch on validation, and the design "
    "chose the baselines on the same validation split. A classical reference has neither advantage. Look at the "
    "test column before you claim a win."
)


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def _sd(xs):
    return float(np.std(xs, ddof=1)) if len(xs) > 1 else None


def _spread(values: list[float]) -> dict:
    return {"mean": _mean(values), "sd": _sd(values), "n": len(values)}


def _metric_spread(extras: dict, net: str, split: str, key: str) -> dict:
    vals = [
        e[split][key]
        for e in extras.get(net, {}).values()
        if (e.get(split) or {}).get(key) is not None
    ]
    return _spread(vals)


def _per_class(extras: dict, net: str) -> dict:
    """Mean test accuracy of every class over the seeds of one network."""
    acc: dict[str, list[float]] = {}
    for e in extras.get(net, {}).values():
        for c, v in ((e.get("per_class") or {}).get("test") or {}).items():
            acc.setdefault(c, []).append(v)
    return {
        c: float(np.mean(v)) for c, v in sorted(acc.items(), key=lambda kv: (len(kv[0]), kv[0]))
    }


@lru_cache(maxsize=256)
def _compared(files: tuple, part: str) -> dict | None:
    """The comparison of `((file, when) of yours, (file, when) of the other)` per seed. The record of a
    finished training never changes, and the dashboard asks for the table every few seconds."""
    load = lru_cache(maxsize=None)(paired.load)  # a classical reference is one file for every seed
    return paired.tidy(
        paired.compare([tuple(load(f).get(part) for f, _ in pair) for pair in files])
    )


def _interval(samples: dict, yours: str, other: str, seeds: list[int], part: str) -> dict | None:
    """Yours minus another network on the samples of `part`, over the paired seeds; None when one of
    these trainings has no per-sample record."""
    files = [(samples.get(yours, {}).get(i), samples.get(other, {}).get(i)) for i in seeds]
    if any(None in pair for pair in files):
        return None
    return _compared(tuple(files), part)


def _both_agree(row: dict) -> None:
    """The verdict of the seeds stands only when the interval over the validation samples says the same;
    a verdict that says nothing (`not distinguishable`) names the interval when that one is clear."""
    res = row["val_interval"]
    said = paired.side(res)
    if res is None or row["verdict"] not in (*YOURS.values(), "constant difference"):
        return
    if row["verdict"] in ("better", "worse") and said != row["verdict"]:
        few = "too few independent samples to judge: " if said == "too few units" else ""
        inside = "" if few else ", which includes 0" if said == "unclear" else ""
        row["reason"] = (
            f"beyond the seed noise (Holm p = {study_stats._p(row['p_adj'])}), but the validation samples do not "
            f"confirm it: {few}{paired.words(res)}{inside}"
        )
        row["verdict"] = "not distinguishable"
        row["words"] = "not distinguishable from yours: " + row["reason"]
    elif row["verdict"] == "not distinguishable" and said in ("better", "worse"):
        row["reason"] = f"{row['reason']}; the seeds do not confirm what these samples show: {paired.words(res)}"  # fmt: skip
        row["words"] = "not distinguishable from yours: " + row["reason"]
    else:
        row["words"] += f"; on the validation samples: {paired.words(res)}"


def analyze(s: dict, runs: dict, failed: dict, extras: dict, samples: dict | None = None) -> dict:
    """The table of benchmark state `s` given the scores `runs[net][seed] = {val, test}`, the crashed
    seeds `failed[net][seed]` and the extras `extras[net][seed] = {val, test (metric dicts), per_class,
    sec_per_epoch}`; `samples[net][seed] = (file, when it was written)` is the record of what each
    training did on every sample (a classical reference: the same file for every seed)."""
    samples = samples or {}
    nets = {n["id"]: n for n in s["nets"]}
    yours = next(n for n in s["nets"] if n["kind"] == "yours")
    seeds = [int(x) for x in s["seeds"]]
    runs = {k: dict(v) for k, v in runs.items()}
    for n in s["nets"]:  # a classical reference: its one number on every seed of yours
        if n["kind"] == "reference" and n["val"] is not None:
            runs[n["id"]] = {
                sd: {"val": n["val"], "test": n.get("test")} for sd in runs.get(yours["id"], {})
            }
    variants = [
        {"id": n["id"], "status": "not_compared" if n["kind"] == "reference" and n.get("error") else "ok", "text": n["name"],
         "reason": n.get("error"), "params": n.get("params"), "flops": n.get("flops")}
        for n in s["nets"] if n["id"] != yours["id"]
    ]  # fmt: skip
    for v in variants:  # the reason of a network that did not train goes to the table
        if v["reason"] and v["status"] == "ok":
            failed.setdefault(v["id"], {}).setdefault(-1, v["reason"])
    res = study_stats.analyze(
        variants, {**runs, "original": runs.get(yours["id"], {})}, failed, seeds
    )
    rows = []
    for r in res["variants"]:
        n = nets[r["id"]]
        verdict = YOURS.get(r["verdict"], r["verdict"])
        words = r["words"]
        if r["verdict"] in YOURS:
            words = {"better": "yours is better than " + n["name"] + " on validation (beyond the seed noise)",
                     "worse": "yours is worse than " + n["name"] + " on validation (beyond the seed noise)",
                     "not distinguishable": "not distinguishable from yours: " + (r["reason"] or "")}[verdict]  # fmt: skip
        elif (
            r["verdict"] == "constant difference"
        ):  # the study's words give the sign of (it - yours)
            words = (f"constant difference of {study_stats._signed(-r['diff'])} (yours minus {n['name']}) on every "
                     "seed: no variance to test, so no test was possible (the size of the difference is the only evidence)")  # fmt: skip
        rows.append({**{k: r[k] for k in ("id", "n", "n_failed", "val_mean", "p", "p_adj", "noise", "test_mean", "reason")},
                     "name": n["name"], "kind": n["kind"], "verdict": verdict, "words": words,
                     "delta": None if r["diff"] is None else -r["diff"],  # yours - this network
                     "sd_delta": r["sd_diff"], "g": None if r["g"] is None else -r["g"],
                     "test_delta": None if r["test_diff"] is None else -r["test_diff"],
                     "val_interval": _interval(samples, yours["id"], r["id"], r["seeds"], "va"),
                     "test_interval": _interval(samples, yours["id"], r["id"], r["seeds"], "te")})  # fmt: skip
        _both_agree(rows[-1])
    own = _spread([x["val"] for x in runs.get(yours["id"], {}).values()])
    res_yours = {"id": yours["id"], "name": yours["name"], **own,
                 "test": _spread([x["test"] for x in runs.get(yours["id"], {}).values() if x.get("test") is not None])}  # fmt: skip
    table = []
    for n in s["nets"]:
        rr = runs.get(n["id"], {})
        table.append({
            "id": n["id"], "name": n["name"], "kind": n["kind"], "lr": n.get("lr"), "lr_how": n.get("lr_how"),
            "wd": n.get("wd"), "batch": n.get("batch"), "epochs": s["epochs"], "params": n.get("params"),
            "flops": n.get("flops"), "val": _spread([x["val"] for x in rr.values()]),
            "test": _spread([x["test"] for x in rr.values() if x.get("test") is not None]),
            "sec_per_epoch": _mean([e["sec_per_epoch"] for e in extras.get(n["id"], {}).values() if e.get("sec_per_epoch")]),
            "oa": _metric_spread(extras, n["id"], "test", "accuracy"),
            "aa": _metric_spread(extras, n["id"], "test", "balanced_accuracy"),
            "kappa": _metric_spread(extras, n["id"], "test", "kappa"),
            "per_class": _per_class(extras, n["id"]), "seeds": sorted(rr), "failed": failed.get(n["id"], {}),
            "error": n.get("error")})  # fmt: skip
        if n["kind"] == "reference" and rr:  # one run, no seeds: one number, no spread
            table[-1]["val"], table[-1]["test"] = (
                {**table[-1][k], "sd": None, "n": 1} for k in ("val", "test")
            )
    return {"yours": res_yours, "rows": rows, "table": table, "family": res["family"], "seeds": seeds,
            "headline": headline(yours["name"], rows)}  # fmt: skip


def headline(name: str, rows: list[dict]) -> list[str]:
    """What comes first in the report: who beats yours (a classical reference first), then who yours
    beats. A difference that is the same on every seed cannot be tested, but it is a difference: it
    is said with its size, a loss first."""
    out = []
    worse = sorted(
        (r for r in rows if r["verdict"] == "worse"),
        key=lambda r: (r["kind"] != "reference", r["delta"]),
    )
    for r in worse:
        what = "a CLASSICAL REFERENCE" if r["kind"] == "reference" else "a baseline"
        out.append(f"{name} is WORSE than {r['name']} ({what}) on validation: {study_stats._signed(r['delta'])} "
                   f"(Holm p = {study_stats._p(r['p_adj'])}).")  # fmt: skip
    better = [r["name"] for r in rows if r["verdict"] == "better"]
    tie = [r["name"] for r in rows if r["verdict"] == "not distinguishable"]
    constant = [r for r in rows if r["verdict"] == "constant difference"]
    for r in sorted(constant, key=lambda r: (r["delta"] > 0, r["kind"] != "reference", r["delta"])):
        what = "a CLASSICAL REFERENCE" if r["kind"] == "reference" else "a baseline"
        side = "BELOW" if r["delta"] < 0 else "above"
        out.append(f"{name} scores {side} {r['name']} ({what}) by the same amount on every seed: "
                   f"{study_stats._signed(r['delta'])} on validation. No spread, so no test was possible.")  # fmt: skip
    confirmed = all(r.get("val_interval") for r in rows if r["verdict"] == "better")
    if better:
        out.append(
            f"{name} is better than {', '.join(better)} on validation, beyond the seed noise"
            + (" and on the samples." if confirmed else ".")
        )
    if tie:
        out.append(f"Not distinguishable from {name}: {', '.join(tie)} (a result: with these seeds {'and samples ' if any(r.get('val_interval') for r in rows) else ''}the data do not separate them).")  # fmt: skip
    same = [r["name"] for r in rows if r["verdict"] == "identical scores"]
    if same:
        out.append(f"{name} has the same validation score on every seed as {', '.join(same)}.")
    other = [r["name"] for r in rows if r["verdict"] not in COMPARED]
    if other:
        out.append(f"No comparison for: {', '.join(other)} (see the table).")
    return out or [f"{name}: nothing to compare with."]


def _start_note(s: dict) -> list[str]:
    """What `--sr-base` did (dlnet/sr_start.py)."""
    if (base := s.get("sr_base")) is None:
        return []
    image = sr_start.text(base) if base else "bicubic interpolation of the input"
    return [
        f"Start: every baseline adds its correction to {image} (--sr-base), and so does yours when it uses `base`."
    ]


def notes(s: dict, res: dict) -> list[str]:
    seeds = len(res["seeds"])
    out = [
        (
            f"Validation decides; the test score is reported and never used to choose, rank or judge. {seeds} seeds, "
            f"seed i of one network against seed i of another (same split, same preprocessing, {s['epochs']} epochs)."
        ),
        (
            f"Paired t test on the per-seed differences, Holm-adjusted over {res['family']} comparison(s); a "
            "difference is called better or worse only when it also exceeds the seed noise (the larger sd of the two "
            "sides). Otherwise it is not distinguishable, which is a result, not a missing one."
        ),
        "Learning rate: " + s["lr_note"],
        (
            "Weight decay and batch size: each baseline has the value its design searched, yours the value of "
            f"{s['reference']['name']} unless --wd/--batch was given."
        ),
        *_start_note(s),
        "FLOPs: matrix-multiply and convolution FLOPs of one sample in evaluation mode, counted the same way for every network.",
    ]
    out += _interval_notes(res["rows"])
    out.append(OPTIMISM_NOTE)
    if any(n["kind"] == "reference" for n in s["nets"]):
        out.append(CLASSICAL_NOTE)
    env = s.get("env")
    if env:
        out.append(
            f"Reproduce: dlnet {env['dlnet']}, torch {env['torch']}, python {env['python']}; seeds "
            f"{res['seeds'][0]}..{res['seeds'][-1]}, split seed {env['split_seed']}, data recipe {env['data_recipe']}."
        )
    return out


def _interval_notes(rows: list[dict]) -> list[str]:
    """What the intervals are, and which comparisons have none."""
    have = [r for r in rows if r["val_interval"]]
    out = []
    if have:
        res = have[0]["val_interval"]
        out.append(
            f"The interval in brackets is about the samples: both networks are scored on the same ones, and the "
            f"independent units (unit: {res['unit']}) are drawn again {res['resamples']} times (paired bootstrap, 95 % "
            "for each comparison, not adjusted for their number). Better or worse needs it on the same side of 0 "
            "as the seeds: the seeds alone cannot say whether other samples would give the same answer."
        )
    without = [r["name"] for r in rows if r["verdict"] in COMPARED and not r["val_interval"]]
    if without:
        out.append(
            f"No per-sample record for {', '.join(without)} (made before DLNet 2.20.0): there only the seeds "
            "decide, and whether another validation set would agree is not known. Run it again to know."
        )
    return out


def _with_interval(delta, res) -> str:
    text = study_stats._signed(delta)
    return (
        text if not res or res["low"] is None else f"{text} [{res['low']:+.4f}, {res['high']:+.4f}]"
    )


def _fmt(x, nd=4):
    return study_stats._num(x, nd)


def _cell(sp: dict, nd=4) -> str:
    return (
        "-"
        if sp["mean"] is None
        else (
            f"{sp['mean']:.{nd}f}"
            if sp["sd"] is None
            else f"{sp['mean']:.{nd}f} ± {sp['sd']:.{nd}f}"
        )
    )


def _lr(t: dict) -> str:
    return "-" if t["lr"] is None else f"{t['lr']:g} ({t['lr_how'] or '-'})"


def markdown(s: dict, res: dict) -> str:
    """benchmark.md."""
    y = res["yours"]
    hsi = s.get("plugin") == "hsi"
    lines = [f"# Benchmark: {y['name']} against {len(s['nets']) - 1} network(s)", "",
             f"Data: `{s['data']}`. Metric: {s['metric']}. Reference data recipe: `{s['reference']['package']}`.", "",
             "## Result", ""]  # fmt: skip
    lines += [f"- {h}" for h in res["headline"]]
    cols = [
        "network",
        "kind",
        "lr",
        "wd",
        "batch",
        "params",
        "FLOPs",
        "s/epoch",
        "val (mean ± sd)",
        "test (reported)",
    ]
    if hsi:
        cols += ["OA", "AA", "kappa"]
    lines += ["", "## Table", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for t in res["table"]:
        row = [t["name"], KINDS[t["kind"]], _lr(t), _fmt(t["wd"], 6) if t["wd"] is not None else "-",
               str(t["batch"] or "-"), study_stats.count(t["params"]), study_stats.count(t["flops"]),
               _fmt(t["sec_per_epoch"], 2), _cell(t["val"]), _cell(t["test"])]  # fmt: skip
        if hsi:
            row += [_cell(t["oa"]), _cell(t["aa"]), _cell(t["kappa"])]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"## Paired differences to {y['name']}", "",
              "| network | n | mean val | yours − it | sd of diff | effect g | p (Holm) | verdict | test diff (reported) |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in res["rows"]:
        lines.append(f"| {r['name']} | {r['n']} | {_fmt(r['val_mean'])} | {_with_interval(r['delta'], r['val_interval'])} | "
                     f"{_fmt(r['sd_delta'])} | {study_stats._signed(r['g'], 2)} | {study_stats._p(r['p_adj'])} | "
                     f"{r['verdict']} | {_with_interval(r['test_delta'], r['test_interval'])} |")  # fmt: skip
    why = [r for r in res["rows"] if r["verdict"] not in ("better", "worse")]
    if why:
        lines += ["", "## In words", ""] + [f"- {r['name']}: {r['words']}" for r in why]
    classes = sorted({c for t in res["table"] for c in t["per_class"]}, key=lambda c: (len(c), c))
    if hsi and classes:
        lines += ["", "## Accuracy per class (test, mean over the seeds)", "",
                  "| class | " + " | ".join(t["name"] for t in res["table"]) + " |",
                  "|---|" + "---|" * len(res["table"])]  # fmt: skip
        for c in classes:
            lines.append(
                f"| {c} | " + " | ".join(_fmt(t["per_class"].get(c)) for t in res["table"]) + " |"
            )
    bad = [(t["name"], t["failed"]) for t in res["table"] if t["failed"]]
    if bad:
        said = lambda why: "; ".join(w if int(k) < 0 else f"seed {k}: {w}" for k, w in why.items())
        lines += ["", "## Seeds that did not train", ""] + [f"- {n}: {said(w)}" for n, w in bad]
    lines += ["", "## How to read this", ""] + [f"- {x}" for x in notes(s, res)]
    return "\n".join(lines) + "\n"


def latex_table(s: dict, res: dict, label: str = "tab:benchmark") -> str:
    """The LaTeX (booktabs) table: every network with val / test and, for the others, the paired difference."""
    by = {r["id"]: r for r in res["rows"]}
    lines = [r"% generated by dlnet benchmark from benchmark.json; needs \usepackage{booktabs}",
             r"\begin{table}[t]", r"\centering", r"\begin{tabular}{llrrcccl}", r"\toprule",
             r"Network & Kind & Params & FLOPs & Val & Test & $\Delta$ val & Verdict \\", r"\midrule"]  # fmt: skip
    for t in res["table"]:
        r = by.get(t["id"])
        delta = (
            "--" if r is None or r["delta"] is None else study_stats._minus(f"{r['delta']:+.4f}")
        )
        lines.append(
            f"{latex.esc(t['name'])} & {latex.esc(KINDS[t['kind']])} & {latex.params_cell(t['params'])} & "
            f"{latex.esc(study_stats.count(t['flops']))} & {latex.pm(t['val']['mean'], t['val']['sd'])} & "
            f"{latex.pm(t['test']['mean'], t['test']['sd'])} & {delta} & "
            f"{latex.esc(r['verdict'] if r else '--')}"
            f"{study_stats.short_n(r, len(res['seeds'])) if r else ''} \\\\"
        )
    caption = (
        f"{latex.esc(res['yours']['name'])} against baselines: validation and test score "
        f"($\\pm$ sd over {len(res['seeds'])} seeds), mean difference of the validation score (yours minus the network), "
        f"paired $t$ test with Holm adjustment over {res['family']} comparison(s). Validation decides; test is reported. "
        + (
            "A difference inside the seed noise, or whose 95\\,\\% paired bootstrap interval over the validation "
            "samples includes zero, is not distinguishable from zero."
            if any(r["val_interval"] for r in res["rows"])
            else "A difference inside the seed noise is not distinguishable from zero."
        )
        + study_stats.short_note(res["rows"], len(res["seeds"]))
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"
