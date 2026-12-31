"""The report and the tables of a benchmark suite: Markdown, CSV and LaTeX (booktabs).

Validation decides (ranks, wins, tests over the scenes); a table of test scores is marked as such. The
best score of a column is bold, the second best underlined; scores equal in the digits shown are marked
alike. A method without all its seeds in a cell has no score there."""

from __future__ import annotations

import csv
import io
import re

from . import claims, latex
from .benchmark_suite_baselines import OWN
from .benchmark_suite_stats import METRICS, MIN_SCENES, best_places

PARTS = {"val": "validation", "test": "test"}
MARKS = {"md": ("**{}**", "<u>{}</u>"), "tex": (r"\textbf{{{}}}", r"\underline{{{}}}")}


def _score(cell: dict, method: str, part: str, metric: str) -> dict | None:
    for m in (cell["result"] or {"methods": []})["methods"]:
        if m["name"] == method and m["complete"]:
            return m[part].get(metric)
    return None


def _metrics(g: dict) -> list[str]:
    have = {k for c in g["cells"] if c["result"] for m in c["result"]["methods"] for k in m["test"]}
    return [k for k in METRICS if k in have]


def _primary(g: dict) -> str:
    return next((c["result"]["about"]["primary"] for c in g["cells"] if c["result"]), "score")


def places(values: list, metric: str, pm: str) -> list[tuple[str | None, int | None]]:
    """`(text, place)` of the scores of one column, 0 is the best; scores equal in the digits shown are
    equal. A missing score has neither."""
    _, _, up, nd = metric_info(metric)
    shown = [None if v is None or v["mean"] is None else round(v["mean"], nd) for v in values]
    texts = [None if x is None else f"{v['mean']:.{nd}f}" + (f" {pm} {v['sd']:.{nd}f}" if v["sd"] is not None else "")
             for v, x in zip(values, shown, strict=True)]  # fmt: skip
    return list(zip(texts, best_places(shown, up), strict=True))


def metric_info(key: str) -> tuple[str, str, bool, int]:
    """`(name, unit, higher is better, digits)`; a score DLNet has no name for is higher is better, as every
    score that decides is."""
    return METRICS.get(key, (key.replace("_", " "), "", True, 4))


def _mark(values: list, metric: str, how: str, pm: str) -> list[str]:
    """The texts of one column, the best and the second best marked."""
    got = places(values, metric, pm)
    several = len({p for _, p in got if p is not None}) > 1
    none = "-" if how == "md" else "--"
    return [none if text is None else MARKS[how][place].format(text) if several and place is not None and place < 2 else text
            for text, place in got]  # fmt: skip


def _title(metric: str, part: str) -> str:
    name, unit, up, _ = METRICS[metric]
    what = "validation, decides" if part == "val" else "test, reported only"
    return f"{name}{f' ({unit})' if unit else ''}, {'higher' if up else 'lower'} is better: {what}"


def tables(g: dict, by: str, how: str = "md") -> list[dict]:
    """`{title, columns, rows, scene, metric, part}` of every table: `by` metric (a column per scene and
    condition) or scene (a column per condition and metric)."""
    pm = "±" if how == "md" else r"$\pm$"
    primary, names = _primary(g), [m["name"] for m in g["methods"]]
    out = []
    wanted = [("val", primary)] if primary in METRICS else []
    wanted += [("test", k) for k in _metrics(g)]
    if by == "metric":
        for part, metric in wanted:
            cols = [_mark([_score(c, n, part, metric) for n in names], metric, how, pm) for c in g["cells"]]  # fmt: skip
            out.append({"title": _title(metric, part), "part": part, "scene": None,
                        "columns": [f"{c['scene']}, {c['condition']}" for c in g["cells"]],
                        "rows": [[n, *(col[i] for col in cols)] for i, n in enumerate(names)]})  # fmt: skip
        return out
    for scene in dict.fromkeys(c["scene"] for c in g["cells"]):
        mine = [c for c in g["cells"] if c["scene"] == scene]
        here = [n for n in names if any(_score(c, n, "val", primary) or _score(c, n, "test", primary) for c in mine)]  # fmt: skip
        heads, cols = [], []
        for c in mine:
            for part, metric in wanted:
                label = METRICS[metric][0] + (" (val)" if part == "val" else "")
                heads.append(f"{c['condition']}: {label}")
                cols.append(_mark([_score(c, n, part, metric) for n in here], metric, how, pm))
        out.append({"title": f"{scene}: test scores, reported only; the columns (val) decide", "part": "test",
                    "scene": scene, "columns": heads,
                    "rows": [[n, *(col[i] for col in cols)] for i, n in enumerate(here)]})  # fmt: skip
    return out


# -------------------------------------------------------------------------------- Markdown


def _md_table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(r) + " |" for r in rows)]  # fmt: skip


def _num(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def _p(x: float) -> str:
    return f"{x:.3g}"


def headline(g: dict) -> list[str]:
    """What a reader must see first."""
    if not g["done"]:
        return ["No cell is finished yet."]
    own = g["methods"][0]["name"]
    out = []
    if g["done"] < g["total"]:
        out.append(f"{g['done']} of {g['total']} cells are finished: the table is not complete.")
    mean = g["val"]["mean_rank"]
    if mean:
        best = min(mean, key=lambda n: mean[n])
        first = "the best" if best == own else f"the best is {best} with {mean[best]:.2f}"
        out.append(f"{own} has the mean rank {mean[own]:.2f} of {len(mean)} methods on validation ({first}).")  # fmt: skip
    lose = [n for n, v in g["versus"].items() if v["losses"] and v["losses"] >= v["wins"]]
    if lose:
        out.append(f"{own} loses to {', '.join(lose)} at least as often as it wins.")
    if g["few_seeds"]:
        out.append("Two seeds give a spread and no verdict: no cell is counted as won or lost. Use 3 or more.")  # fmt: skip
    if g["val"]["note"]:
        out.append(g["val"]["note"])
    return out


def _versus_rows(g: dict) -> list[list[str]]:
    val, test = g["val"]["mean_rank"], g["test"]["mean_rank"]
    out = []
    for m in g["methods"]:
        n, v = m["name"], g["versus"].get(m["name"])
        tally = [str(v[k]) for k in ("wins", "ties", "losses", "not_judged")] if v else ["-"] * 4
        out.append([n, _num(val.get(n)), _num(test.get(n)), *tally])
    return out


def _spread_rows(g: dict) -> tuple[list[str], list[list[str]]]:
    spread = g["val"]["spread"]
    conditions = list(next(iter(spread.values()))["by_condition"]) if spread else []
    rows = [[n, *(_num(s["by_condition"][c]) for c in conditions), _num(s["spread"])]
            for n, s in spread.items()]  # fmt: skip
    return ["method", *conditions, "spread (worst - best)"], rows


def _interval(res: dict | None, nd: int) -> str:
    if res is None:
        return "-"
    if res["low"] is None:
        return f"{res['diff']:+.{nd}f}"
    return f"{res['diff']:+.{nd}f} [{res['low']:+.{nd}f}, {res['high']:+.{nd}f}]"


def _difference_rows(g: dict) -> list[list[str]]:
    nd = METRICS.get(_primary(g), ("", "", True, 4))[3]
    out = []
    for c in g["cells"]:
        for m in (c["result"] or {"methods": []})["methods"]:
            v = m["versus"]
            if v:
                said = v["outcome"] or f"not judged ({v['why']})"
                out.append([c["scene"], c["condition"], m["name"], _interval(v["val"], nd), said, _interval(v["test"], nd)])  # fmt: skip
    return out


def _tests(res: dict) -> list[str]:
    """The tests over the scenes in words; [] when there is none."""
    f = res["friedman"]
    if f is None:
        return []
    out = [(f"- Friedman test with the Iman-Davenport correction over {f['scenes']} scenes and {f['methods']} methods: "
           f"chi2 = {f['chi2']:.3f}, F({f['df'][0]}, {f['df'][1]}) = {f['F']:.3f}, p = {_p(f['p'])}.")]  # fmt: skip
    for w in res["wilcoxon"]:
        out.append(f"- Against {w['method']}: Wilcoxon signed-rank, R+ = {w['plus']:g}, R- = {w['minus']:g}, p = {_p(w['p'])}, "
                   f"Holm p = {_p(w['p_adj'])}.")  # fmt: skip
    return out


def _settings(g: dict) -> list[str]:
    spec = g["spec"]
    lr = "the rate of its settings, no search"
    if spec["lr"] != "recipe":
        rates = ", ".join(f"{x:g}" for x in spec["lr"])
        lr = f"the best of {rates} on validation, on a seed that is not evaluated" if len(spec["lr"]) > 1 else rates  # fmt: skip
    lines = [(f"Every network: {spec['epochs']} epochs, {spec['seeds']} seeds, learning rate: {lr}. One network is trained per "
             "scene and condition; no network is tested on a scene it was not trained on."), ""]  # fmt: skip
    head = ["baseline", "after", "width", "depth", "batch", "weight decay", "lr of its settings", "differs from it"]  # fmt: skip
    lines += _md_table(head, [[b["name"], b["source"], str(b["width"]), str(b["depth"]), str(spec["batch"] or b["batch"]),
                               f"{b['wd'] if spec['wd'] is None else spec['wd']:g}", f"{b['lr']:g}", b["note"] or "-"]
                              for b in spec["baselines"]])  # fmt: skip
    lines += ["", ("The baselines have the size of their paper where the table says so, and are trained with the recipe of DLNet "
              "(AdamW, cosine, best epoch on validation), as yours is: their numbers are not the numbers of the papers.")]  # fmt: skip
    if any(b["source"] == OWN for b in spec["baselines"]):
        lines.append(f'"{OWN}" marks a baseline you cannot cite.')
    return lines


def _data_lines(g: dict) -> list[str]:
    out = []
    for c in g["cells"]:
        if c["result"]:
            about = c["result"]["about"]
            tr, va, te = about["n"]
            out.append(f"- **{c['cell']}** (benchmark `{c['benchmark']}`): {tr} training, {va} validation, {te} test samples.")  # fmt: skip
            out += [f"  - {x}" for x in (*about["protocol"], *(f"Warning: {w}" for w in about["warnings"]))]  # fmt: skip
    return out


def markdown(g: dict, by: str = "metric") -> str:
    spec = g["spec"]
    lines = [f"# Benchmark suite {g['id']}: {len(spec['scenes'])} scene(s) x {len(spec['conditions'])} condition(s)", ""]  # fmt: skip
    lines += [f"- {x}" for x in headline(g)]
    lines += ["", f"## {claims.TITLE}", "", *claims.lines(claims.findings(g))]
    late = [c for c in g["cells"] if c["status"] != "done"]
    if late:
        lines += ["", "## Cells that are not finished", ""]
        lines += [f"- {c['cell']}: {c['status']}{': ' + c['error'] if c['error'] else ''}" for c in late]  # fmt: skip
    if not g["done"]:
        return "\n".join(lines) + "\n"
    own = g["methods"][0]["name"]
    for t in tables(g, by):
        lines += ["", f"## {t['title']}", "", *_md_table(["method", *t["columns"]], t["rows"])]
    lines += ["", ("Best **bold**, second best <u>underlined</u>; mean ± standard deviation over the seeds, a classical "
              "reference has none."), "", f"## {own} against every method", "",
              *_md_table(VERSUS_HEAD, _versus_rows(g)),
              "", (f"Wins, ties and losses of {own} over the cells, on validation: a win needs the seeds (paired t test, Holm) "
              "and the 95 % paired interval over the samples of the cell to agree. Ranks are over the cells of the scenes in which every "
              "method has every score, 1 is the best.")]  # fmt: skip
    if g["val"]["left_out"]:
        lines.append(f"Not in the ranks (a score is missing): {', '.join(g['val']['left_out'])}.")
    why = sorted({w for v in g["versus"].values() for w in v["why"]})
    if why:
        lines.append(f"Not judged: {'; '.join(why)}.")
    head, rows = _spread_rows(g)
    if len(head) > 3:
        lines += ["", "## Does the order depend on the condition?", "", *_md_table(head, rows), "",
                  ("Mean rank on validation in each condition. A method with a large spread is good under one degradation or "
                  "split and not under another, so one condition alone would have given another order.")]  # fmt: skip
    unit = METRICS.get(_primary(g), (_primary(g),))[0]
    lines += ["", f"## Paired differences: {own} minus the method, {unit}", "",
              *_md_table(["scene", "condition", "method", "validation [95 %]", "outcome", "test [95 %] (reported)"], _difference_rows(g)),
              "", f"## Statistics over the scenes (at least {MIN_SCENES})", ""]  # fmt: skip
    lines += _tests(g["val"]) or [f"- {g['val']['note']}"]
    if g["val"]["friedman"]:
        lines += ["", ("On the validation scores; the unit is the scene, its conditions are averaged first because they "
                  "are not independent (Demsar 2006). On the test scores, reported only:"), "", *_tests(g["test"])]  # fmt: skip
    lines += ["", "## Settings", "", *_settings(g), "", "## Data", "", *_data_lines(g)]
    return "\n".join(lines) + "\n"


VERSUS_HEAD = ["method", "mean rank (validation)", "mean rank (test)", "wins", "ties", "losses", "not judged"]  # fmt: skip


def page(g: dict, by: str = "metric") -> dict:
    """What the dashboard and an MCP client show of a suite: the report, its tables and its cells."""
    cells = [{k: c[k] for k in ("cell", "scene", "condition", "status", "error", "benchmark")} for c in g["cells"]]  # fmt: skip
    shown = [{k: t[k] for k in ("title", "columns", "rows")} for t in (tables(g, by) if g["done"] else ())]  # fmt: skip
    versus = {"columns": VERSUS_HEAD, "rows": _versus_rows(g)}
    return {"id": g["id"], "done": g["done"], "total": g["total"], "headline": headline(g), "cells": cells,
            "tables": shown, "versus": versus, "claims": claims.findings(g), "markdown": markdown(g, by)}  # fmt: skip


# -------------------------------------------------------------------------------- CSV and LaTeX


def csv_text(g: dict) -> str:
    """One row per scene, condition, method, part and metric, with every digit."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ("scene", "condition", "method", "kind", "part", "metric", "mean", "sd", "n", "complete")
    )
    for c in g["cells"]:
        for m in (c["result"] or {"methods": []})["methods"]:
            for part, name in PARTS.items():
                for k, v in m[part].items():
                    if k != "score" and v["mean"] is not None:
                        w.writerow((c["scene"], c["condition"], m["name"], m["kind"], name, k, repr(v["mean"]),
                                    "" if v["sd"] is None else repr(v["sd"]), v["n"], m["complete"]))  # fmt: skip
    return buf.getvalue()


def tex_table(head: list[str], align: str, body: list[str], caption: str, label: str) -> list[str]:
    """One booktabs `table*`. `head` and `body` are finished lines; the caption is LaTeX."""
    return [r"\begin{table*}[t]", r"\centering", f"\\begin{{tabular}}{{{align}}}", r"\toprule", *head, r"\midrule",
            *body, r"\bottomrule", r"\end{tabular}", f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}", r"\end{table*}"]  # fmt: skip


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name)


def latex_text(g: dict, by: str = "metric") -> str:
    """The tables of `tables` and the comparison table, each a booktabs `table*`."""
    out = [r"% generated by dlnet benchmark suite export; needs \usepackage{booktabs}"]
    if not g["done"]:
        return out[0] + "\n% no cell is finished yet\n"
    note = r"Mean $\pm$ standard deviation over the seeds; best bold, second best underlined."

    def add(columns, rows, caption, label):
        head = " & ".join(latex.esc(c) for c in columns) + r" \\"
        body = [" & ".join([latex.esc(r[0]), *r[1:]]) + r" \\" for r in rows]
        align = "l" + "c" * (len(columns) - 1)
        out.extend(["", *tex_table([head], align, body, caption, f"{slug(g['id'])}:{label}")])

    for i, t in enumerate(tables(g, by, "tex"), 1):
        add(["Method", *t["columns"]], t["rows"], f"{latex.esc(t['title'])}. {note}", str(i))
    own = latex.esc(g["methods"][0]["name"])
    tests = " ".join(_tests(g["val"])).replace("- ", " ").strip() or g["val"]["note"]
    add(["Method", "Rank (val)", "Rank (test)", "Wins", "Ties", "Losses", "Not judged"], _versus_rows(g),
        f"Mean rank over the cells, and wins, ties and losses of {own} against each method on validation (a win needs the "
        f"paired 95\\,\\% interval of the cell). {latex.esc(tests)}", "versus")  # fmt: skip
    return "\n".join(out) + "\n"


def check_text(res: dict) -> str:
    """What `check` found, for a person."""
    lines = [f"Suite {res['suite']}: {len(res['cells'])} cells, {res['trainings']} trainings"]
    for c in res["cells"]:
        n = (
            f" ({'/'.join(map(str, c['n']))} training/validation/test samples)"
            if c.get("n")
            else ""
        )
        lines.append(f"\n{c['cell']}{n}")
        lines += [f"  warning: {w}" for w in c.get("warnings", ())]
        if c["error"]:
            lines.append(f"  ERROR: {c['error']}")
        for t in c["nets"]:
            if t["error"]:
                lines.append(f"  ERROR: {t['error']}")
                continue
            lines.append(f"  {t['name']:<28} {1000 * t['step_s']:7.0f} ms/step x {t['steps']} steps + {t['eval_s']:.1f} s validation = "
                         f"{t['epoch_s']:.1f} s/epoch; {t['trainings']} trainings: {duration(t['seconds'])}")  # fmt: skip
            lines += [f"    warning: {w}" for w in t["warnings"]]
    lines.append(f"\nEstimated time, one training after the other on this computer: {duration(res['seconds'])} (from a few steps "
                 "of each network; the classical references and the start of each cell come on top)")  # fmt: skip
    if res["problems"]:
        lines.append(f"{len(res['problems'])} problem(s) to fix before `suite run`; the cells without one would still run")  # fmt: skip
    else:
        lines.append("No problem found; nothing was trained")
    return "\n".join(lines)


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h"
