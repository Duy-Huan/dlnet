"""The table, its caption and the figure of the page Results > Paper: one selection of a suite or a benchmark.

`select` fills in what the user did not choose, `table` makes the one table that the page shows, `latex` and
`csv_text` write exactly that table, and `figure` draws the differences of your network to every method over
the scenes. Marks and digits are those of `dlnet benchmark suite export` (`benchmark_suite_view.places`)."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from . import benchmark, benchmark_suite, claims, jsonsafe, latex
from . import benchmark_suite_baselines as baselines
from . import benchmark_suite_source as source
from . import benchmark_suite_stats as suite_stats
from . import benchmark_suite_view as view
from .benchmark_suite_spec import bad, option_parser
from .toolbox.plot import core as plot_core
from .toolbox.plot.scenes import scene_differences
from .trials import _read

SHOW = {"val": "Validation", "test": "Test"}
SMALL, TINY, WIDE = (
    3,
    4,
    6,
)  # more columns of scores need a small font, a tiny one, or blocks of rows on a page


# ------------------------------------------------------------------ one benchmark as a suite of one cell


def _references(bench, state: dict, primary: str) -> dict:
    """`{name: {va, te}}`: every metric of the classical references, from the run the benchmark compares with
    when it still holds the very scores of the benchmark, else the score that decides."""
    names = (
        {"score", primary} if primary in suite_stats.METRICS else {"score"}
    )  # the score that decides is this metric
    out = {n["name"]: {"va": dict.fromkeys(names, n["val"]), "te": dict.fromkeys(names, n["test"])}
           for n in state["nets"] if n["kind"] == "reference" and n["val"] is not None}  # fmt: skip
    runs = {Path(n["source"]).parent.as_posix() for n in state["nets"] if n["kind"] == "baseline"}
    for run in sorted(runs):
        for r in _read(bench.ws.root / run / "reference" / "results.json") or []:
            kept = out.get(r["name"])
            if kept and kept["te"]["score"] is not None and (r.get("te") or {}).get("score") == kept["te"]["score"]:  # fmt: skip
                out[r["name"]] = {"va": r["va"], "te": r["te"]}
    return out


def _finished(bench, name: str) -> dict:
    """The benchmark with its analysis: that of `benchmark.json`, written when it ended (its intervals take
    seconds to compute), else computed now."""
    folder = bench.path(name)
    state, kept = _read(folder / "state.json"), _read(folder / "benchmark.json") or {}
    if state["status"] == kept.get("status") == "done":
        return {**state, "analysis": kept["analysis"]}
    return bench.get(name)


def _baselines(bench, state: dict) -> list[dict]:
    """Name, source and difference of the baselines; those of a cell of a suite are in the suite."""
    where = Path(state["reference"]["package"]).parts
    suite = (
        _read(bench.dir / where[1] / benchmark_suite.STATE) if where[0] == benchmark.DIR else None
    )
    known = {b["name"]: b for b in suite["spec"]["baselines"]} if suite else {}
    return [known.get(n["name"]) or {"name": n["name"], "source": baselines.OWN, "note": ""}
            for n in state["nets"] if n["kind"] == "baseline"]  # fmt: skip


def of_benchmark(bench, name: str) -> dict:
    """A benchmark in the form of `Suites.get`: one scene, one condition without a name."""
    g = _finished(bench, name)
    config = _read(bench.dir / name / "nets" / "original" / "config.yaml") or {}
    recipe = g["env"].get("data_recipe") or {}
    protocol = recipe.get("conditions") or recipe.get("protocol")
    scene = Path(g["data"]).stem
    done = g["status"] == "done"
    primary = config.get("primary_metric") or "score"
    result = {
        "benchmark": name, "methods": benchmark_suite.methods_of(bench, g, _references(bench, g, primary)),
        "env": {k: v for k, v in g["env"].items() if k != "data_recipe"}, "device": benchmark_suite.device_of(bench, g),
        "data_sha256": g["data_sha256"],
        "about": {"primary": primary, "warnings": [],
                  "protocol": protocol if isinstance(protocol, list) else []},
    }  # fmt: skip
    cells = [{"cell": scene, "scene": scene, "condition": "", "status": g["status"], "error": g["error"],
              "benchmark": name, "result": result if done else None}]  # fmt: skip
    spec = {
        "name": name, "plugin": g["plugin"], "scenes": [{"name": scene, "file": g["data"], "options": {}}],
        "conditions": {"": {k: v for k, v in recipe.items() if k in ("scale", "degradation")}},
        "models": [n["name"] for n in g["nets"] if n["kind"] == "yours"],
        "baselines": _baselines(bench, g),
        "epochs": g["epochs"], "seeds": len(g["seeds"]), "lr": g["grid"] if g["tune"] else "recipe",
    }  # fmt: skip
    return {"id": name, "created": g["created"], "spec": spec, "cells": cells, "state": g,
            "today": source.of_benchmark_files(bench, g), **benchmark_suite.summary(cells)}  # fmt: skip


# ------------------------------------------------------------------ the selection


def choices(g: dict) -> dict:
    """What can be chosen: metrics, conditions and methods, in the order of the suite."""
    primary = view._primary(g)
    known = view._metrics(g) or ["score"]
    metrics = sorted(known, key=lambda k: k != primary)  # stable: the one that decides first
    return {"metrics": metrics, "conditions": list(g["spec"]["conditions"]), "parts": list(SHOW),
            "methods": [m["name"] for m in g["methods"]]}  # fmt: skip


def _picked(asked: list[str] | None, known: list[str], what: str) -> list[str]:
    if not asked:
        return known
    for x in asked:
        if x not in known:
            raise bad(f"no {what} {x!r} in this table. It has: {', '.join(known)}")
    return list(dict.fromkeys(asked))


def select(g: dict, metrics=None, conditions=None, part: str | None = None, methods=None) -> dict:
    """The selection of a table: test, the metric that decides, every condition and every method unless asked
    otherwise. Methods keep the order they are given in, the rest the order of the suite."""
    known = choices(g)
    if part not in (None, *SHOW):
        raise bad(f"part {part!r}: test or val")
    metrics = _picked(metrics or known["metrics"][:1], known["metrics"], "metric")
    asked = _picked(conditions, known["conditions"], "condition")
    return {
        "part": part or "test", "methods": _picked(methods, known["methods"], "method"),
        "metrics": [k for k in known["metrics"] if k in metrics],
        "conditions": [c for c in known["conditions"] if c in asked],
    }  # fmt: skip


# ------------------------------------------------------------------ the table


def _blocks(g: dict, sel: dict) -> tuple[tuple[str, ...], list[list[dict]]]:
    """`(what a block has in common, its columns)`. With several scenes a column is a scene and every condition and
    metric is a block of rows below the last one: ten columns side by side do not fit on a page. With one
    scene the conditions and metrics are the columns, as long as they fit."""
    cells = sorted((c for c in g["cells"] if c["condition"] in sel["conditions"]),
                   key=lambda c: sel["conditions"].index(c["condition"]))  # fmt: skip
    columns = [{"cell": c, "condition": c["condition"], "scene": c["scene"], "metric": k}
               for c in cells for k in sel["metrics"]]  # fmt: skip
    shared: tuple[str, ...] = ("condition",) if len(columns) > WIDE else ()
    if len({c["scene"] for c in columns}) > 1:
        shared = ("condition", "metric")
    blocks: dict[tuple, list[dict]] = {}
    for c in sorted(
        columns,
        key=lambda c: (
            (sel["conditions"].index(c["condition"]), sel["metrics"].index(c["metric"]))
            if shared
            else 0
        ),
    ):
        blocks.setdefault(tuple(c[k] for k in shared), []).append(c)
    return shared, list(blocks.values())


def _metric_label(key: str, arrow: tuple[str, str]) -> str:
    name, _, up, _ = view.metric_info(key)
    return f"{name} {arrow[0] if up else arrow[1]}"


def _heads(columns: list[dict], arrows: tuple[str, str]) -> list[list[tuple[str, int]]]:
    """The lines of the heading as `(text, number of columns)`: what is the same for all columns is left to
    the title of the block and the caption; the scene is there when nothing else is."""
    levels = [k for k in ("condition", "scene", "metric") if len({c[k] for c in columns}) > 1] or [
        "scene"
    ]
    out = []
    for depth, level in enumerate(levels):
        line: list[tuple[str, int]] = []
        last = None
        for c in columns:
            path = tuple(c[k] for k in levels[: depth + 1])
            text = _metric_label(c["metric"], arrows) if level == "metric" else c[level]
            line = [*line[:-1], (text, line[-1][1] + 1)] if path == last else [*line, (text, 1)]
            last = path
        out.append(line)
    return out


def table(g: dict, sel: dict, pm: str = "±", arrows: tuple[str, str] = ("↑", "↓")) -> dict:
    """`{heads, blocks, hidden}`. A block is `{title, rows}`, a row `{name, kind, cells: [{text, place}]}`, place 0
    the best and 1 the second best of the methods shown; `hidden`: the methods left out that would have been
    one of the two somewhere."""
    kinds = {m["name"]: m["kind"] for m in g["methods"]}
    rest = [n for n in kinds if n not in sel["methods"]]
    hidden: set[str] = set()
    shared, blocks = _blocks(g, sel)
    out = []
    for columns in blocks:
        rows: list[dict] = [{"name": n, "kind": kinds[n], "cells": []} for n in sel["methods"]]
        for c in columns:
            score = {n: view._score(c["cell"], n, sel["part"], c["metric"]) for n in kinds}
            got = view.places([score[n] for n in sel["methods"]], c["metric"], pm)
            several = len({p for _, p in got if p is not None}) > 1
            for row, (text, place) in zip(rows, got, strict=True):
                row["cells"].append({"text": text, "place": place if several and place is not None and place < 2 else None})  # fmt: skip
            every = view.places(list(score.values()), c["metric"], pm)
            hidden |= {n for n, (_, p) in zip(score, every, strict=True) if n in rest and p is not None and p < 2}  # fmt: skip
        first = columns[0]
        title = [first["condition"]] if shared and len(sel["conditions"]) > 1 else []
        title += [_metric_label(first["metric"], arrows)] if "metric" in shared and len(sel["metrics"]) > 1 else []  # fmt: skip
        out.append({"title": ", ".join(title), "condition": first["condition"] if shared else "",
                    "metric": view.metric_info(first["metric"])[0] if "metric" in shared else "", "rows": rows})  # fmt: skip
    return {"heads": _heads(blocks[0], arrows), "blocks": out, "hidden": [n for n in rest if n in hidden]}  # fmt: skip


def _options(plugin: str, name: str, opts: dict) -> str:
    """`x4 (scale 4, degrade bicubic)`; the scale is said also when the suite left it at its default."""
    if plugin == "hsi_sr" and "scale" not in opts:
        opts = {"scale": option_parser(plugin).get_default("scale"), **opts}
    said = ", ".join(k.replace("_", " ") + ("" if v is True else f" {v}") for k, v in opts.items() if v is not False)  # fmt: skip
    return f"{name} ({said})" if name and said else name or said


def caption(g: dict, sel: dict) -> str:
    """What is shown, how it was trained and what the marks mean."""
    spec = g["spec"]
    what = []
    for k in sel["metrics"]:
        name, unit, up, _ = view.metric_info(k)
        what.append(
            f"{name} ({unit + ', ' if unit else ''}{'higher' if up else 'lower'} is better)"
        )
    scenes = list(dict.fromkeys(c["scene"] for c in g["cells"]))
    conditions = [_options(spec["plugin"], c, spec["conditions"][c]) for c in sel["conditions"]]
    conditions = [c for c in conditions if c]
    chosen = (
        "The epoch"
        if spec["lr"] == "recipe" or len(spec["lr"]) < 2
        else "The epoch and the learning rate"
    )
    were = "was" if chosen == "The epoch" else "were"
    honest = (f"{chosen} {were} chosen on validation; test took no part." if sel["part"] == "test"
              else f"{chosen} {were} chosen on these validation scores, so they are a little optimistic.")  # fmt: skip
    out = [f"{SHOW[sel['part']]} scores on {', '.join(scenes)}: {', '.join(what)}."]
    if conditions:
        out.append(f"Condition{'s' if len(conditions) > 1 else ''}: {'; '.join(conditions)}.")
    out.append(f"One network per scene and condition, {spec['epochs']} epochs, mean ± standard deviation over "
               f"{spec['seeds']} seeds; a classical method has one result.")  # fmt: skip
    return " ".join(
        [*out, honest, "Bold: the best of the methods shown; underlined: the second best."]
    )


def _tex(text: str) -> str:
    """Escaped, with the arrow and the ± as mathematics."""
    text = latex.esc(text)
    for char, command in (("±", r"$\pm$"), ("↑", r"$\uparrow$"), ("↓", r"$\downarrow$")):
        text = text.replace(char, command)
    return text


def _tex_head(heads: list[list[tuple[str, int]]]) -> list[str]:
    out = []
    for i, line in enumerate(heads):
        last, at = i == len(heads) - 1, 2
        cells, rules = ["Method" if last else ""], ""
        for text, span in line:
            cells.append(
                _tex(text) if span == 1 else f"\\multicolumn{{{span}}}{{c}}{{{_tex(text)}}}"
            )
            rules += f"\\cmidrule(lr){{{at}-{at + span - 1}}}"
            at += span
        out += [" & ".join(cells) + r" \\", *([] if last else [rules])]
    return out


def latex_text(g: dict, sel: dict) -> str:
    """The table for a paper: needs booktabs and nothing else."""
    t = table(g, sel)
    width = len(t["blocks"][0]["rows"][0]["cells"])
    body: list[str] = []
    for i, block in enumerate(t["blocks"]):
        body += [r"\midrule"] if i else []
        body += [f"\\multicolumn{{{width + 1}}}{{l}}{{\\textit{{{_tex(block['title'])}}}}} \\\\"] if block["title"] else []  # fmt: skip
        for row in block["rows"]:
            cells = ["--" if c["text"] is None else _tex(c["text"]) if c["place"] is None
                     else view.MARKS["tex"][c["place"]].format(_tex(c["text"])) for c in row["cells"]]  # fmt: skip
            body.append(" & ".join([_tex(row["name"]), *cells]) + r" \\")
    lines = view.tex_table(_tex_head(t["heads"]), "l" + "c" * width, body, _tex(caption(g, sel)), f"{view.slug(g['id'])}:paper")  # fmt: skip
    if width > SMALL:
        lines[2:2] = (
            [r"\scriptsize", r"\setlength{\tabcolsep}{3pt}"] if width > TINY else [r"\footnotesize"]
        )
    note = [r"% generated by dlnet (Results > Paper); needs \usepackage{booktabs}"]
    if t["hidden"]:
        note.append(f"% left out, and among the two best somewhere: {', '.join(t['hidden'])}")
    return "\n".join([*note, *lines]) + "\n"


def csv_text(g: dict, sel: dict) -> str:
    """The same table for a spreadsheet: the mean and the standard deviation in columns of their own."""
    t = table(g, sel)
    names = [""] * len(t["blocks"][0]["rows"][0]["cells"])
    for line in t["heads"]:
        wide = [text for text, span in line for _ in range(span)]
        names = [f"{a}, {b}" if a else b for a, b in zip(names, wide, strict=True)]
    names = [n.replace(" ↑", "").replace(" ↓", "") for n in names]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["condition", "metric", "method", *(x for n in names for x in (n, f"{n} sd"))])
    for block in t["blocks"]:
        for row in block["rows"]:
            pairs = [((c["text"] or "").split(" ± ") + [""])[:2] for c in row["cells"]]
            w.writerow([block["condition"], block["metric"], row["name"], *(x for p in pairs for x in p)])  # fmt: skip
    return buf.getvalue()


# ------------------------------------------------------------------ the figure


def _drawn(g: dict, sel: dict) -> list[str]:
    """The methods of the figure: those of the table without yours, and of the classical ones only the best (the
    others are so far behind that they would set the scale)."""
    kinds = {m["name"]: m["kind"] for m in g["methods"]}
    best = claims.best_classical(g)
    return [
        n
        for n in sel["methods"]
        if n != g["methods"][0]["name"] and (kinds[n] != "reference" or n == best)
    ]


def figure(g: dict, sel: dict) -> plot_core.Figure | None:
    """Your first network minus every method, one mark per scene and condition; None without a pair of scores."""
    metric, own = sel["metrics"][0], g["methods"][0]["name"]
    primary = metric in (view._primary(g), "score")
    rows = []
    for name in _drawn(g, sel):
        marks: list[dict] = []
        by_scene: dict[str, list[float]] = {}
        for c in g["cells"]:
            if c["condition"] not in sel["conditions"]:
                continue
            mine, other = (view._score(c, n, sel["part"], metric) for n in (own, name))
            if not mine or not other:
                continue
            diff = mine["mean"] - other["mean"]
            by_scene.setdefault(c["scene"], []).append(diff)
            marks.append({"scene": c["scene"], "condition": c["condition"], "diff": diff,
                          **(_judged(c, name, sel["part"]) if primary else {"sure": None})})  # fmt: skip
        whole = [sum(d) / len(d) for d in by_scene.values() if len(d) == len(sel["conditions"])]
        if marks:
            rows.append(
                {"name": name, "marks": marks, **(suite_stats.interval(whole) if whole else {})}
            )
    if not rows:
        return None
    name, unit, up, digits = view.metric_info(metric)
    return scene_differences(rows, own=own, metric=name, unit=unit, higher_is_better=up, digits=digits,
                             part=SHOW[sel["part"]].lower(), needed=suite_stats.MIN_SCENES)  # fmt: skip


def _judged(cell: dict, name: str, part: str) -> dict:
    """The 95 % paired interval over the samples of a cell, `sure`: 0 is outside of it. `sure` is None with too few
    samples or without a record."""
    versus = next(m["versus"] for m in cell["result"]["methods"] if m["name"] == name)
    res = (versus or {}).get(part)
    if not res or res["low"] is None or not res.get("reliable", True):
        return {"sure": None}
    return {"sure": res["low"] > 0 or res["high"] < 0, "low": res["low"], "high": res["high"]}


# ------------------------------------------------------------------ the page


def _repeat(folder: Path, g: dict) -> dict:
    """The file, the commands and what the numbers were made with."""
    made = [c for c in g["cells"] if c["result"]]
    used = [{"cell": c["cell"], "data": ", ".join(f"{k} {v}" for k, v in (c["result"].get("data_sha256") or {}).items()),
             "versions": ", ".join(f"{k} {v}" for k, v in (c["result"].get("env") or {}).items()),
             "device": c["result"].get("device")} for c in made]  # fmt: skip
    if "state" in g:
        return {"file": None, "name": None, "made": used,
                "commands": source.benchmark_commands(g["state"], folder.parents[1])}  # fmt: skip
    kept = next(folder.glob("given.*"))
    return {"file": kept.read_text(encoding="utf-8"), "name": f"{g['id']}{kept.suffix}", "made": used,
            "commands": source.suite_commands(g["id"], kept.suffix)}  # fmt: skip


def page(folder: Path, g: dict, sel: dict) -> dict:
    """Everything the page shows of one selection. `folder`: that of the suite or the benchmark."""
    out = {"id": g["id"], "suite": "state" not in g, "done": g["done"], "total": g["total"],
           "claims": claims.findings(g), "cells": [{k: c[k] for k in ("cell", "benchmark")} for c in g["cells"] if c["result"]],
           "repeat": _repeat(folder, g), "choices": None, "table": None, "figure": None}  # fmt: skip
    if g["done"]:
        fig = figure(g, sel)
        out |= {"choices": choices(g), "selected": sel, "table": table(g, sel), "caption": caption(g, sel),
                "latex": latex_text(g, sel), "csv": csv_text(g, sel),
                "names": {k: view.metric_info(k)[0] for k in choices(g)["metrics"]},
                "figure": fig and {"svg": fig.svg, "caption": fig.caption}}  # fmt: skip
    return jsonsafe.clean(out)
