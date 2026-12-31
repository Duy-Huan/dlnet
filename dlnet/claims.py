"""What a reviewer will ask before a claim is written (`dlnet benchmark suite show`, `export`, and the page
Results > Paper).

`findings(g)` reads the result of a suite (`benchmark_suite.Suites.get`) and nothing else, and returns one
finding per question: `{id, state, text, numbers, next}`.

    ok        the files answer the question
    open      something is missing, or the claim has to name a limit
    against   the numbers speak against the claim

Fixed rules, no judgement of the idea and no words for the paper. The limits (seeds, scenes, samples) are
those of the statistics that use them, read from there. Validation decides, as everywhere in DLNet; test is
only asked whether it agrees.
"""

from __future__ import annotations

import re

from .benchmark_suite_baselines import OWN
from .benchmark_suite_stats import METRICS, MIN_SCENES, best_places
from .exp.verdict import MIN_SEEDS
from .paired import MIN_UNITS

TITLE = "Before you write the claim"
STATES = ("against", "open", "ok")  # the order they are shown in
FEW = "too few independent samples"
REGION = re.compile(r"^Split: fixed regions .*?: test (\d+(?:,\d+)*)")
LEAKS = ("spatial leakage", "were split at random")  # in the warnings of the plugins


def _finding(ident: str, state: str, text: str, next_step: str = "", /, **numbers) -> dict:
    return {"id": ident, "state": state, "text": text, "numbers": numbers,
            "next": "" if state == "ok" else next_step}  # fmt: skip


def _names(names) -> str:
    return ", ".join(names)


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def _methods(g: dict) -> list[tuple[dict, dict]]:
    """`(cell, method)` of every method of every cell that has a result."""
    return [(c, m) for c in g["cells"] if c["result"] for m in c["result"]["methods"]]


def _trained(g: dict) -> list[tuple[dict, dict]]:
    return [(c, m) for c, m in _methods(g) if m["kind"] != "reference"]


# ------------------------------------------------------------------ is everything there


def _cells(g: dict) -> dict:
    late = [f"{c['cell']} ({c['status']})" for c in g["cells"] if c["status"] != "done"]
    if not late:
        return _finding("cells", "ok", f"Every cell is finished ({g['total']} of {g['total']}).",
                        done=g["total"], total=g["total"])  # fmt: skip
    done = g["total"] - len(late)
    return _finding("cells", "open", f"{done} of {g['total']} cells are finished. Not finished: {_names(late)}.",
                    "Run the same command again: it goes on where it stopped.", done=done, total=g["total"])  # fmt: skip


def _seeds(g: dict) -> dict:
    count = {(c["cell"], m["name"]): len(m["seeds"]) for c, m in _trained(g)}
    low, high = min(count.values()), max(count.values())
    if low < MIN_SEEDS:
        few = sorted({name for (_, name), n in count.items() if n < MIN_SEEDS})
        text = f"{_names(few)}: {low} finished seed(s) in at least one cell; a verdict needs {MIN_SEEDS}."
    elif low < high:
        few = sorted({name for (_, name), n in count.items() if n < high})
        text = (
            f"Not the same number of seeds for all: {_names(few)} with {low}, others with {high}."
        )
    else:
        return _finding("seeds", "ok", f"Every network has {high} seeds in every cell.", least=low, most=high)  # fmt: skip
    return _finding("seeds", "open", text, f"Set `seeds: {max(high, MIN_SEEDS)}` or more, and run again until no training is missing.",
                    least=low, most=high)  # fmt: skip


def _effort(g: dict) -> dict:
    """The same epochs and the same learning-rate search for yours and the baselines."""
    spec = g["spec"]
    how: dict[str, set] = {"yours": set(), "baseline": set()}
    for _, m in _trained(g):
        how[m["kind"]].add((m.get("lr_how") or "").partition(" ")[0] == "searched")
    epochs, rates = spec["epochs"], [] if spec["lr"] == "recipe" else spec["lr"]
    numbers = {"epochs": epochs, "rates": rates}
    if how["baseline"] and how["yours"] != how["baseline"]:
        one, other = ("yours", "the baselines") if how["yours"] == {True} else ("the baselines", "yours")  # fmt: skip
        return _finding("effort", "open", f"The learning rate of {one} was searched, that of {other} was not.",
                        "Give every network the same search: leave the fixed rate out.", **numbers)  # fmt: skip
    search = (f"the learning rate of every network was searched in the same {_n(len(rates), 'rate')}" if len(rates) > 1
              else "no learning rate was searched, neither for yours nor for a baseline")  # fmt: skip
    return _finding("effort", "ok", f"The same effort for all: {epochs} epochs, and {search}.", **numbers)  # fmt: skip


def _edge(g: dict) -> dict | None:
    """A chosen rate at the end of the grid: a better one may lie outside."""
    rates = g["spec"]["lr"]
    if rates == "recipe" or len(rates) < 2:
        return None
    ends = {min(rates), max(rates)}
    hit = sorted({m["name"] for _, m in _trained(g) if m.get("lr") in ends})
    if not hit:
        return _finding("rates", "ok", "No network chose a learning rate at the end of the searched range.", networks=[])  # fmt: skip
    return _finding("rates", "open", f"{_names(hit)}: the chosen learning rate is the smallest or the largest one tried in at "
                    "least one cell, so a better one may lie outside.", "Add a rate on both sides of the range.", networks=hit)  # fmt: skip


# ------------------------------------------------------------------ is it enough for the claim


def _more(g: dict, what: str) -> str:
    """How to get more scenes or conditions: a single benchmark (`state`) has no suite file yet."""
    if "state" in g:
        return f"Make a suite of several {what}: `dlnet benchmark suite --template hsi-sr` prints a file to start from."
    return f"Add {what} to the suite file and run it again; what is trained stays."


def _scenes(g: dict) -> dict:
    """Enough scenes for a test at all, and for one that can show anything: yours better on every one of n scenes gives
    p = 2 / 2^n, and Holm multiplies it by the number of methods compared."""
    have, methods = len(g["val"]["scenes"]), max(len(g["common"]) - 1, 1)
    clear = next(n for n in range(MIN_SCENES, 64) if methods * 2.0 ** (1 - n) < 0.05)
    numbers = {"scenes": have, "needed": MIN_SCENES, "missing": max(MIN_SCENES - have, 0), "methods": methods, "clear": clear}  # fmt: skip
    if have >= clear:
        return _finding("scenes", "ok", f"{have} scenes have every score: enough for a test over the scenes against {_n(methods, 'method')}.", **numbers)  # fmt: skip
    if have >= MIN_SCENES:
        text = f"{have} scenes have every score. Compared with {_n(methods, 'method')}, no test can reach p < 0.05 there, even with yours better on every scene"  # fmt: skip
    else:
        text = (f"{_n(have, 'scene')} with every score; a test over scenes needs {MIN_SCENES}, so {numbers['missing']} more. Until then the "
                "numbers speak for these scenes only")  # fmt: skip
    if clear > MIN_SCENES:
        text += f"; from {clear} scenes on it can" if have >= MIN_SCENES else f". Against {_n(methods, 'method')} it can reach p < 0.05 from {clear} scenes on"  # fmt: skip
    return _finding("scenes", "open", text + ".", _more(g, "scenes") + " Fewer baselines, chosen before the training, need fewer scenes.", **numbers)  # fmt: skip


def _over_scenes(g: dict) -> list[dict]:
    """The signed-rank tests of the suite, when there are enough scenes."""
    out = []
    for w in g["val"]["wilcoxon"]:
        numbers = {"p_holm": w["p_adj"], "plus": w["plus"], "minus": w["minus"], "scenes": w["n"]}
        what = f"Over {w['n']} scenes against {w['method']}: "
        p = f" (signed-rank test, Holm p = {w['p_adj']:.3g})"
        if w["p_adj"] >= 0.05:
            state, text = "open", f"no difference is shown{p}."
        elif w["plus"] > w["minus"]:
            state, text = "ok", f"yours is better{p}."
        else:
            state, text = "against", f"yours is worse{p}."
        out.append(_finding(f"over-scenes:{w['method']}", state, what + text,
                            "Claim it for single scenes only, or add scenes.", **numbers))  # fmt: skip
    return out


def _tally(v: dict) -> str:
    judged = v["wins"] + v["ties"] + v["losses"]
    return f"better in {v['wins']}, no clear difference in {v['ties']}, worse in {v['losses']} of {_n(judged, 'judged cell')}"  # fmt: skip


def _against_each(g: dict) -> list[dict]:
    """Wins, ties and losses against every method, by the rule of the suite; the best classical method on its own."""
    kinds = {m["name"]: m["kind"] for m in g["methods"]}
    best = best_classical(g)
    out = []
    if best is None:
        out.append(_finding("classical", "open", "No classical method is in the table, so nobody sees whether a network is needed.",
                            "Compare with one, for example interpolation or an SVM."))  # fmt: skip
    for name, v in sorted(g["versus"].items(), key=lambda kv: kv[0] != best):
        judged = v["wins"] + v["ties"] + v["losses"]
        numbers = {**{k: v[k] for k in ("wins", "ties", "losses", "not_judged")}, "judged": judged}
        ident, who, hint = f"versus:{name}", name, "Name the cells where yours is better, or leave the claim out."  # fmt: skip
        if name == best:
            ident, who = "classical", f"{name}, the best classical method"
            hint = "Where yours does not beat a method without training, there is no claim for a network."
        elif kinds[name] == "yours":
            who, hint = f"{name}, your other network", "Say which of your networks the claim is about."  # fmt: skip
        if not judged:
            state, text = "open", "no cell could be judged"
        elif v["wins"] == judged:
            state, text = "ok", _tally(v)
        elif name == best or v["losses"] >= max(v["wins"], 1):
            state, text = "against", _tally(v)
        else:
            state, text = "open", _tally(v)
        out.append(_finding(ident, state, f"Compared with {who}: {text}.", hint, **numbers))
    return out


def best_classical(g: dict) -> str | None:
    """The classical method with the best mean rank on validation; without ranks, the one yours wins least against."""
    names = [m["name"] for m in g["methods"] if m["kind"] == "reference"]
    rank = g["val"]["mean_rank"]
    return min(names, key=lambda n: (rank.get(n, 0.0), g["versus"][n]["wins"]), default=None)


def _judged(g: dict) -> dict:
    """The cells whose validation part has too few independent samples."""
    few = {}
    for c, m in _methods(g):
        if (m["versus"] or {}).get("why") == FEW:
            few[c["cell"]] = (m["versus"].get("val") or {}).get("units")
    if not few:
        return _finding("samples", "ok", f"Every cell has at least {MIN_UNITS} independent samples.", needed=MIN_UNITS, cells={})  # fmt: skip
    rows = _names(f"{cell} ({units})" for cell, units in few.items())
    return _finding("samples", "open", f"Too few independent samples to judge (at least {MIN_UNITS} are needed): {rows}. "
                    "These cells are not judged; they are not ties.",
                    "Give the scene larger validation and test parts, or leave it out of the claim.", needed=MIN_UNITS, cells=few)  # fmt: skip


def _test_agrees(g: dict) -> dict | None:
    """Of the wins on validation: does the test part say the same?"""
    wins = [(c, m) for c, m in _methods(g) if (m["versus"] or {}).get("outcome") == "win"]
    if not wins:
        return None
    turned, clear = [], 0
    for c, m in wins:
        test = m["versus"].get("test") or {}
        clear += (test.get("low") or 0) > 0
        if (test.get("diff") or 0) < 0:
            turned.append(f"{c['cell']} against {m['name']}")
    numbers = {"wins": len(wins), "clear_on_test": clear, "other_sign": len(turned)}
    text = (
        f"Of {_n(len(wins), 'win')} on validation, {clear} are as clear on test (interval above 0)"
    )
    if turned:
        return _finding("test", "against", f"{text}; the difference has the other sign in: {_names(turned)}.",
                        "Do not claim these cells.", **numbers)  # fmt: skip
    return _finding("test", "ok" if clear == len(wins) else "open", text + ".", "Claim only what test confirms.", **numbers)  # fmt: skip


def _order(g: dict) -> dict:
    """Does the order of the methods change with the condition?"""
    spread, own = g["val"]["spread"], g["methods"][0]["name"]
    conditions = list(dict.fromkeys(c["condition"] for c in g["cells"]))
    if len(conditions) < 2:
        return _finding("conditions", "open", "One condition only: another degradation, scale or split may give another order.",
                        _more(g, "conditions"), conditions=1)  # fmt: skip
    if own not in spread:
        return _finding("conditions", "open", "No scene has every score in every condition, so the orders cannot be compared.",
                        "Finish the missing trainings.", conditions=len(conditions))  # fmt: skip
    rank = {c: {m: s["by_condition"][c] for m, s in spread.items()} for c in conditions}
    best = {c: min(r, key=lambda m: r[m]) for c, r in rank.items()}
    ahead = {c: sorted(m for m in r if r[m] < r[own]) for c, r in rank.items()}
    if len(set(best.values())) == 1 and len({tuple(a) for a in ahead.values()}) == 1:
        return _finding("conditions", "ok", f"The same method is best in every condition ({best[conditions[0]]}), and the same ones are "
                        "ahead of yours.", best=best, ahead=ahead)  # fmt: skip
    rows = "; ".join(f"{c}: best {best[c]}, ahead of yours: {_names(ahead[c]) or 'none'}" for c in conditions)  # fmt: skip
    return _finding("conditions", "open", f"The order changes with the condition. {rows}.",
                    "Name the condition in the claim.", best=best, ahead=ahead)  # fmt: skip


def _metric_order(g: dict) -> dict | None:
    """The best method on test by every metric: an image can win in PSNR and lose in its spectra."""
    ranks: dict[str, dict[str, list[int]]] = {}
    for c in g["cells"]:
        whole = [m for m in (c["result"] or {"methods": []})["methods"] if m["complete"] and m["name"] in g["common"]]  # fmt: skip
        for k, (_, _, up, _) in METRICS.items():
            values = [(m["test"].get(k) or {}).get("mean") for m in whole]
            if values and None not in values:
                for m, place in zip(whole, best_places(values, up), strict=True):
                    ranks.setdefault(k, {}).setdefault(m["name"], []).append(place or 0)
    if len(ranks) < 2:
        return None
    mean = {k: {n: sum(p) / len(p) for n, p in r.items()} for k, r in ranks.items()}
    best = {METRICS[k][0]: min(r, key=lambda n: r[n]) for k, r in mean.items()}
    if len(set(best.values())) == 1:
        return _finding("metrics", "ok", f"Every metric has the same best method on test ({next(iter(best.values()))}).", best=best)  # fmt: skip
    rows = _names(f"{k}: {n}" for k, n in best.items())
    return _finding("metrics", "open", f"The best method on test depends on the metric. {rows}.",
                    "Show all metrics in the table, not only the one that suits.", best=best)  # fmt: skip


def _split(g: dict) -> list[dict]:
    """A split that leaks, and test regions that never moved."""
    out = []
    leaky = [c["cell"] for c in g["cells"] if c["result"]
             and any(word in w for w in c["result"]["about"].get("warnings") or () for word in LEAKS)]  # fmt: skip
    if leaky:
        out.append(_finding("split", "against", f"Training and test pixels are neighbours in: {_names(leaky)}. The scores are "
                            "optimistic, and a reviewer will say so.",
                            "Use fixed regions (`sr_split: region`) or `split: disjoint`.", cells=leaky))  # fmt: skip
    regions: dict[str, set[str]] = {}
    for c in g["cells"]:
        for line in c["result"]["about"].get("protocol") or () if c["result"] else ():
            if hit := REGION.match(line):
                regions.setdefault(c["scene"], set()).add(hit[1])
    if regions:
        fixed = [s for s, r in regions.items() if len(r) == 1]
        numbers = {"regions": {s: sorted(r) for s, r in regions.items()}}
        if fixed:
            out.append(_finding("place", "open", f"One test region only in {_names(fixed)}: the numbers hold for that part of the scene, "
                                "the same scene the network was trained on.",
                                "Add conditions with another `region_place` (0 to 3).", **numbers))  # fmt: skip
        else:
            out.append(_finding("place", "ok", "Every scene was tested in more than one region.", **numbers))  # fmt: skip
    return out


# ------------------------------------------------------------------ what the table is about


def _size(g: dict) -> dict | None:
    """A larger network than every baseline of its cell: is the gain the idea or the size?"""
    rows = []
    for c in g["cells"]:
        have = {m["name"]: m["params"] for d, m in _trained(g) if d is c and m.get("params")}
        own = have.pop(g["methods"][0]["name"], None)
        if own and have:
            big = max(have, key=lambda n: have[n])
            rows.append((own / have[big], c["cell"], own, big, have[big]))
    if not rows:
        return None
    ratio, cell, own, big, size = max(rows)
    numbers = {"cell": cell, "yours": own, "largest_baseline": size}
    text = f"yours has {own / 1e6:.2f} M parameters, the largest baseline ({big}) {size / 1e6:.2f} M ({cell})"
    if ratio <= 1:
        return _finding("size", "ok", f"Size does not explain a gain: {text}.", **numbers)
    return _finding("size", "open", f"Yours is the largest network: {text}. A gain may come from the size.",
                    "Add a baseline of the same size (`width`, `depth`), or a smaller version of yours.", **numbers)  # fmt: skip


def _papers(g: dict) -> dict | None:
    """The baselines are not those of their papers."""
    rows = g["spec"].get("baselines") or []
    if not rows:
        return None
    unknown = [b["name"] for b in rows if b["source"] == OWN]
    if len(unknown) == len(rows):
        return _finding("papers", "open", f"No baseline comes from a paper: {_names(unknown)} are networks of DLNet.",
                        "Add a published network that others compare with.", differs={}, no_paper=unknown)  # fmt: skip
    text = "The baselines were trained here with the recipe of DLNet, so their numbers are not those of their papers."
    changed = {b["name"]: b["note"] for b in rows if b.get("note")}
    if changed:
        text += f" They also differ from them: {_names(f'{n} ({note})' for n, note in changed.items())}."  # fmt: skip
    if unknown:
        text += f" No paper to cite: {_names(unknown)}."
    return _finding("papers", "open", text, "Say so in the paper.", differs=changed, no_paper=unknown)  # fmt: skip


# ------------------------------------------------------------------ the same files, programs and machine


def _changed(g: dict) -> dict | None:
    """The network and the scenes against the files of today (`g["today"]`: `{what: same | changed | missing}`)."""
    today = g.get("today")
    if today is None:
        return None
    new = [what for what, state in today.items() if state == "changed"]
    gone = [what for what, state in today.items() if state == "missing"]
    if new:
        return _finding("files", "open", f"Changed since the training: {_names(new)}. The table is about the old version.",
                        "Give the suite a new name and run it, or put the old file back.", changed=new, missing=gone)  # fmt: skip
    if gone:
        return _finding("files", "open", f"Cannot be read any more, so nobody can check that it is unchanged: {_names(gone)}.",
                        "Put the file back where it was.", changed=[], missing=gone)  # fmt: skip
    return _finding("files", "ok", "Your network and the data are the files that were trained on.", changed=[], missing=[])  # fmt: skip


def _made_with(g: dict) -> list[dict]:
    """One version of the programs and one device for all cells."""
    done = [c for c in g["cells"] if c["result"]]
    versions: dict[str, list[str]] = {}
    devices: dict[str, list[str]] = {}
    for c in done:
        env = c["result"].get("env") or {}
        if env:
            versions.setdefault(f"DLNet {env.get('dlnet')}, torch {env.get('torch')}", []).append(c["cell"])  # fmt: skip
        if c["result"].get("device"):
            devices.setdefault(c["result"]["device"], []).append(c["cell"])
    out = []
    for ident, what, got in (("versions", "versions", versions), ("devices", "devices", devices)):
        if len(got) == 1:
            out.append(_finding(ident, "ok", f"All cells were made with {next(iter(got))}.", **{what: got}))  # fmt: skip
        elif got:
            rows = "; ".join(f"{k}: {_names(v)}" for k, v in got.items())
            out.append(_finding(ident, "open", f"The cells were made with different {what}. {rows}.",
                                "Run the older cells again, or say it in the paper.", **{what: got}))  # fmt: skip
    return out


def findings(g: dict) -> list[dict]:
    """Every finding, what speaks against the claim first."""
    if not any(c["result"] for c in g["cells"]):
        return [_cells(g)]
    rows = [*_against_each(g), *_over_scenes(g), _test_agrees(g), _scenes(g), _judged(g), _order(g), _metric_order(g),
            *_split(g), _cells(g), _seeds(g), _effort(g), _edge(g), _size(g), _papers(g), _changed(g), *_made_with(g)]  # fmt: skip
    return sorted((r for r in rows if r), key=lambda r: STATES.index(r["state"]))  # stable


def lines(rows: list[dict]) -> list[str]:
    """The list as Markdown, for the terminal and `suite.md`."""
    count = {s: sum(r["state"] == s for r in rows) for s in STATES}
    head = (f"{count['against']} against the claim, {count['open']} open, {count['ok']} ok. A cell is one scene under one "
            "condition; validation decides.")  # fmt: skip
    return [head, ""] + [f"- {r['state'].upper()}: {r['text']}{' ' + r['next'] if r['next'] else ''}" for r in rows]  # fmt: skip
