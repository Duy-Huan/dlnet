"""Result-explaining tools: paper cards, compare packages, explain a rank. Mixin of `mcp_tools.Service`."""

from __future__ import annotations

import json
from pathlib import Path

from . import paired, service
from .mcp_util import _pm
from .service import ServiceError

ONCE = ("the samples agree on the order, but one of the two was trained only once, so another training may change it: "
        "repeat the design with --seeds 3 or a larger --budget")  # fmt: skip
SPREAD = "the samples agree on the order, but the gap is not larger than the spread between the trainings"
BETWEEN = "a design ranked between the two cannot be told apart from its neighbours"
FEW = "they can be compared on {n} independent {unit} only, and {need} are needed"


def _apart(upper: dict, lower: dict, res: dict | None) -> dict:
    """How two rows of a leaderboard compare by the rule of their groups (`search.told_apart`): the gap, the noise
    it was held against, and why they share a group although the samples (`res`) agree on an order or are too few
    for one."""
    # `val_adjusted`: the score behind the order when the models ran on different splits
    a, b = (r.get("val_adjusted", r["val_mean"]) for r in (upper, lower))
    gap, once = round(abs(a - b), 5), min(upper.get("n_runs", 1), lower.get("n_runs", 1)) < 2
    key = "val_noise" if res is None or once else "val_std"
    noise = max(upper.get(key) or 0, lower.get(key) or 0)
    same, why = upper.get("group") == lower.get("group"), None
    side = paired.side(res)
    if same and side in ("better", "worse"):
        why = ONCE if once else SPREAD if gap <= noise else BETWEEN
    elif same and res and side == "too few units":
        n = res["units"]
        why = FEW.format(n=n, unit=paired.plural(res["unit"], n), need=paired.MIN_UNITS)
    return {"gap": gap, "noise": noise, "same_group": same, "why": why}


def _explain_neighbours(row: dict, rows: list, facts: dict, st: list) -> None:
    """The ranks directly above and below: the gap, the noise and whether they share a group. Also every row
    against the first one, for the page of the run."""
    rk, top = row["rank"], rows[0]
    facts["against_top1"] = [{"rank": r["rank"], "name": r["name"], **_apart(top, r, r.get("vs_top1"))}
                             for r in rows[1:]]  # fmt: skip
    for other in rows:
        if abs(other["rank"] - rk) != 1:
            continue
        rel = "above" if other["rank"] < rk else "below"
        lower, upper = (row, other) if other["rank"] < rk else (other, row)
        res = lower.get(
            "vs_above"
        )  # the lower-ranked one minus the one above it, on the same samples
        gap, noise, same, why = _apart(upper, lower, res).values()
        facts[f"{rel}_neighbour"] = {"name": other["name"], "val_mean": other["val_mean"], "gap": gap,
                                     "noise": noise, "same_group": same, "paired": res}  # fmt: skip
        if res:
            st.append(
                f"{other['name']} ({rel}) has validation {other['val_mean']}: a gap of {gap}. On the same "
                f"validation samples {lower['name']} minus the one above it is {paired.words(res)}; "
                + (f"same indistinguishable group ({why or 'the order between them is not significant'})." if same
                   else "a different group (the scores can be told apart).")
            )  # fmt: skip
            continue
        st.append(
            f"{other['name']} ({rel}) has validation {other['val_mean']}: a gap of {gap} against a noise of "
            f"{noise}; "
            + (
                "same indistinguishable group (the order between them is not significant)."
                if same
                else "a different group (the difference is larger than the noise)."
            )
        )


def _explain_costs(row: dict, rows: list, facts: dict, st: list) -> None:
    """Where the package sits among the Top-K by parameters and FLOPs (1 = smallest)."""
    for key, label in (("params", "parameters"), ("flops", "FLOPs")):
        vals = sorted(r[key] for r in rows if r.get(key) is not None)
        if row.get(key) is not None and vals:
            pos = vals.index(row[key]) + 1
            facts[f"{key}_order"] = f"{pos} of {len(vals)} (1 = smallest)"
            st.append(f"{label}: {row[key]:,}, the {pos}. smallest of {len(vals)}.")


def _explain_objective_and_verdict(row: dict, rk: int, b: dict, facts: dict, st: list) -> None:
    """The run objective, then the verdict (rank 1) or the best reference (other ranks)."""
    ob = b.get("objective") or {}
    if ob.get("objective"):
        front = [r.get("family") for r in ob.get("pareto_front", [])]
        facts["objective"] = ob["objective"]
        st.append(
            f"The run's objective was {ob['objective']}; Pareto front (validation, parameters): {front}."
        )
    if rk == 1 and b.get("verdict"):
        v = b["verdict"]
        facts["verdict"] = v
        st.append(("It beats" if v.get("beats_reference") else "It does NOT significantly beat")
                  + f" the best reference ({v.get('best_reference')}): validation margin {v.get('val_margin')} "
                  f"vs noise {v.get('val_noise')}, test margin {v.get('test_margin')} vs noise {v.get('test_noise')}.")  # fmt: skip
        st += [f"On the same samples: {x}." for x in paired.verdict_lines(v)]
    elif b.get("reference"):
        ref = max(b["reference"], key=lambda r: r.get("val", float("-inf")))
        st.append(f"Best reference {ref['name']}: validation {ref['val']} (this package: {row.get('val_mean')}). "
                  "The verdict is computed for rank 1 only.")  # fmt: skip


class ExploreTools:
    """Tools that explain results: paper cards, compare packages, explain a rank."""

    def tool_paper(self, a, progress, cancelled):
        if a["action"] not in ("check", "build"):
            raise ServiceError("action: check or build", error_id="E-ARGS-INVALID")
        if not isinstance(a["cards"], list) or not a["cards"]:
            raise ServiceError("cards: a non-empty list of card files", error_id="E-ARGS-INVALID")
        cards = []
        for c in a["cards"]:
            full = self.ws.path(c, must_exist=True)
            if self.ws.private(full):  # the job's output is returned to the client (BUG-276)
                raise ServiceError(
                    f"{self.ws.rel(full)} is private (it holds the server's token)",
                    error_id="E-PATH-REFUSED",
                )
            cards.append(str(full))
        argv = [*service.python(), "paper", a["action"], *cards]
        out = None
        if a["action"] == "build":
            out = self.ws.run_dir(a.get("name"), "papers")
            argv += ["--out", str(out)]
        try:
            job = self.jobs.submit("paper", argv, out=out, title=f"paper {a['action']}")
        except BaseException:
            self.ws.release_run(out)
            raise
        return self._wait(job, a, progress, cancelled)

    def _entry(self, pkg: Path) -> tuple[dict, dict, Path]:
        """(leaderboard row of a package, leaderboard.json of its run, run folder)."""
        run = pkg.parent
        f = run / "leaderboard.json"
        if not f.exists():
            raise ServiceError(f"{self.ws.rel(pkg)} is not in a finished design run (no leaderboard.json "
                               f"in {self.ws.rel(run)}): see dlnet_leaderboard", error_id="E-PACKAGE-INVALID")  # fmt: skip
        b = json.loads(f.read_text(encoding="utf-8"))
        row = next((r for r in b.get("top_k", []) if r.get("name") == pkg.name), None)
        if row is None:
            raise ServiceError(
                f"{self.ws.rel(pkg)} is not a Top-K package of {self.ws.rel(run)}",
                error_id="E-PACKAGE-INVALID",
            )
        return row, b, run

    def _flat(self, pkg: Path, row: dict, b: dict) -> dict:
        arch = {}
        if (pkg / "config.yaml").exists():
            arch = json.loads((pkg / "config.yaml").read_text(encoding="utf-8")).get("arch") or {}
        e = {"package": self.ws.rel(pkg), "rank": row.get("rank"), "family": arch.get("family"),
             "origin": row.get("origin"), "roles": row.get("roles"), "params": row.get("params"),
             "flops": row.get("flops"), "val_mean": row.get("val_mean"), "val_noise": row.get("val_noise"),
             "noise_source": row.get("noise_source"), "n_splits": row.get("n_splits"),
             "test": row.get("test"), "test_std": row.get("test_std"), "epochs": row.get("epochs"),
             "n_runs": row.get("n_runs"), "group": row.get("group"), "trained": (pkg / "model.pt").exists()}  # fmt: skip
        if row.get("rank") == 1:
            e["verdict"] = b.get("verdict")
        return e

    def tool_novelty(self, a, progress, cancelled):
        """Is this design known already: `novelty.check_target` on a package or a run folder."""
        from . import novelty

        ws = self.ws
        target = ws.path(a["target"], must_exist=True)
        extra = {
            k: str(ws.path(a[k], must_exist=True)) for k in ("meta_store", "papers") if a.get(k)
        }
        top = int(a.get("top", novelty.TOP))
        if not 1 <= top <= 20:
            raise ServiceError("top: between 1 and 20", error_id="E-ARGS-INVALID")
        try:
            res = novelty.check_target(ws.root, target, rank=a.get("rank"), top=top, **extra)
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise ServiceError(f"novelty: {e}", error_id="E-PACKAGE-INVALID") from e
        (
            res.pop("_seconds"),
            res.pop("_rebuilt"),
        )  # how long the index took is not part of the answer
        res["markdown"] = "\n".join(
            f"# {d['name']}\n\n{novelty.markdown(d['novelty'])}" for d in res["designs"]
        )
        return res

    def tool_compare(self, a, progress, cancelled):
        pkgs = [self._package(p) for p in a.get("packages") or []]
        run = None
        if a.get("run"):
            if pkgs:
                raise ServiceError("give `packages` or `run`, not both", error_id="E-ARGS-INVALID")
            folder = self._run_folder(a["run"])
            board = self._board(folder)
            pkgs = [self.ws.path(r["package"]) for r in board["top_k"] if r.get("package")]
            run = board["run"]
        if len(pkgs) < 2:
            raise ServiceError(
                "compare needs two or more packages (`packages`) or a `run` with a Top-K of two or more",
                error_id="E-ARGS-INVALID",
            )
        entries, metric = [], None
        for pkg in pkgs:
            row, b, _ = self._entry(pkg)
            metric = metric or b.get("metric")
            entries.append(self._flat(pkg, row, b))
        best = {}
        for key, hi in (("val_mean", True), ("params", False), ("flops", False)):
            vals = [(e[key], e["package"]) for e in entries if e.get(key) is not None]
            if vals:
                best[key] = (max if hi else min)(vals)[1]
        md = [
            "| package | family | params | MFLOPs | val (mean ± noise) | test | trained |",
            "|---|---|---|---|---|---|---|",
        ]
        for e in entries:
            t = e["test"]
            ts = ", ".join(f"{k} {v}" for k, v in t.items()) if isinstance(t, dict) else "-"
            fl = "-" if e["flops"] is None else format(e["flops"] / 1e6, ".1f")
            md.append(f"| {e['package']} | {e['family']} | {'-' if e['params'] is None else format(e['params'], ',')} | {fl} | {_pm(e['val_mean'], e['val_noise'], e['n_runs'], e.get('noise_source'))} "
                      f"| {ts} | {'yes' if e['trained'] else 'no'} |")  # fmt: skip
        return {
            "run": run,
            "metric": metric,
            "entries": entries,
            "best": best,
            "markdown": "\n".join(md),
        }

    def tool_explain(self, a, progress, cancelled):
        pkg = self._package(a["package"])
        row, b, run = self._entry(pkg)
        rows = b.get("top_k", [])
        rk, metric = row["rank"], b.get("metric")
        facts = {"rank": rk, "of": len(rows), "val_mean": row.get("val_mean"), "val_noise": row.get("val_noise"),
                 "noise_source": row.get("noise_source"), "n_splits": row.get("n_splits"),
                 "test_std": row.get("test_std"), "n_runs": row.get("n_runs"), "epochs": row.get("epochs"), "group": row.get("group"),
                 "roles": row.get("roles"), "params": row.get("params"), "flops": row.get("flops"),
                 "test": row.get("test"), "origin": row.get("origin")}  # fmt: skip
        st = [
            (
                f"{pkg.name} is rank {rk} of {len(rows)} in {self.ws.rel(run)} "
                f"(metric {metric}, validation "
                f"{_pm(row.get('val_mean'), row.get('val_noise'), row.get('n_runs'), row.get('noise_source'))} "
                f"over {row.get('n_runs')} run(s), {row.get('epochs')} epochs)."
            )
        ]
        if row.get("roles"):
            st.append(f"Roles it holds: {', '.join(row['roles'])}.")
        _explain_neighbours(row, rows, facts, st)
        if rk > 1 and rows[0].get("epochs") != row.get("epochs"):
            st.append(f"It was ranked at {row.get('epochs')} epochs; rank 1 at {rows[0].get('epochs')} "
                      "(models are ranked within the same epochs, more epochs first).")  # fmt: skip
        _explain_costs(row, rows, facts, st)
        _explain_objective_and_verdict(row, rk, b, facts, st)
        for w in b.get("warnings") or []:
            st.append(f"Run warning: {w}")
        return {
            "package": self.ws.rel(pkg),
            "run": self.ws.rel(run),
            "rank": rk,
            "facts": facts,
            "statements": st,
        }
