"""`design --dse ...`: the glue between the pipeline (design_run.py, search.py) and dlnet/dse.py.

One `Explorer` per design run holds the flags, the predictor state (the results store of OTHER
datasets plus this run's measurements), the motif library, the quality-diversity archive and the
report. Every method returns "no change" (the input, or None) when a part is off or has too
little data, and says so in the log and in `search_report.json`: the present search is the
fallback. Seeded: the same seed and budget in epochs give the same proposals.
"""

from __future__ import annotations

import math

import numpy as np

from . import dse
from .zoo import motifs

REPORT_TOP = 50  # proposals of the pool order written to search_report.json
OVERSAMPLE = 6  # BANANAS scores a larger candidate set than it trains (Sec. 6: 100-1000)
FIT = {"members": 5, "layers": 10, "width": 20, "epochs": 100, "batch": 32}  # see dlnet/dse.py


class Explorer:
    def __init__(self, args, dataset: str, records: list, log=print):
        self.args, self.log = args, log
        self.flags = dse.parse_flags(getattr(args, "dse", ""))
        self.seed = int(args.seed)
        store = dse.observations_from_records(records, exclude=dataset)
        self.guide = dse.Guide(store, dataset, seed=self.seed, **FIT)
        self.report = self.guide.report
        self.report.flags = sorted(self.flags)
        self.library, self.archive = motifs.Library(), dse.Archive()
        self.f0, self.horizon = 4, 30
        self._seen: set = set()
        self._hb: dict[int, list] = {}
        self._curve: dict = {}
        self._note_once: set = set()

    def __bool__(self) -> bool:
        return bool(self.flags)

    def note(self, text: str) -> None:
        if text not in self._note_once:
            self._note_once.add(text)
            self.report.notes.append(text)
            self.log(f"[dse] {text}")

    def set_rungs(self, rungs) -> None:
        self.f0, self.horizon = int(rungs[0]), int(rungs[-1])

    # -- before the search: the pool order -------------------------------------------------

    def order_pool(self, cands: list) -> list:
        """Candidates best first by the ensemble trained on the store (zero-shot; ITS draw).
        Unchanged when `predictor` is off or the store has fewer than MIN_OBSERVATIONS rows."""
        if "predictor" not in self.flags or len(cands) < 2:
            return cands
        idx = self.guide.order(cands, self.f0, np.random.default_rng(self.seed), REPORT_TOP)
        if idx is None:
            self.log(f"[dse] {self.report.notes[-1]}")
            return cands
        self.log(f"[dse] pool of {len(cands)} ordered by the path-encoding ensemble "
                 f"(store: {len(self.guide.store)} observations)")  # fmt: skip
        return [cands[int(i)] for i in idx]

    # -- successive halving: what to promote --------------------------------------------------

    def promoter(self):
        """`promote(finished, rung, epochs)` for run_search, or None when neither `lc` nor `qd` is on."""
        if not ({"lc", "qd"} & self.flags):
            return None

        def promote(alive, r, ep):
            out = list(alive)  # best by validation first
            if "lc" in self.flags:
                out = self._by_curve(out, ep)
            if "qd" in self.flags:
                out = self._diverse(out)
            return out

        return promote

    def _by_curve(self, alive: list, ep: int) -> list:
        if ep not in self._curve:
            self._curve[ep] = self.guide.curve_model(ep)
            if self._curve[ep] is None:
                self.log(f"[dse] {self.report.notes[-1]}")
        got = self._curve[ep]
        if got is None or len(alive) < 2:
            return alive
        model, horizon = got
        X = np.array([dse.curve_features(a["val0"], a["tr"].epoch_losses[:ep],
                                         math.log10(max(float(a["cfg"].get("params") or 1), 1.0)),
                                         max(horizon, self.horizon)) for a in alive])  # fmt: skip
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        return [alive[j] for j in np.argsort(-model.predict(X), kind="stable")]

    def _diverse(self, alive: list) -> list:
        arc = dse.Archive()
        for n, a in enumerate(alive):
            arc.add({**a["cfg"], "_n": n}, -n)
        elites = sorted(
            c["_n"] for c, _ in arc.select(len(alive), np.random.default_rng(self.seed))
        )
        return [alive[n] for n in elites] + [a for n, a in enumerate(alive) if n not in set(elites)]

    # -- Hyperband: the model-based bracket pool (BOHB) ------------------------------------------

    def hyperband_hooks(self):
        """(order, observe) for run_hyperband; (None, None) unless `bohb` is on."""
        if "bohb" not in self.flags:
            return None, None
        rng = np.random.default_rng(self.seed)

        def observe(cfg, ep, val):
            self._hb.setdefault(int(ep), []).append((dse.bohb_vector(cfg), 1.0 - float(val)))

        need = dse.BohbModel.needed(len(dse.bohb_vector({})[0]))

        def have() -> int:
            return max((len(r) for r in self._hb.values()), default=0)

        def order(pool, take):
            slots = min(take, len(pool))  # only what the bracket trains is a proposal
            for ep in sorted(self._hb, reverse=True):  # the largest budget with enough points
                rows = self._hb[ep]
                model = dse.BohbModel.fit(
                    np.array([v[0] for v, _ in rows]), [x for _, x in rows], rows[0][0][1]
                )
                if model is not None:
                    X = np.array([dse.bohb_vector(c)[0] for c in pool])
                    picks: list = []
                    idx = dse.bohb_order(model, X, rng, picks=picks)
                    self.report.guided("bohb", slots, sum(picks[:slots]), have(), need)
                    self.log(f"[dse] bohb: bracket pool ordered by l/g (model at {ep} epochs, "
                             f"{len(rows)} points)")  # fmt: skip
                    return [pool[int(i)] for i in idx]
            self.report.guided("bohb", slots, 0, have(), need)
            return pool

        return order, observe

    # -- evolution: motifs, quality-diversity parents, predictor-chosen children ---------------------

    def sync(self, population: list) -> None:
        """Feed the measured (candidate, score) pairs to the predictor, library and archive."""
        for cfg, v in population:
            k = (dse._key(cfg), self.f0)
            if k in self._seen or not math.isfinite(v):
                continue
            self._seen.add(k)
            self.guide.observe(cfg, self.f0, v)
            self.archive.add(cfg, v)
        if "motifs" in self.flags:
            best = sorted(population, key=lambda cv: -cv[1])[: max(len(population) // 4, 1)]
            for cfg, v in best:
                if cfg.get("spec"):
                    self.library.add_spec(cfg["spec"], v)

    def parents(self, pop: list) -> list:
        """The population for tournament selection; with `qd` only archive elites (one per cell)."""
        if "qd" not in self.flags or not self.archive.cells:
            return pop
        elite = {
            dse._key(c) for c, _ in self.archive.select(len(pop), np.random.default_rng(self.seed))
        }
        out = [(c, v) for c, v in pop if dse._key(c) in elite]
        return out or pop

    def n_generate(self, n: int) -> int:
        return n * OVERSAMPLE if "predictor" in self.flags else n

    def motif_kids(self, parents: list, n: int, seed: int, max_params, train, exclude):
        from .zoo import space

        if "motifs" not in self.flags or not self.library.items:
            return []
        return space.motif_children(parents, max(n // 2, 1), seed, max_params, self.library,
                                    train, exclude)  # fmt: skip

    def choose(self, kids: list, n: int, g: int) -> list:
        """Keep `n` of the (oversampled, costed) children: the best ITS draws of the ensemble
        trained on the store and this run's measurements; the first `n` when it cannot predict."""
        if "predictor" not in self.flags or len(kids) <= n:
            return kids
        idx = self.guide.order(kids, self.f0, np.random.default_rng(self.seed + g), n)
        if idx is None:
            self.log(f"[dse] {self.report.notes[-1]}")
            return kids[:n]
        self.log(f"[dse] generation {g}: kept {n} of {len(kids)} proposals by the ensemble")
        return [kids[int(i)] for i in idx[:n]]

    # -- report ---------------------------------------------------------------------------

    def observations(self, trace: dict) -> list[dict]:
        """Store entries of every rung of this run (fidelity = the rung's epochs)."""
        out = []
        for ep, rows in trace.get("by_rung", []):
            out += dse.make_observations([(c, v) for c, v, _ in rows], ep,
                                         {id(c): ls for c, _, ls in rows})  # fmt: skip
        return out

    def budget(self, trace: dict) -> None:
        """Epochs spent per fidelity: a candidate that reaches rung `ep` from rung `prev` costs
        ep - prev epochs; a new search (evolution children) restarts at the first rung."""
        prev = 0
        for ep, rows in trace.get("by_rung", []):
            self.report.spent(ep, len(rows) * (ep - (prev if ep > prev else 0)))
            prev = ep

    def report_json(self, extra: dict) -> dict:
        g = self.report.guidance.get("bohb")
        if g:
            tail = "" if g["guided"] else "; the bracket order is the present one"
            self.note(f"bohb: {g['guided']} of {g['slots']} proposals were guided: "
                      f"{g['have']} observations, {g['need']} needed{tail}")  # fmt: skip
        rep = self.report.to_json()
        rep.update(extra)
        rep["motif_library"] = [{"kind": m["kind"], "score": m["score"], "count": m["count"],
                                 "ops": sorted({n["op"] for _, n in motifs.extract(
                                     {"op": "seq", "body": [m["node"]]})})}
                                for m in self.library.top(10)]  # fmt: skip
        rep["archive"] = {"cells": len(self.archive.cells),
                          "families": len({c[0] for c in self.archive.cells})}  # fmt: skip
        return rep
