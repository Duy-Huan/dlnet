"""Search at library scale: predictor-guided exploration vs the default search (v2.14.0).

    python scripts/bench_search_scale.py build [--datasets indian_pines ksc ...] [--out DIR]
    python scripts/bench_search_scale.py run   [--table-dir DIR] [--seeds 5] [--budget 240]

`build` trains a pool of zoo architectures on each stored HSI dataset of `examples/hsi/` (block
split, offline, CPU) and records every candidate's per-epoch validation score and training loss
(the results store). It is run once; the tables are committed under `examples/search_scale/`.

`run` replays searches on those tables, leave-one-dataset-out: the predictor of the held-out
dataset only sees the OTHER datasets' records (and, online, the measurements of its own run).
Every strategy gets the same budget in epochs and the same seeds. Output: a markdown summary and
`bench_search_scale.json` with per-seed numbers, paired differences and the verdict (the rule of
skills/evaluate-honestly: a win needs a paired mean difference larger than the noise).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HSI = ("indian_pines", "salinas", "pavia_university", "ksc", "botswana")
EPOCHS = 16
POOL = 100


def _inputs(name: str) -> tuple[Path, Path]:
    base = ROOT / "examples" / "hsi" / name / "input"
    mats = sorted(p for p in base.glob("*.mat"))
    gt = [p for p in mats if p.stem.lower().endswith("_gt") or "gt" in p.stem.lower()]
    cube = [p for p in mats if p not in gt]
    return cube[0], gt[0]


def build_table(name: str, out: Path, threads: int = 2) -> dict:
    """Train POOL zoo candidates EPOCHS epochs on one dataset; keep curves, losses and test."""
    import torch

    from dlnet import hsi_data, proxies, search
    from dlnet.plugins.hsi import HSIPlugin
    from dlnet.zoo import space

    torch.set_num_threads(threads)
    cube_p, gt_p = _inputs(name)
    cube, gt = hsi_data.load(str(cube_p), str(gt_p), None, None)
    data = hsi_data.build(cube, gt, split="block", seed=0, patch=7, pca=15)
    data["info"]["cube_shape"], data["info"]["multilinear_rank_99"] = list(cube.shape), [0, 0, 0]
    plugin = HSIPlugin()
    prof = plugin.profile(data)
    first = plugin.generate_zoo(data, prof, POOL * 3 // 5, 0, True, 16)
    kids = space.offspring(first, POOL - len(first), 1, prof["max_params"], plugin.zoo_train)
    cands = first + kids
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"{name}.partial.json"  # a crash (out of memory, a torch abort) loses nothing
    state = json.loads(part.read_text()) if part.exists() else {"rows": [], "bad": [], "now": None}
    if state["now"] is not None:  # the process that wrote this died on that candidate: skip it
        state["bad"].append(state["now"])
        print(
            f"[{name}] candidate {state['now'] + 1} killed the previous process; skipped",
            flush=True,
        )
    rows, t0 = state["rows"], time.time()
    done = {r["id"] for r in rows} | set(state["bad"])

    def save(now):
        state["now"] = now
        part.write_text(json.dumps(state))

    for i, c in enumerate(cands):
        if i in done:
            continue
        save(i)
        try:
            torch.manual_seed(0)
            zc = proxies.score(plugin.build_model(c, data["in_dim"], data["out_dim"]), data)
            tr = search._new_trainer(c, data, 0, plugin.build_model)
            va, t1 = [], time.time()
            for _ in range(EPOCHS):
                tr.fit(1)
                va.append(float(tr.evaluate("va")["score"]))
                if time.time() - t1 > 90:  # a Python-loop family would hold the whole build
                    break
        except (FloatingPointError, RuntimeError, ValueError) as e:  # a diverged candidate
            print(f"[{name}] {i + 1}: {c['family'][:30]} dropped ({type(e).__name__})", flush=True)
            state["bad"].append(i)
            save(None)
            continue
        if len(va) < EPOCHS:
            print(f"[{name}] {i + 1}: {c['family'][:30]} dropped (over 90 s)", flush=True)
            state["bad"].append(i)
            save(None)
            continue
        rows.append(
            {
                "id": i,
                "spec": c["spec"],
                "family": c["family"],
                "origin": c["origin"],
                "params": c["params"],
                "lr": c["lr"],
                "wd": c["wd"],
                "batch": c["batch"],
                "val": va,
                "loss": [float(x) for x in tr.epoch_losses],
                "zc": {k: (None if v is None else float(v)) for k, v in zc.items()},
                "test": float(tr.evaluate("te")["score"]),
            }
        )
        save(None)
        print(
            f"[{name}] {i + 1}/{len(cands)} {c['family'][:30]} val={va[-1]:.3f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
    table = {
        "dataset": name,
        "epochs": EPOCHS,
        "n_val": len(data["yva"]),
        "primary": data["primary"],
        "split": "block, patch 7, pca 15, seed 0",
        "candidates": rows,
    }
    (out / f"{name}.json").write_text(json.dumps(table))
    part.unlink()
    return table


# ---------------------------------------------------------------------------- replay


class Table:
    """The stored results of one dataset: per-candidate validation curves, losses, test score."""

    def __init__(self, d: dict):
        self.name, self.E, self.n_val, self.primary = (
            d["dataset"],
            d["epochs"],
            d["n_val"],
            d["primary"],
        )
        rows = d["candidates"]
        self.cfgs = [
            {k: r[k] for k in ("spec", "family", "params", "lr", "wd", "batch", "origin")}
            for r in rows
        ]
        self.val = np.array([r["val"] for r in rows], float)
        self.loss = np.array([r["loss"] for r in rows], float)
        self.test = np.array([r["test"] for r in rows], float)
        self.final = self.val[:, -1]

    def __len__(self):
        return len(self.cfgs)


def load_tables(directory: Path) -> list[Table]:
    return [Table(json.loads(p.read_text())) for p in sorted(Path(directory).glob("*.json"))
            if not p.name.startswith(("results", "search_report")) and ".partial" not in p.name]  # fmt: skip


def rungs_for(E: int) -> tuple[int, ...]:
    """The default rungs (4, 12, 30) scaled to E epochs: 2, 6, 16 for E = 16."""
    return (max(round(E * 4 / 30), 1), max(round(E * 12 / 30), 2), E)


def store_observations(others: list[Table], fidelities) -> list:
    from dlnet import dse

    return [dse.Obs(t.cfgs[i], t.name, int(f), float(t.val[i, f - 1]))
            for t in others for f in fidelities for i in range(len(t))]  # fmt: skip


def _group_z(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(0)) / (X.std(0) + 1e-9)


def _curve_X(t: Table, idx, ep: int) -> np.ndarray:
    from dlnet import dse

    return np.array([dse.curve_features(t.val[i, ep - 1], t.loss[i, :ep],
                                        np.log10(max(t.cfgs[i]["params"], 1)), t.E) for i in idx])  # fmt: skip


def curve_model_for(others: list[Table], ep: int):
    """Ridge model of the final score (z-scored per dataset) on prefix features (z-scored per dataset)."""
    from dlnet import dse

    X = np.vstack([_group_z(_curve_X(t, range(len(t)), ep)) for t in others])
    y = np.concatenate([_group_z(t.final[:, None])[:, 0] for t in others])
    return dse.CurveModel().fit(X, y)


class Proposer:
    """Next batch of candidates for rung 1 (BANANAS Algorithm 1 steps ii-iv, batch k = 10)."""

    def __init__(self, kind, table, others, seed, rung0, report=None, k=10, fit_kw=None):
        from dlnet import dse

        self.kind, self.t, self.k, self.rung0 = kind, table, k, rung0
        self.rng = np.random.default_rng(seed + 17)
        pool = list(range(len(table)))
        self.rng.shuffle(pool)
        from dlnet import search

        order = search.interleave([{**table.cfgs[i], "_i": i} for i in pool])  # the default order
        self.default = [c["_i"] for c in order]
        self.guide = None
        if kind in ("bananas", "bananas_online"):
            store = store_observations(others, [rung0]) if kind == "bananas" else []
            self.guide = dse.Guide(store, table.name, seed=seed, **(fit_kw or {}))
            if report is not None:
                self.guide.report = report
        self.seen = 0
        self.rung_obs: list = []
        self.guided_ids: set = set()  # candidates a model (not the fallback order) proposed

    def __call__(self, remaining, obs):
        from dlnet import dse

        if self.guide is not None:
            for i, v in obs[self.seen :]:
                self.guide.observe(self.t.cfgs[i], self.rung0, v)
            self.seen = len(obs)
            cfgs = [self.t.cfgs[i] for i in remaining]
            order = self.guide.order(cfgs, self.rung0, self.rng, self.k)
            if order is not None:
                got = [remaining[j] for j in order[: self.k]]
                self.guided_ids |= set(got)
                return got
        elif self.kind == "bohb" and obs:
            pairs = [(dse.bohb_vector(self.t.cfgs[i])[0], 1.0 - v) for i, v in obs]
            vt = dse.bohb_vector(self.t.cfgs[obs[0][0]])[1]
            model = dse.BohbModel.fit(np.array([p[0] for p in pairs]), [p[1] for p in pairs], vt)
            if model is not None:
                pool_X = np.array([dse.bohb_vector(self.t.cfgs[i])[0] for i in remaining])
                picks: list = []
                got = [remaining[j]
                       for j in dse.bohb_order(model, pool_X, self.rng, picks=picks)[: self.k]]  # fmt: skip
                self.guided_ids |= {i for i, p in zip(got, picks) if p}
                return got
        return [i for i in self.default if i in set(remaining)][: self.k]


def make_promoter(kind, table, others, rungs):
    from dlnet import dse

    models = {}
    if "lc" in kind:
        models = {ep: curve_model_for(others, ep) for ep in rungs[:-1]}

    mechanisms = ("lc" in kind) + ("qd" in kind)

    def promote(finished, r, ep):
        promote.slots += len(finished) * mechanisms  # each active mechanism ranks every finisher
        by_val = sorted(finished, key=lambda i: (-table.val[i, ep - 1], i))
        if "lc" in kind and ep in models:
            X = _group_z(_curve_X(table, finished, ep))
            pred = models[ep].predict(X)
            by_val = [finished[j] for j in np.argsort(-pred, kind="stable")]
            promote.guided += len(finished)
        if "qd" in kind:
            arc = dse.Archive()
            rank = {i: n for n, i in enumerate(by_val)}
            for i in by_val:
                arc.add({**table.cfgs[i], "_i": i}, -rank[i])
            elites = sorted(
                (c["_i"] for c, _ in arc.select(len(by_val), np.random.default_rng(0))),
                key=lambda i: rank[i],
            )  # one elite per cell, best first
            by_val = elites + [i for i in by_val if i not in set(elites)]
            promote.guided += len(finished)
        return by_val

    promote.slots = promote.guided = 0
    return promote


def halving(table, proposer, promoter, B, rungs, eta=3, topk=1, report=None):
    """Successive halving on the stored curves with the budget rules of `search.run_search`:
    rung r may spend up to (r + 1) / len(rungs) of B (cumulative); a candidate is only trained
    when its cost still fits; the epochs trained are counted exactly (work mode)."""
    n, spent, done = len(table), 0.0, {}
    alive, by_rung, obs0 = None, [], []
    for r, ep in enumerate(rungs):
        deadline, before = (r + 1) / len(rungs) * B, spent
        finished = []
        if r == 0:
            remaining = list(range(n))
            while remaining and spent < deadline:
                batch = proposer(remaining, obs0)
                took = 0
                for i in batch:
                    if spent + ep > deadline and (finished or spent > 0):
                        continue
                    spent += ep
                    done[i] = ep
                    finished.append(i)
                    obs0.append((i, float(table.val[i, ep - 1])))
                    remaining.remove(i)
                    took += 1
                if not took:
                    break
        else:
            for i in alive:
                cost = ep - done[i]
                if spent + cost > deadline:
                    continue
                spent += cost
                done[i] = ep
                finished.append(i)
        if report is not None:
            report.spent(ep, spent - before)
        if not finished:
            break
        ranked = promoter(finished, r, ep)
        by_rung.append((ep, ranked))
        keep = max(math.ceil(len(ranked) / eta), min(len(ranked), topk * 2))
        alive = ranked[:keep] if r < len(rungs) - 1 else ranked
    ep, ranked = by_rung[-1]
    chosen = max(ranked, key=lambda i: (table.val[i, ep - 1], -i))
    trained = {i for i, _ in obs0}
    guided = len(trained & getattr(proposer, "guided_ids", set()))
    return {"chosen": int(chosen), "final": float(table.final[chosen]),
            "test": float(table.test[chosen]), "spent": spent, "rung0": len(obs0),
            "proposed": guided,  # of the rung-0 trainings, those a model chose
            "regret": float(table.final.max() - table.final[chosen]), "last_rung": ep}  # fmt: skip


STRATEGIES = {
    "default": ("random", "val"),
    "bananas": ("bananas", "val"),
    "bananas_online": ("bananas_online", "val"),
    "bohb": ("bohb", "val"),
    "lc": ("random", "lc"),
    "qd": ("random", "qd"),
    "all": ("bananas", "lc+qd"),
}


def run_dataset(args) -> dict:
    """All strategies x seeds x budgets for one held-out dataset (leave-one-dataset-out)."""
    import torch

    torch.set_num_threads(1)
    tables, name, seeds, budgets, fit_kw = args
    table = next(t for t in tables if t.name == name)
    others = [t for t in tables if t.name != name]
    rungs = rungs_for(table.E)
    out = {}
    for B in budgets:
        for kind, (order, prom) in STRATEGIES.items():
            promoter = make_promoter(prom, table, others, rungs)
            for seed in seeds:
                from dlnet import dse

                rep = (
                    dse.SearchReport(flags=[kind])
                    if seed == seeds[0] and B == budgets[-1]
                    else None
                )
                prop = Proposer(order, table, others, seed, rungs[0], rep, fit_kw=fit_kw)
                promoter.slots = promoter.guided = 0
                res = halving(table, prop, promoter, B, rungs, report=rep)
                res["slots"] = res["rung0"] + promoter.slots
                res["guided"] = res.pop("proposed") + promoter.guided
                if rep is not None:
                    res["report"] = rep.to_json()
                out[(kind, B, seed)] = res
    return {"dataset": name, "runs": {f"{k}|{B}|{s}": v for (k, B, s), v in out.items()}}


def noise(table: Table, p: float) -> float:
    return float((max(min(p, 0.99), 0.01) * (1 - min(max(p, 0.01), 0.99)) / table.n_val) ** 0.5)


def verdicts(results: list[dict], tables: list[Table], seeds, budgets) -> dict:
    """Paired comparison with the default per held-out dataset (skills/evaluate-honestly):
    win = mean paired gain in the final validation score above max(std over seeds of the paired
    gain, binomial noise); loss = the same below minus; otherwise no conclusion."""
    runs = {}
    for r in results:
        for k, v in r["runs"].items():
            kind, B, seed = k.split("|")
            runs[(r["dataset"], kind, int(B), int(seed))] = v
    by_name = {t.name: t for t in tables}
    out: dict = {}
    for B in budgets:
        for kind in STRATEGIES:
            per = {}
            for t in tables:
                d = np.array([runs[(t.name, kind, B, s)]["final"] - runs[(t.name, "default", B, s)]["final"]
                              for s in seeds])  # fmt: skip
                base = np.mean([runs[(t.name, "default", B, s)]["final"] for s in seeds])
                thr = max(float(d.std(ddof=1)) if len(d) > 1 else 0.0, noise(by_name[t.name], base))
                v = "win" if d.mean() > thr else "loss" if d.mean() < -thr else "no conclusion"
                per[t.name] = {"mean_gain": float(d.mean()), "threshold": thr, "verdict": v,
                               "oracle_final": float(t.final.max()),
                    "pool_median_final": float(np.median(t.final)),
                    "mean_final": float(np.mean([runs[(t.name, kind, B, s)]["final"] for s in seeds])),
                               "mean_test": float(np.mean([runs[(t.name, kind, B, s)]["test"] for s in seeds]))}  # fmt: skip
            wins = sum(p["verdict"] == "win" for p in per.values())
            losses = sum(p["verdict"] == "loss" for p in per.values())
            mine = [runs[(t.name, kind, B, s)] for t in tables for s in seeds]
            guided = float(np.mean([m["guided"] for m in mine]))
            out[f"{kind}|{B}"] = {
                "per_dataset": per, "wins": wins, "losses": losses,
                "guided": guided, "slots": float(np.mean([m["slots"] for m in mine])),
                "exercised": guided > 0 or kind == "default",
                "rung0": float(np.mean([m["rung0"] / len(t) for t in tables
                                        for m in [runs[(t.name, kind, B, seeds[0])]]])),
                "mean_gain": float(np.mean([p["mean_gain"] for p in per.values()])),
                "beats_default": kind != "default" and losses == 0 and wins * 2 > len(per),
            }  # fmt: skip
    return out


def default_decision(v: dict, budgets) -> dict:
    """A strategy may become the default only if it beats the default at EVERY budget tested."""
    return {
        k: all(v[f"{k}|{B}"]["beats_default"] for B in budgets)
        for k in STRATEGIES
        if k != "default"
    }


def verdict_word(r: dict) -> str:
    """ "not exercised" when no proposal or promotion ever came from the model: a "no" there would
    read as a measurement of the method, and it measured only the fallback."""
    return "yes" if r["beats_default"] else "no" if r["exercised"] else "not exercised"


def render(v: dict, decision: dict, tables, seeds, budgets) -> str:
    lines = [
        (
            "| strategy | budget (epochs) | mean gain vs default | wins / losses (of "
            f"{len(tables)}) | guided / slots per run | beats the default |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for key, r in v.items():
        k, B = key.split("|")
        if k != "default":
            lines.append(
                f"| {k} | {B} | {r['mean_gain']:+.4f} | {r['wins']} / {r['losses']} | "
                f"{r['guided']:.1f} / {r['slots']:.1f} | {verdict_word(r)} |"
            )
    pool = int(np.mean([len(t) for t in tables]))
    lines += ["", f"Pool: {pool} candidates per dataset on average. Rung 0 trains, per budget: "
              + "; ".join(f"{B} epochs: {v[f'default|{B}']['rung0']:.0%} of the pool"
                          for B in budgets) + ". Near 100 % every strategy sees the whole pool "
              "and the comparison loses meaning."]  # fmt: skip
    lines += [
        "",
        "Default changes for: " + (", ".join(k for k, ok in decision.items() if ok) or "none"),
    ]
    return "\n".join(lines)


def run(a) -> int:
    import multiprocessing as mp

    tables = load_tables(Path(a.table_dir))
    seeds, budgets = list(range(a.seeds)), [int(b) for b in a.budgets]
    from dlnet.dse_run import FIT

    fit_kw = {**FIT, **({"epochs": a.fit_epochs} if a.fit_epochs else {})}  # the shipped setting
    t0 = time.time()
    jobs = [(tables, t.name, seeds, budgets, fit_kw) for t in tables]
    if a.procs <= 1:
        results = [run_dataset(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
            results = pool.map(run_dataset, jobs)
    v = verdicts(results, tables, seeds, budgets)
    decision = default_decision(v, budgets)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reports = {
        r["dataset"]: {k: x["report"] for k, x in r["runs"].items() if "report" in x}
        for r in results
    }
    for ds, reps in reports.items():
        for k, rep in reps.items():
            if k.startswith("bananas|"):
                (out / f"search_report_{ds}.json").write_text(json.dumps(rep, indent=1))
    summary = {"seeds": seeds, "budgets": budgets, "tables": [t.name for t in tables],
               "pool": len(tables[0]), "epochs": tables[0].E, "rungs": list(rungs_for(tables[0].E)),
               "fit": fit_kw, "verdicts": v, "default_changes": decision,
               "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    md = render(v, decision, tables, seeds, budgets)
    (out / "results.md").write_text(md + "\n")
    print(md)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--datasets", nargs="+", default=list(HSI))
    b.add_argument("--out", default=str(ROOT / "examples" / "search_scale"))
    b.add_argument("--threads", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("--table-dir", default=str(ROOT / "examples" / "search_scale"))
    r.add_argument("--out", default=str(ROOT / "examples" / "search_scale"))
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--budgets", nargs="+", default=["60", "120", "240", "360"])
    r.add_argument("--procs", type=int, default=4)
    r.add_argument("--fit-epochs", type=int, default=0, help="0 = the shipped dse_run.FIT")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "build":
        for n in a.datasets:
            if not (Path(a.out) / f"{n}.json").exists():  # resume: a finished table is kept
                build_table(n, Path(a.out), a.threads)


if __name__ == "__main__":
    main()
