"""Is the ranking of the search at its epochs the ranking after full training?
(qa/reports/2.6.0/rank-stability.md)

    python scripts/bench_rank_stability.py [--datasets series,hsi_scene,digits] [--seeds 3]
                                           [--rungs 4,12] [--full-epochs 60] [--quick]

For each dataset and seed the candidates `plugin.generate` makes are trained the way the search
does (one trainer, continued to the rung epochs, seed 0, validation score at each rung) and, separately,
with the full recipe (core.train_full: warm-up + cosine, best-validation checkpoint) for
`--full-epochs`. Reported: Spearman rank correlation of the rung score with the full-training
validation and test score, and the regret of picking the best candidate by the rung score (what the
search does) instead of by the full-training score. A second table shows, from plan.estimate_rungs,
how many candidates a work budget (in epochs) lets reach each rung. No network.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_design_vs_baseline as dvb

from dlnet import cli, core, plan, plugins, search


# ----------------------------------------------------------------------------- statistics
def _ranks(x) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(np.asarray(x, dtype=float))  # ties share their average rank


def spearman(a, b) -> float | None:
    """Spearman rank correlation; None when there is no ranking to compare (n < 2 or a constant)."""
    if len(a) < 2 or len(a) != len(b):
        return None
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def regret(early, final) -> dict:
    """Pick by `early` (what the search does), judge by `final`: how far from the best candidate."""
    picked, best = int(np.argmax(early)), int(np.argmax(final))
    return {"picked": picked, "best": best, "regret": float(final[best] - final[picked])}


def budget_table(n_cands: int, rungs, budgets) -> list[dict]:
    """Candidates that reach each rung with a work budget of `b` epochs (equal share per rung,
    plan.estimate_rungs; the repeated runs of stage 2 are not counted, so this is generous)."""
    out = []
    for b in budgets:
        rows = plan.estimate_rungs(n_cands, 1.0, float(b), tuple(rungs), 1)
        reached = [r["candidates"] for r in rows] + [0] * (len(rungs) - len(rows))
        out.append({"budget": int(b), "reached": reached})
    return out


# ----------------------------------------------------------------------------- measurement
def measure(plugin, data, cands, rungs, full_epochs, log) -> dict:
    early1, early2, vfull, tfull, kept = [], [], [], [], []
    t0 = time.time()
    for cfg in cands:
        try:
            tr = search._new_trainer(cfg, data, 0, plugin.build_model)
            tr.fit(rungs[0])
            v1 = tr.evaluate("va")["score"]
            tr.fit(rungs[1] - rungs[0])
            v2 = tr.evaluate("va")["score"]
            model = plugin.build_model(cfg, data["in_dim"], data["out_dim"])
            full, _ = core.train_full(
                model, data, cfg["lr"], cfg["wd"], cfg["batch"], full_epochs, seed=0
            )
            vf, tf = full.evaluate("va")["score"], full.evaluate("te")["score"]
        except Exception as e:  # noqa: BLE001 - a candidate that cannot train is left out, and said so
            log(f"[rank] {cfg.get('family')}: skipped ({type(e).__name__}: {str(e)[:120]})")
            continue
        if not all(math.isfinite(v) for v in (v1, v2, vf, tf)):
            continue
        kept.append(cfg.get("family"))
        early1.append(v1), early2.append(v2), vfull.append(vf), tfull.append(tf)
    return {
        "n_candidates": len(kept), "families": kept, "val_rung1": early1, "val_early": early2,
        "val_full": vfull, "test_full": tfull, "seconds": round(time.time() - t0, 1),
        "spearman": {"val_search_vs_val_full": spearman(early2, vfull),
                     "val_search_vs_test_full": spearman(early2, tfull)},
        "spearman_rung1": {"val_search_vs_val_full": spearman(early1, vfull),
                           "val_search_vs_test_full": spearman(early1, tfull)},
        "regret": {"val": regret(early2, vfull) if kept else None,
                   "test": regret(early2, tfull) if kept else None},
    }  # fmt: skip


def run_dataset(
    name, build, seeds, rungs, full_epochs, per_family, max_cands, tmp: Path, log
) -> dict:
    folder = tmp / name
    folder.mkdir(parents=True, exist_ok=True)
    path, extra = build(folder)
    out = []
    for s in range(seeds):
        argv = [
            "design",
            "--data",
            str(path),
            *extra,
            "--seed",
            str(s),
            "--threads",
            "1",
            "--out",
            str(folder / f"o{s}"),
        ]
        args = cli.build_parser().parse_args(argv)
        plugin = (
            plugins.route(str(path)) if args.plugin == "auto" else plugins.get_plugin(args.plugin)
        )
        data = plugin.prepare(args)
        cands = plugin.generate(plugin.profile(data), per_family, s)[:max_cands]
        log(f"[rank] {name} seed {s}: {len(cands)} candidates")
        out.append({"seed": s, **measure(plugin, data, cands, rungs, full_epochs, log)})
    return {"dataset": name, "seeds": out}


# ----------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(results, meta) -> str:
    L = ["# Rank stability of the search (generated by scripts/bench_rank_stability.py)", ""]
    L.append(f"Search rungs {meta['rungs']} (the search ranks at the last one), full recipe {meta['full_epochs']} epochs, "
             f"{meta['seeds']} seeds per dataset, candidates of `plugin.generate` (per family {meta['per_family']}). "
             f"{meta['platform']}, torch {meta['torch']}, DLNet {meta['version']}.")  # fmt: skip
    L += ["", ("Spearman: rank correlation between the candidates' validation score at the search's epochs and "
          "their validation / test score after full training (1 = same order). Regret: test score of the "
          "best candidate after full training minus that of the one the search would pick."), "",
          "| dataset | seed | candidates | rho rung-1 vs full val | rho search vs full val | rho search vs full test | picked = best by val? | regret on val | regret on test |",
          "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for d in results:
        for s in d["seeds"]:
            r = s["regret"]
            same = (
                "-"
                if r["val"] is None
                else ("yes" if r["val"]["picked"] == r["val"]["best"] else "no")
            )
            L.append(f"| {d['dataset']} | {s['seed']} | {s['n_candidates']} | {_f(s['spearman_rung1']['val_search_vs_val_full'])} "
                     f"| {_f(s['spearman']['val_search_vs_val_full'])} | {_f(s['spearman']['val_search_vs_test_full'])} | {same} "
                     f"| {_f(r['val'] and r['val']['regret'])} | {_f(r['test'] and r['test']['regret'])} |")  # fmt: skip
    L += [
        "",
        "## Mean over seeds",
        "",
        "| dataset | rho search vs full val | rho search vs full test | mean regret on test |",
        "|---|---|---|---|",
    ]
    for d in results:
        rho = [
            s["spearman"]["val_search_vs_val_full"]
            for s in d["seeds"]
            if s["spearman"]["val_search_vs_val_full"] is not None
        ]
        rht = [
            s["spearman"]["val_search_vs_test_full"]
            for s in d["seeds"]
            if s["spearman"]["val_search_vs_test_full"] is not None
        ]
        rg = [s["regret"]["test"]["regret"] for s in d["seeds"] if s["regret"]["test"]]
        L.append(f"| {d['dataset']} | {_f(np.mean(rho) if rho else None)} | {_f(np.mean(rht) if rht else None)} | {_f(np.mean(rg) if rg else None)} |")  # fmt: skip
    L += ["", "## Budget arithmetic", "",
          (f"Candidates that reach each rung {tuple(meta['rungs_search'])} of `dlnet design` with a work budget of N epochs "
          f"(equal share of the budget per rung, `plan.estimate_rungs`, {meta['n_cands']} candidates; stage 2 not counted)."), "",
          "| budget (epochs) | " + " | ".join(f"rung {i + 1} ({e} ep)" for i, e in enumerate(meta["rungs_search"])) + " |",
          "|---|" + "---|" * len(meta["rungs_search"])]  # fmt: skip
    for row in meta["budget_rows"]:
        L.append(f"| {row['budget']} | " + " | ".join(str(c) for c in row["reached"]) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    import tempfile

    import torch

    from dlnet import __version__

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", default="series,hsi_scene,digits")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rungs", default="4,12", help="the two epoch counts the search ranks at")
    ap.add_argument("--full-epochs", type=int, default=60)
    ap.add_argument("--per-family", type=int, default=1)
    ap.add_argument("--max-cands", type=int, default=16)
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent.parent / "qa" / "reports" / "2.6.0"),
    )
    ap.add_argument(
        "--quick", action="store_true", help="wine, 1 seed, 4 candidates, 20 epochs (a smoke run)"
    )
    a = ap.parse_args(argv)
    if a.quick:
        a.datasets, a.seeds, a.rungs, a.full_epochs, a.max_cands = "wine", 1, "2,6", 20, 4
    rungs = tuple(int(x) for x in a.rungs.split(","))
    avail = dvb.builders()
    names = a.datasets.split(",")
    unknown = [n for n in names if n not in avail]
    if unknown:
        raise SystemExit(f"unknown dataset(s) {unknown}; choose from {sorted(avail)}")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            results.append(
                run_dataset(
                    n,
                    avail[n],
                    a.seeds,
                    rungs,
                    a.full_epochs,
                    a.per_family,
                    a.max_cands,
                    Path(tmp),
                    print,
                )
            )
    n_cands = int(np.median([s["n_candidates"] for d in results for s in d["seeds"]]) or 12)
    search_rungs = (4, 12, 30)
    meta = {"rungs": list(rungs), "full_epochs": a.full_epochs, "seeds": a.seeds, "per_family": a.per_family,
            "platform": platform.platform(), "torch": torch.__version__, "version": __version__,
            "rungs_search": list(search_rungs), "n_cands": n_cands,
            "budget_rows": budget_table(n_cands, search_rungs, (60, 120, 240, 480, 960, 1920))}  # fmt: skip
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rank-stability.json").write_text(
        json.dumps({"meta": meta, "datasets": results}, indent=1)
    )
    (out / "rank-stability.md").write_text(markdown(results, meta))
    print(f"[rank] wrote {out / 'rank-stability.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
