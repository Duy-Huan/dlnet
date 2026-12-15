"""Command line: dlnet design --data <file> [plugin options] --budget 5m --topk 3

Exit codes (defined once in dlnet/cli_util.py, listed in doc/cli.md): 0 ok, 1 a check or action
failed (doctor, selfcheck, paper, colab status), 2 usage or input error, 3 data error, 4 no valid
candidate, 5 budget exhausted before a Top-1. Errors raise `CliError` (a SystemExit with a message
and a code); `main()` prints the message once to stderr. Progress lines go to stderr (`log`), so
`--json` leaves stdout for the result only.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import sys
import time

from . import __version__
from .cli_util import (
    BUDGET_HELP,
    EXIT_BUDGET,
    EXIT_DATA,
    EXIT_NO_CANDIDATE,
    CliError,
    describe_budget,
    log,
    parse_budget_mode,
)


def parse_budget(s: str) -> float:
    """Seconds for 90s / 5m / 2h / 1h30m / 300; for 400ep a number of training epochs (dlnet/clock.py)."""
    return parse_budget_mode(s)[0]


def _suggest_budget(text: str) -> str:
    """A budget twice as large, in the unit of `text` (for the hint of exit code 5)."""
    value, mode = parse_budget_mode(text)
    return f"{2 * value:g}ep" if mode == "work" else f"{max(60, round(2 * value / 60) * 60) // 60}m"


def prepare_data(plugin, args) -> dict:
    """plugin.prepare, with unreadable or unusable data turned into exit code 3 and a fix hint."""
    try:
        return plugin.prepare(args)
    except (ValueError, OSError) as e:
        raise CliError(f"cannot use {args.data!r}: {e}. {_data_hint(str(e))}", EXIT_DATA) from None


def _data_hint(msg: str) -> str:
    m = msg.lower()
    if "row" in m or "sample" in m or "too few" in m or "least" in m or "empty" in m:
        return ("Need at least about 30 labelled rows for a train/validation/test split; "
                "add data or check the file is not empty.")  # fmt: skip
    return ("Check that the file is complete and has a header row, a numeric or categorical "
            "label column, and consistent rows (`dlnet doctor` checks the installation).")  # fmt: skip


def _budget_report(text, mode, budget, wall, threads) -> dict:
    """Where the budget went: seconds and epochs per stage, and the overrun of a seconds budget."""
    from . import clock

    stages = clock.breakdown()
    from . import core

    rep = {"budget": text, "mode": mode, "threads": threads, "device": core.DEVICE, "amp": core.AMP, "wall_seconds": round(wall, 1),
           "epochs_trained": round(clock.epochs(), 1), "stages": stages}  # fmt: skip
    spent = wall if mode == "time" else clock.epochs()
    rep["overrun_pct"] = round(100 * (spent - budget) / budget, 1) if budget else 0.0
    shown = ", ".join(f"{d['stage']} {d['seconds']:.1f}s/{d['epochs']:.0f}ep" for d in stages)
    log(f"[budget] {shown}")
    if rep["overrun_pct"] > 10:
        log(f"[budget] WARNING: spent {spent:.0f} of a {text} budget (+{rep['overrun_pct']}%)")
    return rep


def _seconds_per_epoch(results) -> float:
    """Budget-clock cost of one epoch: 1 in work mode, else the median measured seconds/epoch."""
    from . import clock

    if clock.mode() == "work":
        return 1.0
    xs = [r["trainer"].seconds / r["trainer"].epochs_done for r in results
          if r.get("trainer") is not None and r["trainer"].epochs_done]  # fmt: skip
    return float(sorted(xs)[len(xs) // 2]) if xs else 0.0


def _build_folds(plugin, args, data, n_cv):
    """[data, extra splits...] and whether the test numbers are optimistic.

    Extra splits (split seed + i) share ONE held-out test set with fold 0 (core.fixed_test): they
    re-split only the train/validation rows, so no test row ever influences selection. A data type
    whose splitter does not support that keeps independent splits and is flagged optimistic."""
    from . import core

    folds, optimistic = [data], False
    for i in range(1, n_cv):  # preprocessing is refit on each train split
        a = copy.copy(args)
        a.seed = args.seed + i
        used = core.FIXED_TEST_USED
        try:
            with core.fixed_test(args.seed):
                f = plugin.prepare(a)
        except (ValueError, SystemExit) as e:
            log(f"[cv] split {i} skipped: {e}")
            continue
        if (f["in_dim"], f["out_dim"]) == (data["in_dim"], data["out_dim"]):
            folds.append(f)
            optimistic = optimistic or core.FIXED_TEST_USED == used
    return folds, optimistic


def _warnings(data, chosen, failed) -> list[str]:
    """Plain-language caveats shown at the top of the leaderboard (audit S3, S4, Q2, R9)."""
    out = list(data.get("warnings", []))
    if any(r["n_seeds"] < 2 for r in chosen):
        out.append("Some models were trained only once: their +/- is the sampling error of the "
                   "validation set, not run-to-run noise. A larger --budget repeats the finalists.")  # fmt: skip
    eps = sorted({r["epochs"] for r in chosen})
    if len(eps) > 1:
        out.append(f"The Top-K mixes models trained {eps} epochs (the budget ended before they could be "
                   "trained to the same length); compare scores only within the same epochs.")  # fmt: skip
    if chosen[0]["epochs"] < 12:
        out.append(f"top1 was trained only {chosen[0]['epochs']} epochs: its rank is a rough early "
                   "estimate. Increase --budget, or reduce --zoo / --per-family.")  # fmt: skip
    for r in chosen:
        if r.get("failed_runs"):
            out.append(f"{r['cfg']['family']}: {len(r['failed_runs'])} extra run(s) failed (out of memory, "
                       f"error or divergence) and are not counted: it has {r['n_seeds']} run(s), "
                       "other models may have more (failed_runs in leaderboard.json).")  # fmt: skip
    if len({r["n_seeds"] for r in chosen}) > 1:
        out.append("The Top-K models have different numbers of runs "
                   f"({sorted({r['n_seeds'] for r in chosen})}): compare their means with care.")  # fmt: skip
    if failed:
        out.append(
            f"{len(failed)} candidate(s) failed or diverged and were dropped (failed_candidates)."
        )
    return out


def _apply_cost_model(plugin, data, cands, args):
    """Measure params / FLOPs / VRAM of every candidate; drop the ones over the limits."""
    from .zoo import cost

    inp = plugin.zoo_input(data)
    if inp is None:
        return cands
    max_flops, max_vram = cost.parse_size(args.max_flops), cost.parse_size(args.max_vram)
    kept, dropped = [], 0
    for c in cands:
        try:
            c.update(
                cost.estimate(
                    plugin.build_model, c, data["in_dim"], data["out_dim"], inp[1], kind=inp[0]
                )
            )
        except (RuntimeError, ValueError, TypeError) as e:  # a candidate we cannot cost still runs
            log(f"[cost] {c['family']}: not costed ({str(e)[:60]})")
            kept.append(c)
            continue
        if cost.within(c, max_flops, max_vram) and (
            not args.max_params or c.get("params", 0) <= cost.parse_size(args.max_params)
        ):
            kept.append(c)
        else:
            dropped += 1
    if dropped:
        log(
            f"[cost] dropped {dropped} candidates over --max-flops {args.max_flops} / --max-vram {args.max_vram}"
        )
    if kept and "flops" in kept[0]:
        fl = sorted(c["flops"] for c in kept if "flops" in c)
        log(
            f"[cost] {len(kept)} candidates; FLOPs/sample min {fl[0]:,} median {fl[len(fl) // 2]:,} max {fl[-1]:,}"
        )
    return kept


def design(args) -> int:
    from . import core, threads
    from .cli_util import apply_device, logs_to_stderr

    as_json = bool(getattr(args, "json", False))
    result: dict = {}
    with logs_to_stderr(as_json), apply_device(args) as (dev, amp):
        saved_recipe, core.RECIPE = core.RECIPE, args.recipe  # every Trainer of this run
        try:
            log(f"[device] {dev}" + (f" ({torch_name(dev)})" if dev.type == "cuda" else "")
                + f", precision {'float32' if amp is None else str(amp).split('.')[-1]} (--device, --amp)")  # fmt: skip
            with threads.limit(threads.resolve(args.threads)) as n:
                log(f"[threads] {n} (of {threads.available_cpus()} CPUs; --threads to change)")
                rc = _design(args, n, result)
        finally:
            core.RECIPE = saved_recipe
    if as_json:
        from .jsonsafe import dumps

        print(dumps(result, indent=2))
    return rc


def torch_name(dev) -> str:
    import torch

    return torch.cuda.get_device_name(dev)


def _design(args, n_threads, result=None) -> int:
    import functools
    import json
    from pathlib import Path

    import numpy as np
    import torch

    from . import (
        advisor,
        clock,
        export,
        hparams,
        meta,
        objectives,
        plugins,
        proxies,
        search,
        seeds,
        zoo,
    )
    from .zoo import space

    t_wall = time.time()
    from .zoo import cost as _cost

    for k in ("max_params", "max_flops", "max_vram"):  # fail before any work, not with a traceback
        try:
            _cost.parse_size(getattr(args, k))
        except (ValueError, KeyError):
            raise SystemExit(f"bad --{k.replace('_', '-')} {getattr(args, k)!r}: use a number such as "
                             "500k, 50M or 2G") from None  # fmt: skip
    budget, clock_mode = parse_budget_mode(args.budget)
    log(f"[budget] {describe_budget(args.budget)}")
    t0 = clock.start(clock_mode)
    clock.stage("load")
    deadline = t0 + budget
    search_deadline = t0 + 0.8 * budget  # the last 20% goes to hyperparameter estimation
    export.check_out_dir(args.out)  # fail before spending the budget, not after
    cache = None if args.no_cache else search.RunCache(Path(args.out) / export.CACHE_NAME)
    plugin = plugins.route(args.data) if args.plugin == "auto" else plugins.get_plugin(args.plugin)
    log(f"[plugin] {plugin.name}  data={args.data}")

    data = prepare_data(plugin, args)
    log(
        f"[load] task={data['task']} features={data['in_dim']} classes={data['out_dim']} seed={args.seed}"
    )
    prof = plugin.profile(data)
    shown = {k: v for k, v in prof.items() if k not in ("task",)}
    log(f"[profile] {shown}")
    card = {"n_train": prof.get("n_train", 0)}
    if data.get("kind") in ("image", "segmentation") and data["Xtr"].dim() == 4:
        from . import datacard

        card = datacard.image_card(data, seed=args.seed)
        log(f"[datacard] {card}")

    n_cv = args.cv_splits or plugin.default_cv_splits(args)
    folds, test_optimistic = _build_folds(plugin, args, data, n_cv)
    if n_cv > 1:
        log(f"[cv] ranking finalists on {len(folds)} different splits")
    if test_optimistic and len(folds) > 1:
        log(
            "[cv] warning: this data type has no shared test set across splits; test numbers are optimistic"
        )

    clock.stage("reference")
    log("[reference] classical baselines on the same split(s)")
    ref = export.mean_reference([plugin.reference(f) for f in folds])
    for r in ref:
        log(f"[reference] {r['name']:<26} val={r['va']['score']:.4f}")

    clock.stage("generate")
    cands = plugin.generate(prof, args.per_family, args.seed)
    zoo_cands = plugin.generate_zoo(
        data, prof, args.zoo, args.seed, not args.no_zoo_presets, args.zoo_width
    )
    if zoo_cands:
        origins = sorted({c["origin"].split(":")[0] for c in zoo_cands})
        log(f"[zoo] {len(zoo_cands)} architectures from the module zoo ({', '.join(origins)})")
    cands += zoo_cands
    n_generated = len(cands)
    smallest = min((c.get("params") or 0 for c in cands), default=0)
    cands = _apply_cost_model(plugin, data, cands, args)
    if not cands:
        limits = [f"--{k.replace('_', '-')} {getattr(args, k)}" for k in ("max_params", "max_flops", "max_vram")
                  if getattr(args, k)]  # fmt: skip
        raise CliError(
            f"no valid candidate: {n_generated} were generated" + (
                f" but none fits {', '.join(limits)} (the smallest has {smallest:,} parameters); loosen the limit"
                if limits and n_generated else "; raise --per-family / --zoo"),
            EXIT_NO_CANDIDATE)  # fmt: skip
    fams = sorted({c["family"] for c in cands})
    log(f"[generate] {len(cands)} valid candidates from families {fams}")
    meta_rec = None
    if args.meta_store:  # past runs vote on the family ORDER; no family is removed
        meta_rec = meta.recommend(meta.load(args.meta_store), plugin.name, meta.features(prof))
        if meta_rec:
            cands = meta.reorder(cands, meta_rec["family_order"])
            log(
                f"[meta] {meta_rec['n_records']} past runs; family order {meta_rec['family_order']}"
            )
        else:
            log(f"[meta] fewer than {meta.MIN_RECORDS} past {plugin.name} runs: default order")

    # Zero-cost proxies of the untrained candidates: measured against real training below; they
    # vote in the seed selection only with --seed-proxies (agent.md 16.1). At most 10% of the budget.
    clock.stage("proxies")
    zc, t_px = {}, time.time()  # the proxy stage gets 10% of the budget from ITS start
    px_limit = 0.1 * budget if clock_mode == "time" else float("inf")  # proxies train nothing
    for c in cands:
        if args.no_proxies or time.time() > t_px + px_limit:
            break
        torch.manual_seed(args.seed)
        zc[id(c)] = proxies.score(
            plugin.build_model(c, data["in_dim"], data["out_dim"]), data, seed=args.seed
        )
    clock.stage("seed_selection")
    zinp = plugin.zoo_input(data)
    if args.extra_specs and zinp:  # user- or AI-written architectures (JSON list of zoo specs)
        import json as _json

        rng_x = np.random.default_rng(args.seed)
        extra = [space._candidate(sp, zinp[0], zinp[1], data["out_dim"], zinp[2], plugin.zoo_train,
                                  rng_x, prof["max_params"], "user_spec")
                 for sp in _json.loads(Path(args.extra_specs).read_text())]  # fmt: skip
        extra = _apply_cost_model(plugin, data, [c for c in extra if c], args)
        log(f"[extra] {len(extra)} valid architectures from {args.extra_specs}")
        cands += extra
    adv_cmd, adv, adv_log = advisor.command(args.advisor, args.advisor_cmd), None, []
    if adv_cmd and zinp:
        adv = advisor.advise(
            adv_cmd, card, args.context, args.objective, cands, zinp[0], zinp[1], data["out_dim"],
            zinp[2], plugin.zoo_train, prof["max_params"], np.random.default_rng(args.seed),
            args.advisor_proposals, timeout=args.advisor_timeout,
        )  # fmt: skip
        if adv:
            n0 = len(cands)
            cands += _apply_cost_model(plugin, data, adv["proposals"], args)
            adv["scores"] = advisor.scores_from_ranking(
                len(cands), adv["ranking"] + list(range(n0, len(cands)))
            )
    sur = None
    if len(card) > 1 and args.surrogate_weight:  # zero-shot surrogate (ZAP) learned from past runs
        from . import surrogate

        past = (meta.load(args.meta_store) if args.meta_store else []) + (
            [] if args.no_builtin_meta else surrogate.builtin_records(plugin.name)
        )
        sur = surrogate.rank_candidates(past, plugin.name, card, cands)
        n_ds = len(surrogate.datasets_from_records(past, plugin.name))
        log(f"[surrogate] ZAP ranking learned from {n_ds} past datasets" if sur
              else "[surrogate] not enough past datasets")  # fmt: skip
    # Seed selection: data card + context prior, past runs, (optionally) the proxy vote
    port = None
    if args.meta_store:
        port = meta.portfolio(meta.load(args.meta_store), plugin.name, meta.features(prof)) or None
    use_px = args.seed_proxies and len(zc) == len(cands)
    goal = args.goal if args.goal != "accuracy" else {
        "params": "small", "flops": "small", "balanced": "balanced"}.get(args.objective, "accuracy")  # fmt: skip
    cands, seed_report = seeds.select(
        cands, card, args.seeds, args.context or "", goal, meta_rec, port,
        [zc[id(c)] for c in cands] if use_px else None,
        # the hand-written prior ranked real validation NEGATIVELY on 3 image sets (audit A6) and
        # lowered the learned ranking (A7): it only votes when nothing learned is available
        (0.0 if sur is not None and not args.context else 1.0, 1.0, 1.0 if use_px else 0.0),
        order=args.seed_order, seed=args.seed,
        surrogate_scores=sur, surrogate_weight=args.surrogate_weight,
        advice=adv["scores"] if adv else None, advice_weight=args.advisor_weight,
    )  # fmt: skip
    if len(zc) == len(cands) and len(cands) > 2:  # the vote and the prior are measured like proxies
        from .seeds import proxy_vote

        for c, v in zip(cands, proxy_vote([zc[id(c)] for c in cands]), strict=True):
            zc[id(c)]["vote"] = v
    for c in cands:  # the prior and the parameter count are measured for every candidate
        zc.setdefault(id(c), {"params": float(c.get("params") or 0)})["seed_prior"] = c[
            "seed_prior"
        ]
    for r in seed_report["rules_fired"]:
        log(f"[seeds] {r}")
    log(
        f"[seeds] {seed_report['kept']}/{seed_report['pool']} candidates, rankers {seed_report['rankers']}; "
        f"first: {[t['origin'] if t['origin'] != 'family' else t['family'] for t in seed_report['top'][:5]]}"
    )
    rank = functools.partial(
        objectives.order, objective=args.objective, cost=args.cost, tol=args.tolerance,
        primary=data["primary"], target=objectives.parse_target(args.target_cost), weight=args.cost_weight,
    )  # fmt: skip
    trace = {}
    clock.stage("search")
    t_search = clock.now()
    gens = args.evolve if any(c.get("spec") for c in cands) else 0
    gen0_deadline = t_search + (0.55 if gens else 1.0) * (search_deadline - t_search)
    if args.scheduler == "hyperband":
        runner, extra = search.run_hyperband, {}
    else:
        runner, extra = search.run_search, {"rungs": parse_rungs(args.rungs)}
    results = runner(
        data, cands, gen0_deadline, args.topk, plugin.build_model, folds=folds,
        cache=cache, trace=trace, rank=rank, rung_score=args.rung_score, **extra,
    )  # fmt: skip
    evolution = []
    seen = {zoo.signature(c["spec"]) for c in cands if c.get("spec")}
    # aging evolution (Real et al. 2019): population = the last P evaluated models, oldest first
    pop_size = args.evolve_population or max(len(trace.get("rung1", [])), 4)
    population = [cv for cv in trace.get("rung1", []) if cv[0].get("spec")][-pop_size:]
    if gens:
        clock.stage("evolution")
    for g in range(1, gens + 1):
        if clock.now() > search_deadline - (5 if clock_mode == "time" else 1) or not population:
            break
        # Aging evolution needs many children (Real et al. 2019); children that cannot reach the
        # second rung only add 4-epoch noise (audit A4: lost on test 5/5 at 150 epochs)
        need = args.evolve_pop * 12 * _seconds_per_epoch(results)
        if not clock.fits(need, search_deadline):
            log(f"[evolve] skipped: the remaining search budget cannot train {args.evolve_pop} "
                  "children to 12 epochs (raise --budget or lower --evolve-pop)")  # fmt: skip
            break
        S = args.tournament or max(2, len(population) // 4)
        pos = {i: p for p, i in enumerate(rank(population))}  # tournament fitness = objective rank
        kids = space.aging_children(
            [(c, -pos[i]) for i, (c, _) in enumerate(population)],
            args.evolve_pop,
            S,
            args.seed + g,
            prof["max_params"],
            plugin.zoo_train,
            seen,
        )
        parents = sorted(population, key=lambda cv: -cv[1])[:3]
        parents = [p for p, _ in parents]
        if adv_cmd and zinp:  # the advisor sees the results so far and may propose children
            res_tab = [{"id": f"c{i}", "val": round(v, 4)} for i, (_, v) in enumerate(population)]
            a2 = advisor.advise(
                adv_cmd, card, args.context, args.objective, [c for c, _ in population], zinp[0],
                zinp[1], data["out_dim"], zinp[2], plugin.zoo_train, prof["max_params"],
                np.random.default_rng(args.seed + g), args.advisor_proposals, results=res_tab,
                timeout=args.advisor_timeout,
            )  # fmt: skip
            if a2:
                kids += a2["proposals"]
                adv_log.append({"generation": g, "rationale": a2["rationale"],
                                "proposals": len(a2["proposals"])})  # fmt: skip
        kids = _apply_cost_model(
            plugin, data, kids, args
        )  # children are costed and filtered like the rest
        if not kids:
            break
        seen |= {zoo.signature(k["spec"]) for k in kids}
        gen_deadline = clock.now() + (search_deadline - clock.now()) / (gens - g + 1)
        sub = {}
        log(
            f"[evolve] generation {g}: {len(kids)} children of {[p['family'] for p in parents[:3]]}"
        )
        res = search.run_search(
            data,
            kids,
            gen_deadline,
            args.topk,
            plugin.build_model,
            folds=folds,
            cache=cache,
            trace=sub,
            rank=rank,
            rung_score=args.rung_score,
            rungs=parse_rungs(args.rungs),
        )
        results = results + res
        trace.setdefault("failed", []).extend(sub.get("failed", []))
        population = (population + sub.get("rung1", []))[-pop_size:]  # the oldest die
        best = max((v for _, v in sub.get("rung1", [])), default=None)
        evolution.append({"generation": g, "children": len(kids), "best_rung1_val": best})
    if not results:
        failed = trace.get("failed", [])
        if failed:
            raise CliError(f"no valid candidate: all {len(failed)} candidates failed or diverged "
                           "(see the [search] lines above); check the data, or lower --per-family / --zoo",
                           EXIT_NO_CANDIDATE)  # fmt: skip
        raise CliError(f"the budget ({args.budget}) ended before any candidate finished training, so "
                       f"there is no Top-1; raise --budget (try {_suggest_budget(args.budget)}) or "
                       "lower --zoo / --per-family / --seeds", EXIT_BUDGET)  # fmt: skip
    if len({r["epochs"] for r in results}) > 1:  # never rank 4-epoch against 12-epoch models
        clock.stage("equalize")
        results = search.equalize(results, folds, plugin.build_model, deadline, cache=cache)
    clock.stage("runs")  # measure the spread of the best models instead of estimating it
    results = search.more_runs(
        results, folds, plugin.build_model, deadline, top=2 * args.topk, cache=cache
    )
    clock.stage("hparams")
    log("[hparams] estimating lr / batch size / weight decay for the finalists")
    results = hparams.refine(
        results, data, plugin.build_model, deadline, log=log, folds=folds, cache=cache,
        mode=args.hparams,
    )  # fmt: skip
    search.annotate_noise(results, data)
    results = search.final_order(results, rank if args.objective != "accuracy" else None)
    search.assign_groups(results, ordered=True)
    top_ep = results[0]["epochs"]
    entries = [(r["cfg"], r["val_mean"]) for r in results if r["epochs"] == top_ep]
    chosen = search.select_topk(results, args.topk)
    n_trained = len(trace.get("rung1", []))
    extras = {"warnings": _warnings(data, chosen, trace.get("failed", []))}
    if test_optimistic and len(folds) > 1:
        extras["warnings"].append("Optimistic test numbers: the extra splits of this data type re-split all rows, "
                                  "so some test rows were used to select the architecture and epochs. "
                                  "The beats-reference verdict does not use them (needs a single split).")  # fmt: skip
    extras["search_coverage"] = {"candidates": len(cands), "trained": n_trained,
                                 "top_k_requested": args.topk, "top_k_exported": len(chosen)}  # fmt: skip
    if n_trained < max(3, len(cands) // 4):
        extras["warnings"].append(f"Only {n_trained} of {len(cands)} candidates could be trained within the budget; "
                                  "raise --budget, or lower --zoo / --per-family, or use --seeds N.")  # fmt: skip
    if len(chosen) < args.topk:
        extras["warnings"].append(f"Only {len(chosen)} of the {args.topk} requested models could be exported "
                                  "(too few trained candidates).")  # fmt: skip
    if trace.get("failed"):
        extras["failed_candidates"] = trace["failed"]
    for w in extras["warnings"]:
        log(f"[warning] {w}")
    front = objectives.pareto_front(entries, "flops" if args.objective == "flops" else args.cost)
    extras["objective"] = {
        "objective": args.objective, "cost": args.cost, "tolerance": args.tolerance,
        "target_cost": args.target_cost, "cost_weight": args.cost_weight,
        "pareto_front": sorted(
            ({"family": results[i]["cfg"]["family"], "val_mean": round(results[i]["val_mean"], 5),
              "params": results[i]["cfg"].get("params"), "flops": results[i]["cfg"].get("flops")}
             for i in front), key=lambda r: r["params"] or 0),
    }  # fmt: skip
    if args.objective != "accuracy":
        log(f"[objective] {args.objective}: top-1 {chosen[0]['cfg']['family']} "
              f"val={chosen[0]['val_mean']:.4f} params={chosen[0]['cfg'].get('params'):,}; "
              f"Pareto front has {len(front)} models")  # fmt: skip
    if zoo_cands or evolution:
        extras["module_zoo"] = {
            "initial_candidates": len(zoo_cands),
            "evolution": evolution,
            "top_origins": [c["cfg"].get("origin", "legacy family") for c in chosen],
            "ops_registered": len(zoo.OPS),
        }
    if meta_rec:
        extras["meta_recommendation"] = meta_rec
    if adv_cmd:  # reported even when a call failed, so the user sees what the advisor did
        extras["ai_advisor"] = {
            "command": adv_cmd.split()[0],
            "seed_selection": None if adv is None else {
                k: adv[k] for k in ("rationale", "dropped_ids", "invalid_proposals")
            } | {"proposals": len(adv["proposals"])},
            "evolution": adv_log,
            "top1_from_advisor": chosen[0]["cfg"].get("origin") == "ai_advisor",
        }  # fmt: skip
    extras["seed_selection"] = {**seed_report, "data_card": card, "context": args.context or "",
                                "goal": goal, "portfolio": port, "scheduler": args.scheduler}  # fmt: skip
    if args.meta_store:
        rec = meta.make_record(
            plugin.name, prof, trace.get("rung1", []), Path(args.data).name,
            card=card if len(card) > 1 else None, epochs=trace.get("rung1_epochs"),
        )  # fmt: skip
        if rec:
            meta.append(args.meta_store, rec)
            log(f"[meta] stored this run in {args.meta_store}")
    pairs = [(zc[id(c)], val) for c, val in trace.get("rung1", []) if id(c) in zc]
    if len(pairs) >= 3:
        rep = proxies.correlation_report(
            *map(list, zip(*pairs, strict=True)), trace["rung1_epochs"]
        )
        extras["zero_cost_proxies"] = rep
        shown = {k: v["spearman"] for k, v in rep["proxies"].items()}
        log(f"[proxies] Spearman with rung-1 validation (n={len(pairs)}): {shown}")
    if cache and cache.hits:
        log(f"[cache] reused {cache.hits} finished runs from {cache.path}")
    clock.stage("export")
    extras["budget"] = _budget_report(
        args.budget, clock_mode, budget, time.time() - t_wall, n_threads
    )
    artifacts = {"notebook": None, "latex": None}
    v = export.export(
        args.out,
        plugin,
        data,
        prof,
        chosen,
        ref,
        args.seed,
        extras=extras,
        test_optimistic=test_optimistic and len(folds) > 1,
    )
    try:  # notebook + block diagrams: a convenience, must never fail a finished run
        from . import notebook

        src = {k: getattr(args, k, None) for k in ("data", "gt", "target", "cube_key", "gt_key")}
        notebook.write(args.out, src, log=log)
        artifacts["notebook"] = str(Path(args.out) / "baselines.ipynb")
    except Exception as e:  # noqa: BLE001
        log(f"[notebook] not written: {type(e).__name__}: {e}")
    if getattr(args, "papers", None):
        from . import paper

        clock.stage("papers")
        paper.compare(
            args.papers, args.out, plugin, data, folds, chosen, args.paper_recipe, args.paper_epochs
        )
    try:  # LaTeX table for the paper: a convenience, must never fail a finished run
        from . import latex

        artifacts["latex"] = str(latex.write(args.out))
        log(f"[latex] {artifacts['latex']}")
    except Exception as e:  # noqa: BLE001
        log(f"[latex] not written: {type(e).__name__}: {e}")
    spent = f"{clock.now() - t0:.0f} epochs, " if clock_mode == "work" else ""
    log(f"[done] {spent}{time.time() - t_wall:.0f}s  -> {args.out}/leaderboard.md")
    log(
        f"[verdict] beats_reference={v['beats_reference']} "
        f"val_margin={v['val_margin']} test_margin={v['test_margin']}"
    )
    if result is not None:
        board = json.loads((Path(args.out) / "leaderboard.json").read_text())
        result.update({
            "out": str(args.out), "leaderboard": str(Path(args.out) / "leaderboard.json"),
            "leaderboard_md": str(Path(args.out) / "leaderboard.md"), "top_k": board["top_k"],
            "beats_reference": bool(v["beats_reference"]), "warnings": extras["warnings"],
            "artifacts": artifacts,
        })  # fmt: skip
    return 0


def parse_rungs(text: str) -> tuple[int, ...]:
    """'4,12,30' -> (4, 12, 30): strictly increasing positive epoch counts."""
    try:
        r = tuple(int(x) for x in str(text).split(","))
    except ValueError:
        raise SystemExit(f"--rungs {text!r}: comma-separated epoch counts, e.g. 4,12,30") from None
    if not r or r[0] < 1 or any(b <= a for a, b in itertools.pairwise(r)):
        raise SystemExit(f"--rungs {text!r}: epoch counts must be positive and increasing")
    return r


def run_script(path: str, argv: list[str]) -> int:
    """`python <path> <argv>` inside this process: the script's folder first on sys.path, its own
    argv and __main__, its exit code. The installed program (PyInstaller) has no separate python."""
    import runpy
    from pathlib import Path

    script = Path(path).resolve()
    if not script.is_file():
        print(f"run-script: no such file {path}", file=sys.stderr)
        return 2
    old_argv, old_path = sys.argv[:], sys.path[:]
    sys.argv = [str(script), *argv]
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv, sys.path[:] = old_argv, old_path
    return 0


def selfcheck() -> int:
    """Prove the installation works: design Top-1 on a tiny synthetic CSV, check the package files."""
    import json
    import tempfile
    from pathlib import Path

    from .cli_tools import make_synthetic_csv

    with tempfile.TemporaryDirectory() as tmp:
        csv, out = make_synthetic_csv(Path(tmp) / "selfcheck.csv"), Path(tmp) / "out"
        argv = ["design", "--data", str(csv), "--target", "y", "--budget", "30s", "--topk", "1"]
        rc = main([*argv, "--per-family", "1", "--zoo", "4", "--evolve", "0", "--out", str(out)])
        board = json.loads((out / "leaderboard.json").read_text())
        pkg = next(out.glob("top1_*"))
        ok = (
            rc == 0
            and bool(board["top_k"])
            and all((pkg / f).exists() for f in ("model.py", "train.py"))
        )
    print(f"selfcheck {'OK' if ok else 'FAILED'} (dlnet {__version__})")
    return 0 if ok else 1


def advisor_presets():
    from .advisor import PRESETS

    return PRESETS


def _paper(args) -> int:
    import json
    from pathlib import Path

    from . import paper

    if args.action == "import":
        from . import paper_import

        need = [k for k in ("official_root", "repo", "commit", "entry", "dims", "name", "out", "classes")
                if not getattr(args, k)]  # fmt: skip
        if need:
            raise SystemExit(
                "paper import needs " + ", ".join("--" + k.replace("_", "-") for k in need)
            )
        off = {"repo": args.repo, "commit": args.commit, "entry": args.entry}
        if json.loads(args.init_args):
            off["init_args"] = json.loads(args.init_args)
        dims = [int(x) for x in args.dims.split(",")]
        try:
            text = paper_import.draft(
                off, args.official_root, args.kind, dims, args.name, args.classes, out_path=args.out
            )
        except paper_import.ImportUnsupported as e:
            print(f"[paper] cannot draft a card: {e}\n        use the authors' class as it is: a card with "
                  "`official` and no `architecture` (fidelity level A), or write the network by hand")  # fmt: skip
            return 1
        Path(args.out).write_text(text, encoding="utf-8")
        r = paper.check(paper.load(args.out))
        print(f"[paper] {args.out}: {len(r['nodes'])} nodes, {r.get('params')} parameters; "
              f"now run: dlnet paper verify {args.out} --official-root {args.official_root}")  # fmt: skip
        return 0 if r["ok"] else 1
    if not args.cards:
        raise CliError("give at least one card file (.yaml/.json)")
    bad, reports = 0, []
    for path in args.cards:
        try:
            card = paper.load(path)
            if args.action == "check":
                r = paper.check(card, args.classes)
                reports.append(r)
                if args.json:
                    bad += not r["ok"]
                    continue
                print(f"[paper] {r['name']}: level {r['level']}, parameters {r.get('params')}"
                      + (f" (paper {r['reported_params']:,}, {r['params_diff']:+.1%})" if r.get("reported_params") else ""))  # fmt: skip
                for n in r["nodes"]:
                    print(f"    {n['id']:<16} -> {n['kind']} {n['shape']}")
                for issue in r["issues"]:
                    print(f"  problem: {issue}")
                bad += not r["ok"]
            elif args.action == "build":
                if not (args.out or args.into):
                    raise SystemExit("paper build needs --out DIR or --into <DLNet output folder>")
                paper.build(card, args.out, args.into, args.classes)
            else:
                if not args.official_root:
                    raise SystemExit(
                        "paper verify needs --official-root (a checkout of the authors' repository)"
                    )
                r = paper.verify(card, args.official_root)
                print(f"[paper] {r['paper']}: level {r['level']}, parameters {r['params_card']:,} vs "
                      f"{r['params_official']:,}, max |diff| {r.get('max_abs_diff')}  {r.get('note', '')}")  # fmt: skip
                bad += r["level"] != "B"
        except paper.CardError as e:
            print(f"[paper] {path}: {e}", file=sys.stderr if args.json else sys.stdout)
            bad += 1
    if args.json and args.action == "check":
        from .jsonsafe import dumps

        print(dumps(reports, indent=2))
    return 1 if bad else 0


def _design_args(d, plugins) -> None:
    """Options of `design`, shared with `plan` (which estimates the same run without training)."""
    from .cli_util import add_device_options, budget_arg, env_default, positive_int

    g = d.add_argument_group("Data")
    g.add_argument(
        "-d", "--data", required=True,
        help="data file: .csv/.tsv (tabular, needs --target), .mat/.npy/.npz cube (hsi), or an .npz "
        "with X, y (images, masks, series, graphs, recommendation; see doc/user-guide.md)",
    )  # fmt: skip
    g.add_argument(
        "--plugin", default="auto",
        help="auto | tabular | hsi | image_classification (image) | image_segmentation (segmentation) | "
        "image_reconstruction (autoencoder) | timeseries | graph | recsys | "
        "hsi_sr (hyperspectral super-resolution)",
    )  # fmt: skip
    g.add_argument("--cv-splits", type=int, default=0,
                   help="rank finalists on this many different splits (0 = plugin default; 1 = off)")  # fmt: skip
    g.add_argument(
        "--seed", type=int, default=0, help="random seed (split, sampling, initialisation)"
    )
    g.add_argument("-o", "--out", default=env_default("DLNET_OUT", "dlnet_out"),
                   help="output folder: leaderboard + one package per baseline (env DLNET_OUT)")  # fmt: skip
    g.add_argument("--no-cache", action="store_true", help="do not reuse finished runs of --out")
    g.add_argument("--json", action="store_true",
                   help="print the result as JSON on stdout (progress goes to stderr)")  # fmt: skip

    g = d.add_argument_group("Budget and hardware")
    g.add_argument("-b", "--budget", type=budget_arg, default=env_default("DLNET_BUDGET", "5m"),
                   help="budget of the whole run: " + BUDGET_HELP + " (env DLNET_BUDGET)")  # fmt: skip
    g.add_argument(
        "-k", "--topk", type=positive_int, default=3, help="number of exported baselines"
    )
    add_device_options(g)
    g.add_argument(
        "--threads", type=int, default=0,
        help="CPU threads for torch, BLAS and OpenMP (0 = auto: free CPUs; fix it for identical reruns)",
    )  # fmt: skip
    g.add_argument(
        "--max-flops", help="drop candidates above this many forward FLOPs per sample, e.g. 50M"
    )
    g.add_argument(
        "--max-vram", help="drop candidates above this estimated training VRAM in MB, e.g. 4000"
    )
    g.add_argument("--max-params", help="drop candidates with more parameters, e.g. 500k")

    g = d.add_argument_group("Search")
    g.add_argument(
        "--per-family", type=int, default=8, help="random configurations per model family"
    )
    g.add_argument("--zoo", type=int, default=12, help="architectures from the module zoo (presets + random)")  # fmt: skip
    g.add_argument("--no-zoo-presets", action="store_true", help="random zoo architectures only")
    g.add_argument("--zoo-width", type=int, default=16, help="base width of the zoo presets")
    g.add_argument(
        "--evolve", type=int, default=1, help="generations of mutation/crossover (0 = off)"
    )
    g.add_argument("--evolve-pop", type=int, default=8, help="children per generation")
    g.add_argument("--evolve-population", type=int, default=0,
                   help="aging-evolution population (0 = rung 1 size)")  # fmt: skip
    g.add_argument(
        "--tournament", type=int, default=0, help="tournament size S (0 = population / 4)"
    )
    g.add_argument(
        "--scheduler", default="sh", choices=["sh", "hyperband"],
        help="sh: one successive-halving bracket (4/12/30 epochs) | hyperband: Li et al. 2018",
    )  # fmt: skip
    g.add_argument(
        "--rung-score", default="val", choices=["val", "tse", "val+tse"],
        help="how successive halving ranks a rung before the cut: val (validation score), tse (training "
        "speed estimate, Ru et al. 2021), val+tse (Borda of both); see doc/algorithms.md",
    )  # fmt: skip
    g.add_argument(
        "--rungs", default="4,12,30",
        help="epochs at the end of each successive-halving rung, e.g. 1,4,12,30 (a 1-epoch screening "
        "rung, best with --rung-score tse); scheduler sh only",
    )  # fmt: skip
    g.add_argument(
        "--seeds", type=int, default=0,
        help="keep only this many seed architectures (data-aware ranking); 0 = keep all, ranked",
    )  # fmt: skip
    g.add_argument("--seed-proxies", action="store_true",
                   help="let the zero-cost proxy vote (synflow, naswot, snip) rank the seeds too")  # fmt: skip
    g.add_argument(
        "--seed-order", default="data", choices=["data", "random"],
        help="random = control arm that keeps --seeds candidates at random (for measuring the selector)",
    )  # fmt: skip
    g.add_argument("--no-proxies", action="store_true", help="skip the zero-cost proxy report")
    g.add_argument("--surrogate-weight", type=float, default=1.0,
                   help="weight of the zero-shot ZAP surrogate in the seed ranking (0 = off)")  # fmt: skip
    g.add_argument("--no-builtin-meta", action="store_true",
                   help="do not use the meta-dataset shipped with DLNet for the surrogate (image classification)")  # fmt: skip
    g.add_argument("--meta-store", help="JSONL file of past runs: used to order the families, and this run is appended")  # fmt: skip
    g.add_argument(
        "--extra-specs", help="JSON file with a list of zoo specs to add to the candidates"
    )
    g.add_argument(
        "--recipe", default="modern", choices=["modern", "plain"],
        help="training recipe: modern = image augmentation (shifts, flips for colour) + label smoothing 0.1",
    )  # fmt: skip
    g.add_argument(
        "--hparams", default="auto", choices=["auto", "on", "off"],
        help="lr/batch/wd estimation: auto = only for finalists run >= 2 times (noise measurable)",
    )  # fmt: skip

    g = d.add_argument_group("Objective")
    g.add_argument(
        "--objective", default="accuracy", choices=["accuracy", "params", "flops", "balanced", "pareto"],
        help="accuracy: best validation | params/flops: smallest model within --tolerance of the best | "
        "balanced: MnasNet reward acc*(cost/T)^w | pareto: non-dominated (accuracy, cost) first",
    )  # fmt: skip
    g.add_argument("--goal", default="accuracy", choices=["accuracy", "small", "balanced"],
                   help="seed-selection bias (default: follows --objective)")  # fmt: skip
    g.add_argument(
        "--cost", default="params", choices=["params", "flops"], help="cost used by balanced/pareto"
    )
    g.add_argument(
        "--tolerance", type=float, default=0.01,
        help="params/flops: allowed score loss vs the best (absolute for accuracy-like scores in "
        "[0, 1]; a fraction of the best score for RMSE, PSNR and other unbounded scores)",
    )  # fmt: skip
    g.add_argument("--target-cost", help="balanced: target cost T, e.g. 200k params (default: pool median)")  # fmt: skip
    g.add_argument("--cost-weight", type=float, default=-0.07, help="balanced: exponent w (MnasNet: -0.07)")  # fmt: skip

    g = d.add_argument_group("Advisor and papers")
    g.add_argument(
        "--context",
        help='task context in words, e.g. "medical CT, small lesions" or "mobile, real-time"',
    )
    g.add_argument(
        "--advisor", choices=sorted(advisor_presets()),
        help="optional AI advisor CLI that ranks seeds and proposes architectures (doc/ai-advisor.md)",
    )  # fmt: skip
    g.add_argument(
        "--advisor-cmd", help='custom advisor command; prompt on stdin or "{prompt_file}"'
    )
    g.add_argument(
        "--advisor-weight", type=float, default=1.0, help="weight of the advisor ranking"
    )
    g.add_argument(
        "--advisor-proposals", type=int, default=3, help="new architectures asked per call"
    )
    g.add_argument("--advisor-timeout", type=float, default=120.0, help="seconds per advisor call")
    g.add_argument(
        "--papers", nargs="+",
        help="paper cards (files or folders) to train on this data with the same protocol as the top-1 "
             "(after the search, outside --budget); adds a 'Paper baselines' table and their packages",
    )  # fmt: skip
    g.add_argument("--paper-recipe", action="store_true",
                   help="also train every paper card once with its authors' recipe (card `training`)")  # fmt: skip
    g.add_argument("--paper-epochs", type=int, default=100, help="epoch cap of --paper-recipe")

    g = d.add_argument_group("Plugin options (each applies to its own data type)")
    for p in plugins._registry().values():
        p.add_arguments(g)


def build_parser() -> argparse.ArgumentParser:
    """Every command and option of the CLI (also read by `dlnet ui`, dlnet/cli_schema.py)."""
    from . import gan_run, plugins, unfold_run

    ap = argparse.ArgumentParser(
        prog="dlnet",
        description="DLNet: give it a dataset, get a ranked Top-K of standalone PyTorch baselines.",
        epilog="Start with `dlnet quickstart` (offline, about a minute) or `dlnet doctor`; "
        "`dlnet <command> -h` shows the options of one command. Exit codes: 0 ok, 1 check failed, "
        "2 usage/input error, 3 data error, 4 no valid candidate, 5 budget exhausted.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"dlnet {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="<command>")
    from . import cli_tools

    cli_tools.add_parsers(sub)
    sub.add_parser(
        "selfcheck",
        help="verify the installation end to end (about 20 seconds; `doctor` is the richer check)",
    )
    unfold_run.add_parser(sub)
    gan_run.add_parser(sub)
    from . import mcp_http

    mcp_http.add_parser(sub)
    from . import mcp_cli

    mcp_cli.add_parser(sub)
    from . import colab_cli, env_cli, selfmanage_cli, sweep_cli, trials_cli

    trials_cli.add_parser(sub)
    sweep_cli.add_parser(sub)
    env_cli.add_parser(sub)
    selfmanage_cli.add_parser(sub)
    colab_cli.add_parser(sub)
    from . import ui_server

    ui_server.add_parser(sub)
    zp = sub.add_parser("zoo", help="list every module of the zoo with kinds, tags and sources")
    zp.add_argument("--json", action="store_true", help="print the modules as JSON")
    rs = sub.add_parser(
        "run-script",
        help="run a Python script of an output package (train.py, predict.py) with DLNet's own "
        "interpreter: what `python script.py` is for the installed DLNet program",
    )
    rs.add_argument("script")
    rs.add_argument("script_args", nargs=argparse.REMAINDER, default=[])
    nb = sub.add_parser(
        "notebook",
        help="write baselines.ipynb (Jupyter / Colab: train, compare, reuse) and block diagrams for an output folder",
    )
    nb.add_argument("out", help="DLNet output folder (holds leaderboard.json)")
    nb.add_argument("--data", required=True, help="the data file of the run")
    for opt, what in (("--gt", "ground-truth file (hsi)"), ("--target", "target column (tabular)"),
                      ("--cube-key", "array name of the cube (hsi)"),
                      ("--gt-key", "array name of the ground truth (hsi)")):  # fmt: skip
        nb.add_argument(opt, help=f"the run's {what}")
    nb.add_argument("--git-url", default="", help="repository to clone on Colab (optional)")
    nb.add_argument("--git-subdir", default="", help="the output folder inside that repository")
    pp = sub.add_parser(
        "paper",
        help="a published network from a card (YAML): check it, build its package, verify it against the authors' code",
    )
    pp.add_argument(
        "action", choices=["check", "build", "verify", "import"], help="what to do with the card(s)"
    )
    pp.add_argument("cards", nargs="*", default=[], help="card files (.yaml / .json)")
    pp.add_argument("--json", action="store_true", help="[check] print the reports as JSON")
    pp.add_argument("--repo", help="[import] the authors' repository (URL)")
    pp.add_argument("--commit", help="[import] the commit of the checkout")
    pp.add_argument("--entry", help="[import] path/to/file.py:ClassName of the model")
    pp.add_argument("--init-args", default="{}", help="[import] JSON of the constructor arguments")
    pp.add_argument("--kind", default="map", help="[import] input kind (map, ser, vec, ...)")
    pp.add_argument("--dims", help="[import] input shape without the batch, e.g. 3,224,224")
    pp.add_argument("--name", help="[import] name of the network (paper.name)")
    pp.add_argument("--out", help="[build] folder for the package(s)")
    pp.add_argument(
        "--into", help="[build] a DLNet output folder: same data, train.py, joins its notebook"
    )
    pp.add_argument(
        "--classes", type=int, help="[check/build] number of outputs if the card has no `classes`"
    )
    pp.add_argument(
        "--official-root", help="[verify] checkout of the authors' repository at the card's commit"
    )
    sa = sub.add_parser(
        "standalone",
        help="rewrite model.py of exported packages as plain PyTorch source (no zoo/ folder)",
    )
    sa.add_argument("packages", nargs="+", help="package folders (each holds config.yaml)")
    ex = "examples:\n  dlnet design -d data.csv -t label -b 10m -k 3 -o runs/a\n  dlnet design -d cube.mat --gt gt.mat --budget 1h30m\n  dlnet design -d data.csv -t y --budget 400ep --json > result.json   # progress on stderr\n\nexit codes: 0 ok, 2 usage/input error, 3 data error, 4 no valid candidate, 5 budget exhausted"
    rf = argparse.RawDescriptionHelpFormatter
    d = sub.add_parser("design", help="propose Top-K deep learning baselines for a dataset",
                       epilog=ex, formatter_class=rf)  # fmt: skip
    _design_args(d, plugins)
    pl = sub.add_parser(
        "plan",
        help="estimate a design run before starting it: candidates, time, papers, the score to beat "
        "(no network is trained beyond one timing step each)",
        epilog="examples:\n  dlnet plan -d data.csv -t label -b 10m\n  dlnet plan -d data.csv -t label --json | jq .seconds_total",
        formatter_class=rf,
    )
    _design_args(pl, plugins)
    pl.add_argument("--save", help="also write the plan as JSON to this file")
    lx = sub.add_parser(
        "latex", help="write results.tex (booktabs table of Top-K, reference, papers) for a run"
    )
    lx.add_argument("out", help="DLNet output folder (holds leaderboard.json)")
    lx.add_argument(
        "--json", action="store_true", help="print {path, tex} as JSON instead of the table"
    )
    return ap


def main(argv=None) -> int:
    try:
        return _main(argv)
    except CliError as e:  # the message AND the exit code (dlnet/cli_util.py): printed once
        print(f"dlnet: error: {e.message}", file=sys.stderr)
        raise


def _main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd is None:
        from . import cli_tools

        return cli_tools.welcome()
    if args.cmd in ("quickstart", "doctor", "info", "completion"):
        from . import cli_tools

        return cli_tools.run(args)
    if args.cmd in ("design", "plan"):
        from . import cli_tools

        cli_tools.check_design_inputs(args)  # before any startup noise
    if args.cmd == "paper":
        return _paper(args)
    if args.cmd == "plan":
        from . import plan

        return plan.run(args)
    if args.cmd == "latex":
        return _latex(args)
    if args.cmd == "notebook":
        from . import notebook

        _need_leaderboard(args.out)
        notebook.refresh_support(args.out)
        src = {"data": args.data, "gt": args.gt, "target": args.target, "cube_key": args.cube_key,
               "gt_key": args.gt_key}  # fmt: skip
        notebook.write(args.out, src, args.git_url, args.git_subdir, log=log)
        return 0
    if args.cmd == "standalone":
        from . import standalone

        done = [standalone.convert(p) for p in args.packages]  # convert every package, then report
        return 0 if all(done) else 1
    if args.cmd == "zoo":
        from . import zoo

        if args.json:
            from .jsonsafe import dumps

            rows = [{"op": n, "in_kinds": list(o.kin), "out": o.kout or "same",
                     "tags": sorted(o.tags), "source": o.source} for n, o in sorted(zoo.OPS.items())]  # fmt: skip
            print(dumps(rows, indent=2))
        else:
            print(zoo.describe())
        return 0
    if args.cmd == "run-script":
        return run_script(args.script, args.script_args)
    return _dispatch_rest(args)


def _need_leaderboard(out: str) -> None:
    from pathlib import Path

    if not (Path(out) / "leaderboard.json").is_file():
        raise CliError(f"{out}: no leaderboard.json here; run `dlnet design ... --out {out}` first")


def _latex(args) -> int:
    from . import latex

    _need_leaderboard(args.out)
    path = latex.write(args.out)
    if args.json:
        from .jsonsafe import dumps

        print(dumps({"path": str(path), "tex": path.read_text(encoding="utf-8")}, indent=2))
    else:
        print(path.read_text(encoding="utf-8"), end="")
    return 0


def _dispatch_rest(args) -> int:
    from . import colab_cli, env_cli, gan_run, sweep_cli, trials_cli, ui_server, unfold_run

    if args.cmd == "ui":
        return ui_server.run(args)
    if args.cmd == "mcp":
        from . import mcp_cli

        return mcp_cli.run(args)
    if args.cmd == "serve":
        from . import mcp_http

        return mcp_http.run(args)
    if args.cmd == "trials":
        return trials_cli.run(args)
    if args.cmd == "sweep":
        return sweep_cli.run(args)
    if args.cmd == "env":
        return env_cli.run(args)
    if args.cmd in ("update", "uninstall"):
        from . import selfmanage_cli

        return selfmanage_cli.run(args)
    if args.cmd == "colab":
        return colab_cli.run(args)
    if args.cmd == "unfold":
        return unfold_run.run(args)
    if args.cmd == "gan":
        return gan_run.run(args)
    return selfcheck() if args.cmd == "selfcheck" else design(args)


if __name__ == "__main__":
    raise SystemExit(main())
