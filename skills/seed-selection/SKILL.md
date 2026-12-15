---
name: seed-selection
description: Analyze image-data features (data card), use the problem context and standard algorithms (Borda, Auto-sklearn 2.0 portfolio, proxy vote, Hyperband, aging evolution) to choose seed architectures; add/fix rules and measure whether they help.
triggers: seed, data card, datacard, meta-feature, context, hyperband, aging evolution, regularized evolution, portfolio, borda, select architecture
---
# Choosing seeds from the data (agent.md §16.5)

1. **Use**: `python -m dlnet design --data X.npz --context "medical CT, small lesions" --seeds 12 [--scheduler hyperband] [--meta-store runs.jsonl] [--seed-proxies]`. The log prints `[datacard]` (features), `[seeds]` (rules that fired, number kept). `leaderboard.json` has a `seed_selection` block (data card, rules, ranking).
2. **Data features** are in `dlnet/datacard.py`: each feature has its formula and source in the docstring; anything from memory is stated explicitly. When adding a new feature, add a closed-form test to `tests/test_seeds.py` (e.g. 1/f noise must give slope ≈ 2).
3. **Architecture traits** are read from the modules in the spec (`seeds.OP_TRAITS`). New zoo op: add a row to `OP_TRAITS`, otherwise the selector does not know when it is useful.
4. **Rules** (`seeds.trait_weights`, `seeds.CONTEXT`) are DLNet heuristics, and each rule prints its reason. Do not add a rule without running `scripts/bench_seeds.py` before and after; record the numbers in `agent.md` §16.5.
5. **Standard algorithms**: rank aggregation by weighted Borda; meta-learning: kNN (Feurer 2015) + greedy portfolio (Auto-sklearn 2.0, Algorithm 1); proxy: majority vote (Abdelfattah 2021) of synflow/naswot/snip, ZiCo per the official code; training schedule: Hyperband (Li 2018, Algorithm 1, deviation from Table 1 recorded); evolution: aging evolution (Real 2019, Algorithm 1, tournament S). When changing a formula, follow the `implement-standard-algorithm` skill.
6. **Measure**: `python scripts/bench_seeds.py --data a.npz b.npz --budget 120s --n 10 --reps 2`: compares `all` / `random` / `data` / `data_hb` at the same budget, with the Spearman of the prior and the proxies against round-1 validation. The selector may only be enabled by default (`--seeds` > 0) when `data` beats `random` stably across datasets and seeds.
7. **ZAP surrogate** (`dlnet/surrogate.py`): learns from a meta-store with per-candidate results (`design --meta-store` writes it automatically, or `scripts/build_meta.py`). Evaluate with `python scripts/bench_surrogate.py --store meta.jsonl` (leave-one-dataset-out, compared with kNN, prior, parameter count, random) before changing the default weights.
