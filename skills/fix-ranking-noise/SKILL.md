---
name: fix-ranking-noise
description: Make the Top-K ranking stable when validation is small or noisy (step 1 is implemented - `--cv-splits`; steps 2 and 3 are still a plan).
triggers: ranking, noise, cross-validation, seeds, block, unstable, top-k
---
# Noisy ranking

Known state (`agent.md` §9 items 7, 8): block splitting leaves validation with only a few blocks, so the val top1 can rank only 3rd on test (Pavia: 0.859 vs 0.886). The standard deviation across seeds does not reflect this noise.

Already done (v0.2.0): `--cv-splits K` (`dlnet/design_run.py` creates K splits, `search.eval_runs` runs the i-th run with seed i on split i, `export.mean_reference` averages the baselines). When changing this part, keep the test `test_finalists_are_ranked_on_several_splits`.

Remaining plan:
1. For `block`: repeat the block selection (several `seed`s allow the split), train the remaining candidates in the final round on K different block partitions, rank by mean and deviation.
2. Choose class-balanced blocks so that every class is present in train and test (currently only up to 300 random attempts are tried).
3. Use a noise threshold based on the number of validation samples and the number of partitions, instead of the standard deviation across seeds. Group candidates that cannot be told apart into an "indistinguishable group" (already in export).
4. Tests: build a small problem with a known ranking, check that the ranking is stable across seeds; check there is no leakage between folds.
5. Update `agent.md` §9, §12.3 and the time cost (K training runs increase time: recompute the budget).
