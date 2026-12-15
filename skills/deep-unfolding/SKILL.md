---
name: deep-unfolding
description: Add or fix deep unfolding networks (LISTA, ...) for inverse problems with a forward model, and compare honestly against the original iterative algorithm.
triggers: unfolding, unrolling, LISTA, ISTA, FISTA, ADMM, inverse problem, forward model, sparse recovery
---
# Deep unfolding (agent.md §5)

1. Code: `dlnet/unfold.py` (solver and network, depends only on torch, copied into the exported package as `model.py`), `dlnet/unfold_run.py` (the `dlnet unfold` command, leaderboard, package).
2. Follow the `implement-standard-algorithm` skill: read the paper in `ref/05_*`, write the equations in the docstring, mark the parts that are "not cross-checked".
3. A mandatory invariant with a test: the **untrained** network must equal exactly K iterations of the original iterative algorithm (initialized from the algorithm's parameters). This way every improvement comes from learning.
4. Fair comparison: the iterative algorithm runs for **the same number of iterations K**, with hyperparameters (λ) tuned on validation; conclude on test; "win" when the network's mean + std is lower than the best classical solver.
5. Measure: `python scripts/bench_unfold.py`. Record the table in `agent.md` §5 and `CHANGELOG.md`, stating clearly whether the data is synthetic or real.
6. Adding a new solver (ADMM, AMP): add the iteration function + a matching `nn.Module` class + the invariant test from item 3 + a line in the comparison table of `unfold_run.run`.
