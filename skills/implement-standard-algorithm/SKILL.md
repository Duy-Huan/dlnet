---
name: implement-standard-algorithm
description: Add or fix network-quality / hyperparameter estimators following the standard algorithm in ref/optimazeDL, without inventing formulas.
triggers: zero-cost proxy, synflow, snip, grasp, zico, naswot, hyperparameter, learning rate, batch size, weight decay, hyperband, estimator
---
# Implement the standard algorithm (agent.md §16)

1. Open `ref/optimazeDL/README.md`, find the algorithm and the PDF file. If missing, use the `find-verify-papers` skill to download it there (groups `zc_`, `wq_`, `hp_`, `bm_`).
2. Read the method section of the paper (`pdftotext -layout file.pdf -`) and the official code (`ref/optimazeDL/OFFICIAL_CODE.md`, the `official_code/` directory or re-download at the pinned commit). Record the formulas, the authors' default hyperparameters, and where the code differs from the paper.
3. Implement in `dlnet/` with the exact formula. The docstring states: paper, arXiv id, equation numbers, and a "not cross-checked" line for every detail taken from memory or habit (e.g. EMA smoothing).
4. Test with analytic answers (build an input whose result is known in advance, e.g. `noise_scale_from_norms` must return exactly B_simple) in `tests/test_regression.py`, and add a determinism-by-seed test.
5. An estimate is only a proposal: verify by training with the same budget and seed, accept only when better than the seed noise (`hparams.refine` is the example).
6. Zero-cost proxy: before dropping any candidate, measure Spearman against real training results on DLNet's data and compare with "parameter count". Many proxies apply only to CNNs (Zen-Score needs BN/Conv), so check the applicability conditions first.
7. Update the "Status" column in `ref/optimazeDL/README.md`, `CHANGELOG.md`, then follow the `git-dev-main` skill.

Already present: `dlnet/tensor_lora.py`, `dlnet/tensor.py` (cross-checked and not-yet-cross-checked formulas are recorded in the docstring; measure with `python scripts/bench_tensor.py`), `dlnet/hparams.py` (LR range test, gradient noise scale, normalized weight decay) and `dlnet/proxies.py` (NASWOT, SynFlow, grad_norm; measure only, they do not drop candidates). Re-measure with `python scripts/bench_search.py --kind tabular|hsi`; current results are in `agent.md` §16.3. Only enable dropping candidates by proxy when measurements on real data show the proxy clearly beats parameter count and is stable across seeds.
