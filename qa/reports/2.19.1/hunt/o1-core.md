# Bug hunt 2.19.1, hunter o1-core: core search, ranking and honest evaluation

Code: commit 92a8715. Everything ran in `localhost/dlnet-dev` on the CPU. Each finding had a failing test in
`test_o1-core.py` (`test_o1_core_NN_*`, commit 8638d31), now in `tests/test_regression.py` as `test_bug_126_*` to `test_bug_135_*`. Result: 1 critical, 2 high, 4 medium, 3 low.

    python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o1-core.py
    4 failed, 8 deselected in 12.19s      (-k "02 or 04 or 10 or 09")
    8 failed, 4 deselected in 12.61s      (-k "not (02 or 04 or 10 or 09)")

(12 failures for 10 findings: 01 has three parameters.) The common test table below is
`X = default_rng(0).normal(size=(200, 5))`, `y = 2 a + sin(3 b) + 0.1 noise`, split seed 0.

## o1-core-01: the run cache returns validation and test scores of an older version of the data
Severity: critical
Affected: dlnet/search.py (`RunCache.key`), line 265, the loop over `data["Xnp"]["tr"], data["y_raw"]["tr"], data["y_raw"]["va"]`
Impact: a user corrects the data file and repeats the command in the same `--out`. If the change is in the test rows, or in the
inputs of the validation rows, stored scores of the OLD data are reported as scores of the new data, averaged with new ones, and
compared with references that were computed on the new data. No message says the data changed. The verdict can be wrong both ways.
Reproduction: 400 rows, `y = 3 sin(3a) b + noise`; `dlnet design --data s.csv --target y --per-family 1 --zoo 8 --topk 2 --budget 600ep --out s`;
replace the target of the 80 test rows by pure noise; run the same command again; then run it with a new `--out`.
Actual (top-1 `zoo_tr_linear`, 3 runs):

    same --out : test rmse 1.9168   r2  0.2171   test_margin  1.19545
    new --out  : test rmse 3.39474  r2 -0.22006  test_margin -0.2825

The first line claims R2 0.22 on labels that are random.
Expected: a cache hit only for the same data; the docstring promises a "fingerprint of the split (train/val arrays)", but the
validation inputs are missing too.
Root cause: the fingerprint hashes neither the validation inputs, nor the test inputs, nor the test targets, although the cached value
holds `val` and `test`. Second gap: it hashes `Xnp`, the view for the classical models, not the network input. For text `Xnp` is a
bag of words: reversing the word order of every text gave the same key with different `Xtr` (checked with `array_data.build_text`).
Graphs (`graph_stats`) and HSI (centre spectra) use a reduced view as well (by reading only).
Suggested fix: hash `Xtr/Xva/Xte`, `ytr/yva/yte` and `y_raw` of all three parts (in blocks for lazy stores), plus `primary`.
Test: `assert '60688ebd...' != '60688ebd...'` for changed test labels, test inputs and validation inputs.

## o1-core-02: one extreme test row ends a finished design with a KeyError (regression of the BUG-104 fix)
Severity: high
Affected: dlnet/core.py (`Trainer.evaluate`, the `isfinite(out)` branch), line 860; crashes in dlnet/search.py (`summarize`) and dlnet/export.py (`_fmt`, `_short`)
Impact: the whole budget is spent, then a traceback and no output. A fill value such as 1e20 (the usual one of climate files) in one test row is enough.
Reproduction: set column `c` of one test row to 1e20 (or 1e30, 1e37); `dlnet design --data a.csv --target y --per-family 1 --zoo 12 --topk 6 --budget 400ep --out o`
Actual:

    1e20: File "dlnet/search.py", line 360, in summarize ... KeyError: 'neg_rmse'
    1e30: File "dlnet/export.py", line 84, in _fmt       ... KeyError: 'rmse'

The same command with the v2.19.0 sources finishes (rc 0) and writes the six models, with null test metrics for two of them.
Expected: a finished run is exported; a non-finite test score is shown as not available.
Root cause: for a non-finite output `evaluate` returns only `{primary, "score"}`, and `primary` is `neg_rmse` / `neg_mse`, not a key of the
metric dict (`rmse`, `r2`). `summarize` indexes every run with the keys of the first; `_fmt` needs the full set. `eval_runs` checks
only the validation score, so such a test dict gets through. `compare_diffusion` (`COMPARE_KEYS`) has the same pattern.
Suggested fix: return every metric of the task as NaN, and let the report print them.
Test: `KeyError: 'rmse'`.

## o1-core-03: the noise threshold ignores the class sizes, so wins on unbalanced data are declared too easily
Severity: high
Affected: dlnet/search.py (`sampling_noise`), line 140; used by `annotate_noise`, `assign_groups`, dlnet/hparams.py (`refine`), dlnet/export.py (`verdict`), dlnet/problem_spec.py
Impact: DLNet picks `balanced_accuracy` itself when the smallest class is at most 0.3 of the largest, which is where the formula is
wrong. The error of a balanced accuracy is dominated by the few samples of the small class. The threshold of the "beats reference"
verdict, the "indistinguishable" groups and the hyperparameter adoption are 2 to 6 times too small.
Reproduction: 3000 simulated evaluation sets of a scorer with class separation 1.7 sd, metrics from `core.py`.
Actual:

    positives/negatives  metric              true sd   sampling_noise
    10 / 190             balanced_accuracy   0.0643    0.0281
    20 / 980             balanced_accuracy   0.0449    0.0126
    20 / 980             auroc               0.0366    0.0101
    20 / 980             average_precision   0.0917    0.0143
    50 / 50              balanced_accuracy   0.0406    0.0400

Two equally good models (recall 0.8, val and test 200 rows each, 20000 trials, seed spread left out): the sampling part of the
verdict rule passes in 6.2 % of the cases for 100/100 and in 14.6 % for 10/190.
Expected: the standard error of the score, as the docstring says. For balanced accuracy: `sqrt(sum_c p_c (1 - p_c) / n_c) / K`.
Root cause: `sqrt(p (1 - p) / n)` with n = all samples is only right for accuracy. BUG-109 gave AUROC, average precision and macro F1 the same formula.
Suggested fix: pass the labels (or class counts) to the function; per-class binomial for balanced accuracy, Hanley and McNeil (1982)
for AUROC, a bootstrap over the stored predictions for average precision, macro F1, mIoU and kappa. Check the formulas against the papers first.
Test: `assert 0.0282842712474619 >= (0.7 * 0.06419193215189394)`.

## o1-core-04: the same command with an epoch budget gives another leaderboard the second time
Severity: medium
Affected: dlnet/search.py, line 274 (`RunCache.get` in `eval_runs`: a cache hit costs nothing on the budget clock), dlnet/clock.py
Impact: doc/user-guide.md says of `--budget 400ep` "The same command gives the same leaderboard", and the log says "so the run repeats
exactly". It does so only in a new folder or with `--no-cache`.
Reproduction: common table, `dlnet design --data a.csv --target y --per-family 1 --zoo 0 --topk 2 --budget 150ep --out p`, repeated
Actual:

    --out p (1st)            val_margin=-0.235    test_margin=0.01309
    --out q (1st)            val_margin=-0.235    test_margin=0.01309
    --out p (2nd)            val_margin=-0.23124  test_margin=0.00321
    --out p --no-cache       val_margin=-0.235    test_margin=0.01309

Expected: the documented promise, or a documented exception.
Root cause: cached runs do not spend epochs, so later stages have more budget left and make other runs.
Suggested fix: in work mode a cache hit spends the epochs it stands for (time is still saved).
Test: the rows of the two leaderboards differ.

## o1-core-05: the float32 no-data value in a table ends in a scikit-learn traceback
Severity: medium
Affected: dlnet/core.py (`prepare`, `Xs = ((X - mu) / sd)`, line 398; `load_csv`)
Impact: -3.4028235e38 is the usual no-data value of raster files. In one validation or test row it stops `design` with a long traceback and no advice.
Reproduction: common table, column `c` of one test (or validation) row = -3.4028235e38; `dlnet design --data f.csv --target y --budget 40ep --out f`
Actual: exit 1, `ValueError: Input X contains infinity or a value too large for dtype('float32').`
Expected: `load_csv` already treats an infinite cell as missing, with a warning, because "it would poison scalers and distances downstream".
Root cause: the value is finite when the infinite cells are looked for and overflows when it is divided by the training deviation.
In a training row the deviation itself overflows float32; that run finishes.
Suggested fix: compute the statistics in float64 and treat cells that are not finite after scaling as missing, with a warning; at least treat +/-FLT_MAX as missing in `load_csv` and `load_features`.
Test: `assert False` (`np.isfinite` of the standardised parts).

## o1-core-06: `--dse predictor` with an AI advisor crashes when the advisor proposes a design again
Severity: medium
Affected: dlnet/design_run.py (`_breed`, `kids += a2["proposals"]`, line 708), dlnet/dse.py (`Guide.predict`, line 706), dlnet/dse_run.py (`Explorer.choose`)
Impact: the design dies with a traceback in the evolution stage. An advisor that repeats its proposal of the first call is enough.
Reproduction: a scripted advisor that always answers the same two valid specs; `dlnet design ... --zoo 10 --topk 3 --evolve 1 --budget 500ep --advisor-cmd "python f.py" --dse predictor`
Actual: exit 1, `dlnet.dse.LeakError: a candidate cannot be predicted from its own score at this fidelity`. Without `--dse` the same command finishes.
Expected: advisor.py: "Any failure ... is logged and the run continues".
Root cause: children of `aging_children` and `motif_children` exclude the signatures already `seen`; advisor proposals do not.
Suggested fix: drop proposals whose signature is in `seen` (or twice in the reply) before they are costed; the same in `_ask_advisor` for the first pool.
Test: `LeakError`.

## o1-core-07: an advisor reply with one proposal that is not in a list ends the design
Severity: medium
Affected: dlnet/advisor.py (`validate`, `(reply.get("proposals") or [])[:10]`, line 141; `advise`)
Impact: `"proposals": {...}` instead of `"proposals": [{...}]`, an easy slip of a language model, kills the run.
Reproduction: `--advisor-cmd` with a script that prints `{"ranking": ["c0"], "proposals": {"op": "seq", "body": [...]}, "rationale": "r"}`
Actual (Python 3.12): exit 1, `KeyError: slice(None, 10, None)`
Expected: the reply is dropped or repaired and the run goes on (module docstring).
Root cause: since Python 3.12 a slice is hashable, so indexing a dict with one raises KeyError, which `advise` does not catch; before it was a TypeError, which it does.
Suggested fix: check `isinstance(proposals, list)`, as is done for `ranking`, and wrap a single dict.
Test: `KeyError: slice(None, 10, None)`.

## o1-core-08: Hyperband with other `--rungs` breeds from scores after different numbers of epochs
Severity: low
Affected: dlnet/design_run.py (`_search_and_evolve`, `population = population + sub["rung1"]`, line 651), dlnet/search.py (`run_hyperband`, fixed `unit=4`)
Impact: evolution prefers the children of the last generation because they trained longer. The final ranking still separates epochs, so only the quality of the search suffers.
Reproduction: common table, `--scheduler hyperband --rungs 12,36 --evolve 2 --zoo 10 --budget 900ep`, population printed in `_breed`
Actual: generation 2 holds five scores after 4 epochs and six after 12 epochs.
Expected: "never rank different epoch counts" (search.py). The default `--rungs 4,12,30` starts at 4 and is not affected.
Root cause: Hyperband ignores `--rungs`, the evolution after it does not.
Suggested fix: with Hyperband train the children on its rungs (4, 12, 36).
Test: `AssertionError: [{4}, {4, 12}]`.

## o1-core-09: average precision depends on the row order when scores are equal
Severity: low
Affected: dlnet/core.py (`anomaly_metrics`), line 480
Impact: wrong secondary metric when samples share a score. Shown on arrays only; real reconstruction errors are equal mainly for identical images. AUROC handles ties correctly.
Reproduction: `core.anomaly_metrics(np.r_[np.ones(5), np.zeros(95)], np.ones(100))`
Actual: 1.0; with the rows reversed 0.0304
Expected: 0.05, as `sklearn.metrics.average_precision_score`
Root cause: precision is taken inside a group of equal scores, in the order of the rows.
Suggested fix: evaluate precision and recall only at the last row of each group of equal scores.
Test: `assert False` (`math.isclose`).

## o1-core-10: `dlnet plan` blames the data when a size limit removed every candidate
Severity: low
Affected: dlnet/plan.py (`make`, warning `untimed`, line 214); also dlnet/design_run.py (`_apply_cost_model`, the "[cost] dropped" line)
Impact: the user looks for a fault in the data.
Reproduction: common table, `dlnet plan --data a.csv --target y --budget 100ep --max-params 10`
Actual: `warning: no candidate could be timed: design would fail on this data`, and on stderr `dropped 13 candidates over --max-flops None / --max-vram None`
Expected: `design` says it right: none fits `--max-params 10`, with the smallest size available.
Root cause: "no candidate left" and "no candidate could be timed" share a message; the cost line never names `--max-params`.
Suggested fix: share the message of `_generate`; add `--max-params` to the cost line.
Test: `AssertionError: no candidate could be timed: design would fail on this data`.

## Checked and fine
Fixes of 2.19.1 in this area:
- BUG-104: `order`, `dominates` and `pareto_front` read with NaN in mind; the ranking side is right. The new return value of `evaluate` is finding 02.
- BUG-107 (`image_card`) and BUG-108 (`twonn_intrinsic_dim`): read; designs on 5, 8 and 12 rows finish.
- BUG-109: the alignment in `compare_diffusion` is right by reading; the noise formula is finding 03.

Ran to the end with plausible results (small budgets): accuracy, params, flops, balanced and pareto objectives; halving, Hyperband,
evolution, `--dse all`; `--cv-splits 2` and 3; `--final-share` with `--hparams on`; a time budget of 8 s (6 s used); an unbalanced binary table;
classes with 2 and 3 rows; constant features; a constant target (refused as a class, trained as a number);
unbalanced images, image regression, images with an empty channel; `plan` with an epoch budget, a time budget, Hyperband, `--seeds`; `advise` with and without a store.
19 malformed advisor specs (zero stride, text widths, 1e12 channels, missing body...) were all counted as invalid; there was no valid control in that call, but the full runs of finding 06 accept valid ones.

Read, nothing found: train-only medians, means and deviations in `prepare`; nested test split in `stratified_split`; `same_split_scores`, `equalize`,
`more_runs`, `hyperband_brackets`; `stats.py`; `leakage.py`; `seeds.py`; `meta.py`; `surrogate.py`; `proxies.py`; `hparams.py` (except the noise it shares with 03); `explore.py`.
The feature width of the shipped meta-dataset (14) matches the present code.

## Not reproduced
- `eval_runs` starts runs 1 and 2 without a budget check as long as every earlier run failed, so a diverging model could overrun the budget. By reading only.
- `RunCache.put` rewrites one file without a lock; two designs on one `--out` could lose entries. Not tried.
- `compare_diffusion` with a non-finite test prediction should fail like finding 02. Not run.

## Not covered
CUDA, MPS and float16; diffusion designs; HSI, super-resolution, forecasting, graph, recsys, volume and audio runs end to end; real AI advisors;
data too large for memory; formulas against the PDFs in `ref/`.
