# search_scale

Stored tables and results of `scripts/bench_search_scale.py` (v2.14.0).

- `<dataset>.json`: 100 zoo architectures trained on one HSI dataset (16 epochs, one seed): per-epoch curves, parameters, zero-cost proxies.
- `results.json`, `results.md`: leave-one-dataset-out replay, 10 seeds, budgets 60/120/240 epochs.
- `search_report_<dataset>.json`: a `search_report.json` of the replay (bananas, seed 0, last budget).

Re-run: `python scripts/bench_search_scale.py run --table-dir examples/search_scale --out examples/search_scale --seeds 10 --budgets 60 120 240 --procs 4`.
Result: no strategy beats the default at every budget, so the default search is unchanged.
