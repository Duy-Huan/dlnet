# search_scale

Stored tables and results of `scripts/bench_search_scale.py` (v2.14.0).

- `<dataset>.json`: about 90 zoo architectures trained on one HSI dataset (16 epochs, one seed): per-epoch curves, parameters, zero-cost proxies.
- `results.json`, `results.md`: leave-one-dataset-out replay, 10 seeds, budgets 60/120/240/360 epochs, the shipped predictor setting (`dse_run.FIT`: 5 members, 10 layers, width 20, 100 epochs, batch 32). `results.md` shows, per strategy and budget, how many proposals came from a model; a row with none is "not exercised".
- `search_report_<dataset>.json`: a `search_report.json` of the replay (bananas, seed 0, last budget).

Re-run (about 60 minutes on 4 processes on a shared machine): `python scripts/bench_search_scale.py run --table-dir examples/search_scale --out examples/search_scale --seeds 10 --budgets 60 120 240 360 --procs 4`.
Result: no strategy beats the default at every budget, so the default search is unchanged.
