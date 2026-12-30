---
name: dlnet-read-results-honestly
description: How to read a DLNet leaderboard without overclaiming - verdict, noise, indistinguishable groups, test versus validation, leakage warnings and the 2.6.0 known limitations (UX-003 hyperspectral pixel split, UX-005 single-run noise).
triggers: verdict, noise, leaderboard, is it significant, can i trust, overfitting, leakage, reliable, indistinguishable, beats the baseline, clearly beats, pixel split, results honestly, warnings
tools: dlnet_leaderboard, dlnet_compare, dlnet_explain, dlnet_package, dlnet_read_file, dlnet_train
---
# Read the results honestly

Source: `dlnet_leaderboard` (run), `dlnet_compare` (packages side by side), `dlnet_explain` (the facts behind one rank, no new numbers). All come from `leaderboard.json`; quote them, never round up.

## Order of reading

1. **Warnings first.** Few epochs for top-1, a model that ran once, a Top-K that mixes epoch counts, dropped candidates (`failed_candidates`, `failed_runs`), a spatial split with leakage, unusual CSV columns. Report each one to the user.
2. **The Top-K table.** `val_mean ± noise` is the mean over runs (seed x split). The noise is never smaller than the sampling error of the validation set, for accuracy about sqrt(p(1-p)/n). Test is a single evaluation after selection.
3. **`group`.** The same number means the packages cannot be told apart, also not on the validation samples they share (`vs_above`, `vs_top1`: the paired difference with its interval). Do not say top-1 "beats" top-2 when they share a group; say they are tied and prefer the cheaper one.
4. **The verdict (`beats_reference`).** "yes" only when top-1 beats the best classical reference on validation and every reference on test: beyond the spread over the runs, and with a paired 95 % interval over the shared samples above 0. Quote that line of `verdict.paired` ("+0.46, 95 % interval +0.40 to +0.52, better on 38 of 38 samples"); the ± of a score is about one model and does not decide. `few_units` means fewer than 10 independent samples (cubes, blocks, recordings): no win can be declared, more data is needed. "No" means: start from the classical model. `test_optimistic` / "inconclusive" means the test number is not clean (shared test set across splits): use a single split.
5. **Ranks compare equal epochs.** A model with more epochs ranks first; a short-budget ranking is preliminary, adjacent ranks may swap after `dlnet_train`.

## Known limitations of 2.6.0 (fixed in 2.6.1, check `dlnet info` for the version)

- **UX-003, hyperspectral patch models.** With `--plugin hsi` the default split is still by pixel (`--split pixel`), so neighbouring pixels sit in train and test: the verdict is computed with spatial leakage and the leaderboard warns. Re-run with `--split disjoint` (since 2.20.0 the default) before claiming anything.
- **UX-005, one run.** With `runs = 1` the `±` is only the validation sampling error and can be several times smaller than the gap between seeds on a cheap budget. A "clearly beats" verdict at a small budget is indicative only: repeat with more seeds (`--cv-splits`, another `--seed`) or a larger budget before relying on it.

## What to say

- Quote validation mean ± noise and the single test value; say which is which.
- Separate what the tools measured from what you infer. "Top-1 ranks first but is tied with top-2" is a finding; "top-1 is the best architecture" is a claim the data does not support.
- If the verdict is "no", say that a classical baseline is competitive; this is a result, not a failure.
- Never choose the best of several runs without saying how many you ran.
- A training with `dlnet_train` gives a new validation and test score recorded as a trial; do not mix it with the search estimate in one table without labels.
