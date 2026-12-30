---
name: dlnet-research-study
description: Run a reproducible comparison study with DLNet - epoch budgets, fixed seeds, repeated splits, paper cards as baselines under one protocol, and what to record and report.
triggers: research, study, paper, reproducible, reproducibility, seeds, compare with baselines, ablation, benchmark, publication, replicate, paper cards, latex
tools: dlnet_design, dlnet_plan, dlnet_paper, dlnet_benchmark, dlnet_compare, dlnet_explain, dlnet_sweep, dlnet_trial_compare, dlnet_archive, dlnet_leaderboard
---
# Research study

Goal: a result another person can rerun and trust.

## Make it reproducible

- Budget in epochs, not seconds: `--budget 400ep`. The same command then gives the same leaderboard on a fast or a slow machine; a seconds budget depends on the hardware.
- Fix `--seed`, and write down the DLNet version (`dlnet info`), the device and the full command. The device and precision are recorded in the `budget` block of the leaderboard (GPU results may differ slightly).
- Repeat: `--cv-splits N` for repeated splits, and several `--seed` values for the headline model. One run has only the validation sampling error as noise (see `dlnet-read-results-honestly`).
- Keep the run folder: `dlnet_archive` zips a run or package; `leaderboard.json` holds everything the markdown shows.

## Compare with baselines under one protocol

- Classical references come with every run: say how top-1 stands against them in the verdict, not in the raw numbers.
- Published networks go in as **paper cards** (YAML): `dlnet_paper` with `action` check validates them and reports parameters and fidelity; `--papers CARD_OR_FOLDER` on `dlnet design` trains each one with the same splits, runs, epochs and training function as top-1, so only the architecture differs. `--paper-recipe` also trains with the authors' recipe (epochs capped by `--paper-epochs`). The leaderboard has a "Paper baselines" table: the number the paper reported is not comparable with the shared-protocol result; show both and label them.
- Your own variants: `--extra-specs`, see `dlnet-compose-architecture`.
- Your own PyTorch file against the baselines of a run: `dlnet_benchmark` (`dlnet benchmark --model FILE.py:Name --against runs/a --data ...`). Over many hyperspectral scenes, scales, blurs or splits: a suite file (`suite_template`, `suite_check`, `suite_run`, `suite_show`, `suite_export`). Always run `suite_check` first and tell the user its time estimate. A suite trains and tests on the same scene; do not present it as generalization to unseen scenes.
- Compare packages or trials side by side with `dlnet_compare` and `dlnet_trial_compare`; `dlnet_sweep` ranks hyperparameters with a paired test and needs 3 or more seeds to say anything.

## Report

1. Data: plugin, split unit, sizes, and any leakage warning.
2. Protocol: budget, seeds, splits, epochs of each model, the command.
3. A table of validation mean ± noise and test, the `group` of each model, the verdict.
4. What was not tested: other datasets, other seeds, full training if only the search estimate is shown.
5. `dlnet latex` writes a LaTeX table of a run; `dlnet notebook` writes a notebook of it.

Never report the best of several differently configured runs as one result, and never tune on the test set.
