---
name: dlnet-design-workflow
description: The order of DLNet tool calls for a design run - profile, plan, design, poll the job, read the leaderboard, compare and explain - with the options that matter and what to tell the user.
triggers: design, design run, run a search, find the best model, best network, baselines for my data, budget, top-k, dlnet_design, search architectures, leaderboard
tools: dlnet_info, dlnet_files, dlnet_profile, dlnet_plan, dlnet_design, dlnet_job, dlnet_leaderboard, dlnet_compare, dlnet_explain, dlnet_read_file
---
# Design workflow

Typical order (the same as the server instructions):

1. `dlnet_info`, `dlnet_files`: version, device, limits, what data exists.
2. `dlnet_profile` with `data` (and `target` for a CSV): say what the data is, the task and the size before anything runs.
3. `dlnet_plan` with the arguments you will give `dlnet_design`: candidates, seconds per epoch, the wall time of the search and the classical score to beat. It predicts costs, not scores.
4. Optionally `dlnet_zoo` + `dlnet_check_spec` to write your own architectures (skill `dlnet-compose-architecture`), passed as `extra_specs`.
5. `dlnet_design`. It is a background job: when it does not end within `wait` seconds you get a `job_id`.
6. `dlnet_job` with `job_id` and `wait`; pass `offset` to follow the log without re-reading it. Do not start a second design on the same data while one runs.
7. `dlnet_leaderboard` for the run, then `dlnet_compare` (side by side) and `dlnet_explain` (why a package ranked where it did).
8. `dlnet_read_file` on `report.md` and `model.py` of the top package.

## Options that matter (CLI name = tool argument)

| Option | Meaning |
|---|---|
| `--budget` | `90s`, `10m`, `2h` wall clock, or `400ep` epochs. Epochs give the same leaderboard on any machine: use them to compare or reproduce |
| `--topk` | how many packages to export (default 3) |
| `--target`, `--task`, `--plugin` | the label column, the task, a forced plugin |
| `--context` | the data in words ("satellite images of crops"): steers the seed pool |
| `--objective` / `--goal` | accuracy, params, flops, balanced, pareto / accuracy, small, balanced |
| `--seed`, `--cv-splits` | reproducibility and repeated splits |
| `--device` | auto, cpu, cuda, mps |
| `--extra-specs`, `--papers` | your zoo specs and paper cards, trained under the same protocol |
| `--out` | the run folder (an empty or new one; `E-OUT-NOT-EMPTY` otherwise) |

On the command line `dlnet plan` takes the same options as `dlnet design` and `dlnet design --json` prints only the result.

## What to tell the user

- The Top-K table as returned: validation mean ± noise, test, parameters, FLOPs, the `group` column (the same number means indistinguishable within the noise).
- The verdict against the classical reference and the Warnings section, first. Skill `dlnet-read-results-honestly` says how to read them.
- That a short budget ranking is preliminary: adjacent ranks may swap after full training (`dlnet_train`).

## Do not

- Do not re-run with a larger budget just to get a better-looking number, and do not pick the best of several runs without saying so.
- Do not edit files under `runs/`: the packages are sealed by a manifest, and `dlnet_write_file` refuses those paths.
