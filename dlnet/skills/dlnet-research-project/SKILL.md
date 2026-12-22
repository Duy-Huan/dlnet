---
name: dlnet-research-project
description: Run a months-long research project with DLNet - the project layout, one experiment ID per hypothesis, the experiment log, fixed splits and data hashes, and what `dlnet project check` verifies before a number goes into a paper.
triggers: research project, long-running project, phd, thesis, experiment log, experiment id, hypothesis, project template, promote lab, data manifest, paper figures, project check, E001
tools: dlnet_info, dlnet_example, dlnet_trial_compare, dlnet_archive
---
# Research project

Goal: every number in a paper traces to one commit, one config and one version of the data.

## Start

1. `dlnet project new NAME --dest PARENT --git` writes the layout (`pip install -e .` in the folder, then `python -m pytest -q`). `--github create` also makes the GitHub repository with your own `gh` (nothing is pushed). `--template bare` makes the small repository without the layout (only `dlnet.project.yaml`, `AGENTS.md`, git branches).
2. Read the project's `AGENTS.md`: it is the rulebook of that project. `dlnet chat --project DIR` runs the agent CLI inside the project so it reads it.
3. Put the data in `data/`, write its origin in `data/README.md`, then hash it with `python -m <package>.lib.manifest update` and commit `data/manifest.json`. Raw data is never committed.
4. Fix the split once in `splits/splits.json` (a seed and fractions, or stored indices with their hash). A new split is a decision of its own and a commit of its own.

## One experiment, one ID

- `dlnet project exp new "hypothesis"` allocates the next ID (`E001`, `E002`, ...), writes `configs/exp/E0NN.yaml` and adds a `planned` row to `experiments/LOG.md`. State what you expect and why, not what you will run.
- Edit only the keys of that config you want to change from `configs/base.yaml`; commit it before training.
- `scripts/train.py E0NN` trains on the train split from a clean commit and fills the row: commit, data hash, result, status. A run from an uncommitted tree is possible for scratch work only; the log marks the commit `+dirty` and the check refuses it.
- `scripts/eval.py E0NN` scores the test split. Look at it once, after the model is fixed. Choosing between experiments uses validation only.
- Keep `LOG.md` a single table with the columns ID, hypothesis, config, commit, data, result, mlflow, status. Tools read it; do not reorder or split it.

## Labs become experiments

`dlnet project promote LAB_DIR` copies a lab (from `dlnet example open`, or `dlnet_example`) into `notebooks/` and gives it an experiment ID. Running it again changes nothing except the files that changed in the lab.

## Before you write it down

`dlnet project check` fails on: a config of a logged experiment that is missing or not committed, data that no longer matches the manifest, splits changed after they were fixed, no `requirements.lock`, a run made from a dirty tree or an unknown commit. It also runs the secret and file-size checks. Fix the cause; do not edit the log or the manifest to make it pass.

## Rules

- Never train, tune or normalise with test rows. Statistics (mean, std) come from the training rows.
- Report a difference only with its noise (several seeds); one run is an anecdote. See `dlnet-research-study` and `dlnet-read-results-honestly`.
- A figure or table in `paper/` is rebuilt by `scripts/make_figures.py`, never edited by hand.
- Write decisions and dead ends into `.agents/memory.md` so the next session starts informed.
