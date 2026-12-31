---
name: dlnet-quickstart
description: First contact with DLNet - what it does, the commands to run first, and the shortest path from a dataset to a ranked Top-K of PyTorch baselines.
triggers: get started, getting started, quickstart, first run, what is dlnet, what can dlnet do, how do i use dlnet, new to dlnet, try dlnet
tools: dlnet_info, dlnet_files, dlnet_profile, dlnet_design, dlnet_leaderboard, dlnet_skills
---
# DLNet quickstart

DLNet takes a dataset and returns a ranked Top-K of standalone PyTorch baselines (`model.py`, `config.yaml`, `train.py`, `predict.py`, `report.md`) plus a `leaderboard.md`. It also trains a classical reference (for example logistic regression or a random forest) on the same split, so a result always has something honest to beat.

## First run, no data needed

```bash
dlnet doctor                  # python, torch, device, disk, ports: ok / warn / fail with a fix
dlnet quickstart              # synthetic CSV, offline, about a minute
dlnet start                   # guided: checks, a built-in sample or your --data, a design, the Top-K
```

`dlnet start --sample KIND` picks a built-in synthetic sample of any plugin; nothing is downloaded.

## With your own data

```bash
dlnet start --data PATH                           # a table (add --target COL), a cube, a folder of pictures or recordings
dlnet plugins                                     # which file formats DLNet reads
dlnet design --data my.csv --target label --budget 5m --topk 3 --out runs/first
```

`dlnet start` explains itself: step 2 says what the data are, what will be learned, how it is judged and what stays unseen, and lists other meanings with their commands. Check these sentences with the user before trusting any number. Correct them with `--plugin`, `--task` or `--time` (the date column of a table). A table without `--target` is refused with its columns and the command to run again. Step 4 compares the best network with the best simple method and ends with commands for this data. `--json` returns the same as fields (`understood`, `result`, `next`).

Open `runs/first/leaderboard.md` first: read its Warnings section, then the verdict (see the skill `dlnet-read-results-honestly`).

## From an AI client (MCP)

Tools, in the order to call them:

1. `dlnet_info` (version, device, workspace, limits) and `dlnet_files` (what is in `data/` and `runs/`).
2. `dlnet_profile` on the dataset: the detected plugin, sizes, classes, task.
3. `dlnet_plan` (cost before spending the budget), then `dlnet_design` (search and train; long: it returns a `job_id` when it does not end within `wait`; poll `dlnet_job`).
4. `dlnet_leaderboard`, `dlnet_compare`, `dlnet_explain`, then `dlnet_read_file` on `report.md`.

Paths are relative to the workspace: datasets in `data/`, results in `runs/<name>/`. Upload a small file with `dlnet_write_file`.

## Rules to keep

- Report numbers exactly as the tools return them: validation mean ± noise and the single test evaluation. Never invent a result.
- A short budget gives a preliminary ranking; say so.
- Pick the next skill by task: data and format `dlnet-pick-data-and-plugin`, the run `dlnet-design-workflow`, errors `dlnet-troubleshoot`. `dlnet_skills` lists them all; `dlnet skills list` does the same in a terminal.
