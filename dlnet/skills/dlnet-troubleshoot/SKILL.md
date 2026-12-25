---
name: dlnet-troubleshoot
description: When something fails - run dlnet doctor, read the error id (E-...) and its next step, and fix the usual causes - data, target, budget, device, packages, jobs, paths, server, Colab.
triggers: error, fails, failed, not working, doctor, troubleshoot, traceback, crash, cannot, refused, no candidate, budget exhausted, out of memory, e-, exit code
tools: dlnet_doctor, dlnet_info, dlnet_job, dlnet_jobs, dlnet_cancel, dlnet_read_file, dlnet_files
---
# Troubleshoot

1. `dlnet_doctor` (or `dlnet doctor`, with `--json`, `--offline`, `--no-smoke`): each check is ok, warn or fail with a fix. Run it first; `smoke` adds a 5 second design.
2. Read the error id. Every DLNet error is `E-<NAME>` with a cause and a next step, shown in the message; the full table is `dlnet/errors.py`. Do the next step the message gives before anything else.
3. For a job: `dlnet_job` (status and log tail), `dlnet_read_file` on its log with `tail`, `dlnet_jobs` for recent ones.

## Common ids

| Id | Fix |
|---|---|
| `E-DATA-MISSING`, `E-PATH-REFUSED` | check the path; paths are relative to the workspace and `jobs/`, `runs/`, `trials/`, `sweeps/` are written by DLNet only (`dlnet_files` lists it) |
| `E-DATA-TYPE`, `E-PLUGIN-UNDETECTED`, `E-PLUGIN-UNKNOWN` | use .csv, .npz, .npy or .mat; pass `--plugin` with a name from `dlnet plugins` |
| `E-TARGET-MISSING`, `E-TARGET-UNKNOWN`, `E-TARGET-REQUIRED` | add `--target <column>`; names are case sensitive |
| `E-DATA-UNUSABLE`, `E-DATA-SHAPE`, `E-INPUT-INVALID` | fix the data as the message says; about 30 labelled samples are the minimum |
| `E-BUDGET-BAD`, `E-BUDGET-ZERO`, `E-BUDGET-LIMIT` | write `90s`, `5m`, `2h` or `400ep`; the server may cap it (`--max-budget`) |
| `E-BUDGET-EXHAUSTED` (exit 5) | raise `--budget` or lower `--zoo` / `--per-family` / `--seeds` |
| `E-NO-CANDIDATE-LIMITS`, `E-ALL-FAILED` (exit 4) | loosen `--max-params` / `--max-flops` / `--max-vram`; check scaling and the label column; read the `[search]` lines |
| `E-DEVICE-BAD` | use `--device auto` or `cpu`; `dlnet env` shows what torch can use |
| `E-OUT-NOT-EMPTY`, `E-EXISTS` | choose a new folder or `overwrite`; nothing was deleted |
| `E-JOB-BUSY` | wait, or `dlnet_cancel` the job first |
| `E-PACKAGE-INVALID` | point at a `top<k>_<name>` folder of a finished run; `dlnet_train` before `dlnet_export`; re-run the design if the package was edited |
| `E-LIMIT`, `E-FETCH-REFUSED` | send less, upload in pieces, or start the server with `--allow-fetch` |
| `E-COLAB` | `dlnet colab`; or use `backend: local` |
| `E-SERVER-STATE` | another port, or restart the server |

Exit codes: 1 a check failed, 2 usage or input, 3 data, 4 no valid candidate, 5 budget ended before any candidate finished.

## If it is still unclear

- State the id, the command or tool call and the log lines you read; do not guess a cause.
- Do not delete `runs/` folders or the search cache file to "try again" without telling the user (`dlnet_delete_run` is irreversible; archive first).
- Out of memory: smaller `--max-vram`, a smaller `--sr-patch` or batch, or `--device cpu`.
