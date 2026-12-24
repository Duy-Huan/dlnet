# QA summary - DLNet 2.10.0

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.10.0 (tag on main c27d46f, PR #92). Assets: Windows x64 setup.exe, Linux x64 .rpm (Fedora) and .deb (Ubuntu), SHA256SUMS, wheel, sdist, npm package; npm `@winxkin/dlnet@2.10.0` is on the registry.

**Verdict: not stable for research on a GPU.** The CPU program, updates, resume and the servers hold up. On the owner's RTX 3060 the installed program cannot use the GPU at all, a pip install on the GPU drops every network with a 3-D convolution, and `train.py --seed N` of an exported package does not repeat. All of it is fixed for 2.10.1.

## Installed in the owner's Toolbx (`ai-agents`, Fedora 45)

- `dlnet update --yes` on the installed 2.9.1 rpm: `dlnet --version` = 2.10.0; `dlnet doctor` passes, except that the GPU cannot be used by the bundled torch.
- J11 with the real leafgit 1.30.0 (throwaway HOME): leafgit web, `dlnet ui` and `dlnet serve` run side by side, dlnet refuses port 8765 and names leafgit, both stdio MCP servers answer (dlnet 38 tools).
- `dlnet example open --jupyter` with a real Jupyter Lab: serves the lab folder and asks for its token.
- The matrix was not run with `--target toolbox` (its cleanup removes the rpm).

## QA matrix on the installed product (clean Fedora 45 container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| 2.10.0 fresh install ([matrix-2026-12-23-container.md](matrix-2026-12-23-container.md)) | 426 | 77 | 11 | 46 | 2 |
| J6 over four entries: 2.9.1 -> `dlnet update` -> 2.10.0 | 4 | 0 | 0 | 0 | 0 |

The full upgrade matrix was stopped on purpose: it would have repeated the rows below with the same causes. The two PENDING rows are the Chat dock of the dashboard, which has no message composer yet.

Cause of the 77 failures (every row was traced to its log):

| Cause | Kind | Where it is fixed |
|---|---|---|
| The clean image has no git, and DLNet says "file not found: git" (J2, J8, project, worktree, commit and gh rows) | product, [BUG-026](bugs/BUG-026.md); the rows now also install git | 2.10.1 |
| MCP `example run` always fails in the installed program | product, [BUG-025](bugs/BUG-025.md) | 2.10.1 |
| Helper servers of the harness were started with `sys.executable`, which is `dlnet` in the installed program (MLflow, J9, J11 rows) | harness | 2.10.1 |
| J7 was started by the program it uninstalls; by hand it passes 8 of 8 over the CLI and over the dashboard | harness | 2.10.1 |
| `UI-http` sent GET to POST-only endpoints; `CLI-mlflow` passed a value to a switch | harness | 2.10.1 |

## Stress rows on the installed product

| Row | Result |
|---|---|
| S1 8 designs + 8 trials in parallel | reported 16 lost jobs: the row read the wrong key (`id`, the tool returns `job_id`). A check by hand with 3 parallel designs lost none; S1 itself must be repeated on 2.10.1 |
| S2 dashboard with 3 polling tabs for 2 h | PASS |
| S3 200 concurrent MCP calls, some with a wrong token | PASS |
| S4 1M rows and a 512x512x200 cube under 8 GB | PASS |
| S5 20 random SIGKILLs of a trial, resumed each time | PASS |
| S6 full disk, read-only workspace | PASS |
| S7 update chain over three versions | PASS |
| S8 2 h design on HSI | not run on 2.10.0; it runs on 2.10.1 |

## Real GPU (RTX 3060 12 GB, driver 620.85.02, CUDA 13.5), first time

| Finding | Record |
|---|---|
| The CUDA version of the new nvidia-smi is not read, so the CPU wheel is advised | [BUG-022](bugs/BUG-022.md) |
| The wheel tags (cu126, cu128) do not exist for torch 2.15.0 | [BUG-023](bugs/BUG-023.md) |
| SSRN, SSFTT, HybridSN, CNN3D, FNO2d and FAHM cannot be built on CUDA: 49 candidates of an Indian Pines design dropped. With the fix none is dropped, and in a 25 minute design SSRN is top-1 | [BUG-024](bugs/BUG-024.md) |
| `dlnet doctor` advises `dlnet env setup`, which always refuses in the rpm, deb and exe | [BUG-028](bugs/BUG-028.md) |
| `python train.py --seed 0` twice gives test 0.4792 and 0.4974 (CPU and GPU) | [BUG-029](bugs/BUG-029.md) |

Found on the way: [BUG-027](bugs/BUG-027.md) (package tests from another folder), [BUG-030](bugs/BUG-030.md) (the first commit of a repository).

## Not verified

- A real MLflow server, a real GitHub account, a real Windows machine, the human tier of the matrix.
- The dashboard clicked by a person on the installed program.
