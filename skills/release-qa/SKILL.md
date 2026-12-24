---
name: release-qa
description: QA of the DLNet that is installed in the owner's Toolbx after a release - update, checklist, matrix, regression, stress, GPU, a real agent, then results.json and the stable / not stable verdict. Never changes the owner's machine outside `dlnet update`.
triggers: release QA, installed, toolbox, stable, results.json, verdict, dlnet update, QA run, checklist matrix, BLOCKED
---
# Release QA on the installed product

Read `qa/PROCESS.md` (one page) first. Run: `python qa/release_qa.py --level quick|standard|full [--resume] [--agent]`. It runs as your own user in the container (`--user NAME`; uid 0 is refused unless `--user root`), and exit 1 = a FAIL, 3 = refused or BLOCKED.

1. A new version is out: run `--level quick` (it does `dlnet update` first). Before announcing it: `standard`. Before the word *stable*: `full --agent` (the GPU stage needs the owner's GPU environment; the agent stage spends AI quota, so ask).
2. Never run the old `run_matrix.py --target toolbox` against the owner's container: it refuses when DLNet is installed. Never use `pkill`; stop only a PID you started. Rows that install or remove something run in fresh containers by themselves.
3. Do not run anything in the owner's container by hand during a run (one run per container, a lock). Do not stop the owner's own DLNet processes: the update stage refuses and names them.
4. Read `qa/reports/<version>/summary.md`: the verdict comes from `qa/results.py` only. A BLOCKED row is the environment (say which probe failed); it is never a PASS. Every FAIL is root-caused: `qa/reports/<version>/bugs/BUG-NNN.md`, a failing test in `tests/test_regression.py`, the fix, a rerun of the failed rows. Never edit a threshold or an expected line to pass.
5. Changing the QA tools: test first (`tests/test_qa_installed.py`, `tests/test_qa_release.py`), keep `python qa/checklist_gen.py --write` and the matrix generators current (`skills/test-first`), and keep the guard (`qa/guard.py`) strict: the tests record every command and fail on a package change, a kill by pattern or a write outside the scratch folder.
6. The checklist matrix (`qa/checklist.md`, `qa/checklist_gen.py`) lists what a researcher does against CLI / dashboard / MCP and works / wrong input / stopped and resumed; scenario ids are found by rule in `qa/matrix/matrix.json`, human steps have exact steps and an expected result, an empty cell says why. The number of gaps may only go down.
7. Regression and comparison: `qa/regression.md` lists every bug with its test and its black-box check (`python qa/regression_gen.py`); prove a new check RED on a release with the bug and GREEN on one without with `python qa/regression_prove.py --rpm <rpm> --label <version>`. `python qa/compare.py <old> <new>` shows rows that got worse between versions. Flows (`FLOW-*`) and stress rows S9 to S15 are described in `qa/PROCESS.md`; a guard FAIL means a path DLNet can write changed, other programs' changes are only listed.
