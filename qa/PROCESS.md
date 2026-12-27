# The release QA process (the installed DLNet)

One page. It tests the DLNet that is **installed** in the Toolbx container (`ai-agents`), not a checkout and not a fresh rpm. Details of each tool: `qa/README.md`, `qa/matrix/README.md`; skill `skills/release-qa`.

## Run it

```sh
python qa/release_qa.py --level quick          # after every `dlnet update`
python qa/release_qa.py --level standard       # before a release is announced
python qa/release_qa.py --level full --agent   # before the word "stable"
python qa/release_qa.py --resume               # a stopped run continues where it stopped
```

| Option | Meaning |
|---|---|
| `--level quick\|standard\|full` | what runs (below) |
| `--resume` / `--restart` | continue the stopped run / forget it and start again; without one of them an unfinished run is refused |
| `--container NAME` | the Toolbx container (default `ai-agents`) |
| `--user NAME` | the container user to run as. Default: the user who runs the script, when the container has that user. `podman exec` runs as root in a Toolbx container, so every exec passes `--user` and `--workdir`; uid 0 is refused (exit 2) unless you pass `--user root`. The report says only "non-root" |
| `--no-update` | skip stage 1 (test what is there) |
| `--agent` | also the agent stage: a real AI agent runs one experiment; it spends the owner's quota |
| `--jobs N` | parallel matrix rows (default: cores // 4, so at most half the cores; all child runners run under `nice`) |
| `--ignore PATH` | a path under HOME that changes by itself (an app of yours); it is listed in the report. Paths found by the noise check below are added automatically |
| `--rpm PATH` | the release rpm of the installed version for the rows that run in fresh containers (else cached or downloaded) |

Stages, in this order, each with its own result (PASS, FAIL, SKIPPED, BLOCKED, NOT RUN) and log (`stages/<name>.log` in the report folder):

1. **update**: refuses, with names, while a DLNet process of yours (training, dashboard, MCP server) runs in the container. Then `dlnet update --check`, `dlnet update --yes` when a newer release exists, `dlnet env setup` when `~/.dlnet/gpu` exists, `dlnet doctor`. This is the only stage that changes your install, and only through these commands. Nothing newer: it goes on with what is there.
2. **checklist**: (the noise check runs before stage 1, so it covers every stage: two snapshots of your files 30 s apart with no QA running. A path that moves (an AI CLI writing its history) is reported as "changes by itself" in `summary.md` and ignored like `--ignore`; a change in `~/.dlnet`, `~/.config/dlnet` or a workspace is never ignored: the run stops with "a DLNet process of yours is working" (stop it, `--resume`).) The checklist spec is whole, `qa/checklist.md` is current, the number of gaps did not grow.
3. **matrix**: `qa/matrix/run_matrix.py --target installed`.
4. **regression**: `qa/scenarios/REG-*` on the installed product plus the black-box check of each bug that has one (`RB-BUG-*`, listed bug by bug in `qa/regression.md`).
5. **stress**: `qa/stress/run_stress.py` rows in fresh containers with the same release package.
6. **gpu**: design, kill + resume and study on the real GPU; `~/.dlnet/gpu` is linked read-only into the scratch HOME. SKIPPED when there is no GPU environment (`~/.dlnet/gpu`) or no GPU card; a card the product does not use is a FAIL. Standard and full also run `GPU-pack`: a pack made on the GPU must verify in a home with no GPU environment and no visible device (rules `exact`, `close`, `mean`).
7. **agent**: `--agent` only.
8. **report**: `qa/reports/<version>/results.json`, `summary.md`, `checklist.md`, `stages/`.

Exit code: 0 all stages passed or were skipped on purpose; 1 a stage FAILed (a FAIL wins over BLOCKED); 3 refused or BLOCKED by the environment; 2 usage or account error. `summary.md` has a "Not tested" section: the SKIPPED rows grouped by reason, and the NOT RUN rows.

The agent stage copies the AI CLI login into the scratch HOME without its refresh token, only when the access token outlives the stage, with mode 0600, and deletes it afterwards even on failure; it is never printed or logged. A login that is too short is NOT RUN ("start `claude` once, then --resume").

## What it never does to your machine

The guard also looks at the DLNet entry of the AI clients when their folders lie outside the home (`$CLAUDE_CONFIG_DIR/.claude.json` `mcpServers.dlnet`, `$CODEX_HOME/config.toml` `[mcp_servers.dlnet]`, `skills/dlnet*` in both): the snapshot holds only the hash of that entry (or `absent`) and the file listing, never other content; a change is a FAIL.

Stages 2 to 7 never install, remove, downgrade or reinstall a package, never use sudo, never kill by pattern (only a PID it started), and never write outside a scratch folder `/tmp/dlnet-qa*` of the container: own HOME, workspace, registry, Claude and Codex config, free ports, no MLflow server, no GitHub write. Rows that must install or need the default ports (LC-*, UPG-*, J7, J11) run in fresh containers. Every script is audited before it is sent (`qa/guard.py`), shell guards refuse what the audit cannot see, and the package version and the files in `~/.dlnet`, `~/.config`, `~/.claude*`, `~/.codex`, `~/dlnet-workspace`, `~/dlnet-projects` are compared before and after every stage (`GUARD-<stage>` rows). The snapshot is complete, but only **watched** paths decide: everything DLNet or a row can write (`~/.dlnet`, `.config/dlnet`, `.cache/dlnet`, `.local/share/dlnet`, `.local/bin`, desktop files and icons, shell rc files, git config, the config files of the AI clients, `~/dlnet-workspace`, `~/dlnet-projects`, and your `CLAUDE_CONFIG_DIR` / `CODEX_HOME` when they lie in the home) and any path whose name contains `dlnet`: a difference there is a FAIL. A change anywhere else (your desktop programs: `.config/fcitx5`, `.config/mozilla`, ...) is listed in the summary under *Changed by other programs during the run* (count and the first 20 paths) and does not touch the verdict.

## The GPU stage

`gpu_stage.py` asks the product, not the bundled torch of `dlnet run-script`: `dlnet env status --json` must say `ready` with a device. With no GPU card at all (`nvidia-smi` lists none) the stage is SKIPPED. With a card that the product does not use it **FAILS** (a silent skip would hide the fault this stage exists for). The design row reads the device from the `env` block of the leaderboard (`budget.env`: `device`, `gpu`), not from the word `cuda` in the text.

## Generated flows, more stress rows, the regression list, compare

- **Flows** (`qa/matrix/flows.py`, rows `FLOW-F01..F17`): 4 to 7 step sequences over real operations (design, plan, check-spec, explain, export, trial, report, sweep), covering every ordered pair of operations, entered by the CLI or by MCP stdio, with a seeded fault (a truncated leaderboard, config or trial file, a deleted run) in every third flow. A parser command with no flow (and no reason in `COMMANDS`) fails `tests/test_qa_flows.py`. Measured: F06 24 s, F14 71 s.
- **Stress rows** S9..S15 (`qa/stress/run_stress.py`, limits in `qa/stress/thresholds.yaml`): S9 1000 trials and 200 runs (70 s), S10 GPU memory exhausted (needs `--gpu`; SKIPPED without CUDA), S11 concurrent `exp merge` (194 s), S12 truncated state files, S13 network loss during update, MLflow and env setup (198 s), S14 clock jump (libfaketime), S15 6 h MCP soak (needs `--soak`). The release levels run S9, S11, S12, S13 at standard and S10 (when `~/.dlnet/gpu` exists) and S14 at full; S15 only with `--soak`. A row that did not finish shows the last lines of its output in the reason. S8 keeps its 900 s checkpoint-gap limit (a design prints a `[progress]` line each minute since BUG-058).
- **Regression list**: `python qa/regression_gen.py` writes `qa/regression.md` (every BUG-NNN: its unit test, its black-box check on the installed product or the reason there is none, and the proof). `python qa/regression_prove.py --rpm <rpm> --label <version>` runs the `RB-BUG-*` checks on a release rpm in a throwaway container and records RED or GREEN in `qa/regression_proof.json`: a check is only trusted when it was RED on a release with the bug and GREEN on one without. `RB-BUG-055` needs a container whose PID 1 is no init.
- **Compare two versions**: `python qa/compare.py 2.12.0 2.15.0` lists the rows that went PASS to FAIL, SKIPPED or gone, and time or memory growth beyond noise (x1.5 and 20 s; x1.25 and 50 MB), reading `results.json` or old Markdown reports. Exit 1 on a PASS to FAIL or a gone PASS row.
- A row that covers a command, MCP tool or dashboard form that the installed version does not have yet is SKIPPED with that reason ("the QA tools are newer").

## Result states

PASS; FAIL (the product or the QA tools are wrong); SKIPPED (with the reason: a tool is not in the container, no GPU, no package); BLOCKED (the environment stopped it, e.g. `api.github.com` not reachable, proved by a plain-bash probe made when the row failed; the row is run again at the end of the run and is never counted as PASS); NOT RUN (a human step, the checklist lists its exact steps). `results.json` holds one row per id with state, seconds, reason; its schema is in `qa/results.py`.

## The verdict

`stable` only if no row FAILed, nothing is BLOCKED, the checklist, matrix, regression, stress, gpu and agent stages passed, and the long stress rows S2 and S8 ran and passed. Otherwise `not stable` with the list of what is missing. The rule is `verdict()` in `qa/results.py`; there is no option to change it.

## Measured times

| Level | Time | How it was obtained |
|---|---|---|
| quick | **25 min measured** (update 14 s, matrix CLI + START + MCP + CLIENT = 73 rows 21.5 min with `--jobs 2`, regression 28 s, stress S3 + S6 2.7 min, gpu skipped: no GPU in the test container) | one real run on a throwaway Fedora container with the 2.15.0 rpm, 16 cores, load average 12-34 from other gates; with `--jobs 4` on an idle machine about 15 min is expected, not measured |
| standard | about 90 min planned, **not measured** | the 2.12.0 matrix report adds up to 133 min of row time without the pairwise rows, 14 s per pairwise row (60 sampled rows = 14 min); divided over 4 jobs, plus stress S1 S3 S4 S5 S6 S7 and the GPU rows |
| full | about 5 h planned, **not measured** | all 276+ pairwise rows (65 min of row time), the J and RES2 journeys, then S2 (2 h) and S8 (2 h), which run one after the other |

Times grow with the load of the machine: the first real run of a version on the owner's Toolbx replaces the planned ones (edit this table with the measured seconds from `summary.md`).

## On a FAIL

1. **Reproduce** it alone: `python qa/matrix/run_matrix.py --target installed --select <ID>` (or the stress / scenario runner of the row) and read `stages/<stage>.log`. A row that fails only when the machine is loaded: run it again alone; a time limit is a finding only if it also fails alone.
2. **Write it down**: `qa/reports/<version>/bugs/BUG-NNN.md` (what was done, expected, got, the exact command, the row id). A FAIL of the QA tools themselves is fixed in `qa/`, not recorded as a product bug. A BLOCKED row is not a bug: fix the network and run again.
3. **Failing test first**: `tests/test_regression.py` (marker `regression`), red before the fix (skill `audit-and-regression`, `test-first`).
4. **Fix** on a feature worktree, merge, release the next patch.
5. **Rerun the failed rows** on the new version (`--select <IDs>`), then the level again.
6. **Never edit a threshold, an expected line or a limit to make a row pass.** If a limit is wrong, change it in its own commit with the reason, before the run, and say so in the summary.
