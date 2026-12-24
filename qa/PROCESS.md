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
| `--no-update` | skip stage 1 (test what is there) |
| `--agent` | also the agent stage: a real AI agent runs one experiment; it spends the owner's quota |
| `--jobs N` | parallel matrix rows (default: cores // 4, so at most half the cores; all child runners run under `nice`) |
| `--ignore PATH` | a path under HOME that changes by itself (an app of yours); it is listed in the report |
| `--rpm PATH` | the release rpm of the installed version for the rows that run in fresh containers (else cached or downloaded) |

Stages, in this order, each with its own result (PASS, FAIL, SKIPPED, BLOCKED, NOT RUN) and log (`stages/<name>.log` in the report folder):

1. **update**: refuses, with names, while a DLNet process of yours (training, dashboard, MCP server) runs in the container. Then `dlnet update --check`, `dlnet update --yes` when a newer release exists, `dlnet env setup` when `~/.dlnet/gpu` exists, `dlnet doctor`. This is the only stage that changes your install, and only through these commands. Nothing newer: it goes on with what is there.
2. **checklist**: `qa/checklist_gen.py` spec is whole, `qa/checklist.md` is current, the number of gaps did not grow.
3. **matrix**: `qa/matrix/run_matrix.py --target installed`.
4. **regression**: `qa/scenarios/REG-*` on the installed product (the bug-by-bug black-box checks come with milestone 2, `qa/regression.md`).
5. **stress**: `qa/stress/run_stress.py` rows in fresh containers with the same release package.
6. **gpu**: design, kill + resume and study on the real GPU; `~/.dlnet/gpu` is linked read-only into the scratch HOME. SKIPPED when there is no GPU environment.
7. **agent**: `--agent` only.
8. **report**: `qa/reports/<version>/results.json`, `summary.md`, `checklist.md`, `stages/`.

## What it never does to your machine

Stages 2 to 7 never install, remove, downgrade or reinstall a package, never use sudo, never kill by pattern (only a PID it started), and never write outside a scratch folder `/tmp/dlnet-qa*` of the container: own HOME, workspace, registry, Claude and Codex config, free ports, no MLflow server, no GitHub write. Rows that must install or need the default ports (LC-*, UPG-*, J7, J11) run in fresh containers. Every script is audited before it is sent (`qa/guard.py`), shell guards refuse what the audit cannot see, and the package version and the files in `~/.dlnet`, `~/.config`, `~/.claude*`, `~/.codex`, `~/dlnet-workspace`, `~/dlnet-projects` are compared before and after every stage: a difference is a FAIL (`GUARD-<stage>` rows).

## Result states

PASS; FAIL (the product or the QA tools are wrong); SKIPPED (with the reason: a tool is not in the container, no GPU, no package); BLOCKED (the environment stopped it, e.g. `api.github.com` not reachable, proved by a plain-bash probe made when the row failed; the row is run again at the end of the run and is never counted as PASS); NOT RUN (a human step, the checklist lists its exact steps). `results.json` holds one row per id with state, seconds, reason; its schema is in `qa/results.py`.

## The verdict

`stable` only if no row FAILed, nothing is BLOCKED, the checklist, matrix, regression, stress, gpu and agent stages passed, and the long stress rows S2 and S8 ran and passed. Otherwise `not stable` with the list of what is missing. The rule is `verdict()` in `qa/results.py`; there is no option to change it.

## Measured times

| Level | Measured | Notes |
|---|---|---|
| quick | see `qa/reports/<version>/summary.md` of your own run | first measurement: MEASURED-QUICK |
| standard | not measured yet | about 90 min planned |
| full | not measured yet | stress rows S2 and S8 alone are 2 h each |

## On a FAIL

1. **Reproduce** it alone: `python qa/matrix/run_matrix.py --target installed --select <ID>` (or the stress / scenario runner of the row) and read `stages/<stage>.log`. A row that fails only when the machine is loaded: run it again alone; a time limit is a finding only if it also fails alone.
2. **Write it down**: `qa/reports/<version>/bugs/BUG-NNN.md` (what was done, expected, got, the exact command, the row id). A FAIL of the QA tools themselves is fixed in `qa/`, not recorded as a product bug. A BLOCKED row is not a bug: fix the network and run again.
3. **Failing test first**: `tests/test_regression.py` (marker `regression`), red before the fix (skill `audit-and-regression`, `test-first`).
4. **Fix** on a feature worktree, merge, release the next patch.
5. **Rerun the failed rows** on the new version (`--select <IDs>`), then the level again.
6. **Never edit a threshold, an expected line or a limit to make a row pass.** If a limit is wrong, change it in its own commit with the reason, before the run, and say so in the summary.
