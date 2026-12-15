# Install and agent-integration scenarios

Runnable acceptance scenarios for the installed product (RPM, MCP stdio and HTTP, client registration, update and uninstall, real agent CLIs). They are run by [`qa/run_scenarios.py`](../run_scenarios.py) and referenced by ID from [`upgrade/`](../../upgrade/README.md) and from group **I** of [`qa/CHECKLIST.md`](../CHECKLIST.md).

## Groups

| Group | Covers |
|---|---|
| `INST` | rpm install, `dlnet --version`, `dlnet selfcheck`, `rpm -e` leaves no `/opt/dlnet` and no `/usr/bin/dlnet` |
| `UPD` | `dlnet update --check` (needs the update feature) |
| `UNI` | `dlnet uninstall --dry-run` / `--yes` leave no `~/.dlnet`, no `dlnet` client entry, keep the workspace (needs the update feature) |
| `MCP` | `dlnet mcp --stdio` driven by raw JSON-RPC; `dlnet serve` bearer refusal |
| `REG` | `dlnet mcp register claude / codex / antigravity` against throwaway config files |
| `AGENT` | real `claude -p`, `codex exec`, `agy -p` sessions |

## File format

One file per scenario, `<ID>.md`:

```markdown
---
id: INST-001
title: One line
automated: yes            # yes | agent | human
needs: [rpm, feature:update, cli:claude]
timeout: 300              # seconds for the Steps block
---
## Preconditions     prose
## Steps             ```sh blocks, run in order in one bash script
## Expected          ```expect lines (below)
## Cleanup           ```sh blocks, always run, even after a failure
## Notes             prose
```

Agent-tier files add an `## Agent prompt` block with the prompt the agent receives.

Front matter is flat `key: value`; lists are `[a, b]` (no PyYAML needed).

**Tiers.** `yes` runs by default. `agent` runs only with `--agent`, needs a logged-in CLI, is retried once, and is never run in public CI. `human` is never run by the runner (reported `NOT RUN`).

**Needs.** `rpm` (dlnet is installed), `cli:NAME` (the command exists), `feature:update`, `feature:mcp-stdio`, `feature:mcp-register` (probed on the installed dlnet). An unmet need gives `SKIPPED(needs ...)`, so scenarios for features not merged yet skip instead of failing. A step may `exit 77` to skip (for example when no credentials exist).

**Environment of Steps.** `SCRATCH` (removed afterwards), `HOME=$SCRATCH/home`, `CODEX_HOME`, `DLNET_WORKSPACE`, `REAL_HOME` (read only; copy a credential file from it, never write), `SUDO` (empty in a container, `sudo -n` in toolbox). The exit code of the script is the exit code of its last command; use `echo MARKER` and `stdout contains:` to assert on branches.

**Expected lines.**

| Line | Meaning |
|---|---|
| `exit N` | exit code of the Steps script |
| `stdout contains: TEXT` / `stdout not contains: TEXT` | substring of the combined output |
| `file PATH contains: TEXT` | the file exists in the target and holds TEXT (`$VARS` expand) |
| `file PATH absent` / `file PATH exists` | presence of a file (use markers for directories) |

Agent scenarios pass on a `dlnet_*` tool call in the transcript and the expected workspace files, never on the model's prose.

## Running

```sh
python qa/run_scenarios.py --rpm dist/DLNet-X-linux-x64.rpm --target container
python qa/run_scenarios.py --version X.Y.Z --target toolbox --group INST
python qa/run_scenarios.py --rpm X.rpm --select MCP-001,MCP-002 --keep
python qa/run_scenarios.py --rpm X.rpm --agent          # include the agent tier
python qa/run_scenarios.py --dry-run --group REG        # parse and report, no podman
```

`container` uses a throwaway Fedora container (rpm mounted). `toolbox` uses `podman exec ai-agents bash -lc` with a throwaway HOME under `/tmp` and removes the package and the scratch directory afterwards. The report goes to `qa/reports/<version>/install-<date>.md` with PASS / FAIL / SKIPPED(reason) / NOT RUN, the tail of failing output, the Fedora release and the CLI versions. The exit code is 1 when a selected scenario FAILs.
