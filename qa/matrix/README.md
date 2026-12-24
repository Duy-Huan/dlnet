# The QA matrix

Every way a user can use DLNet is a scenario, and a test proves it. The matrix runs against the
REAL installed product (the release rpm in a clean Fedora container and in the Toolbx container
`ai-agents`), never against a checkout.

| File | What it is |
|---|---|
| `inventory.py` / `inventory.json` | The flow inventory, **generated from the code**: every CLI command and option (`dlnet.cli.build_parser()`), MCP tool / prompt / resource / method, dashboard page / form / endpoint / state, MCP client, domain plugin, install channel and lifecycle step. `inventory.json` is the committed snapshot (`python qa/matrix/inventory.py --write` in the dev container; `--check` fails when it is stale). |
| `axes.yaml` | The axes (environment, entry point, operation, data kind, failure branch, path style), which values can be combined, the exhaustive sub-matrices and the channels. |
| `generate.py` | Stdlib all-pairs generator + exhaustive sub-matrices. Writes `matrix.json` (the scenarios) and `matrix.md` (the human view, including the list of what is **not** automated). `--check` fails when they are stale. |
| `scenarios.py` | What each scenario is: axes, what it `covers` (inventory ids), exact steps, machine-checkable Expected lines, tier. |
| `support/` | Scripts that run **inside the target** on the bundled Python (`dlnet run-script`): the probes, the row engine `row.py`, the lifecycle script `lifecycle.sh`. `ui_drive.py` is the exception: it drives the dashboard shell of 2.9.0 (six sections, Chat toggle, Jobs popover, Settings gear) by mouse and by keyboard with Playwright over the system Chromium, on a Python venv `/opt/qa-pw` that the runner installs (need `browser-drive`). |
| `support/row_extra.py`, `support/journey.py`, `support/fake_mlflow.py`, `support/port_holder.py` | v2.10.0: the extra operations and failures of the rows (example, toolbox, plot, vendor, project, git, worktree, ide, mlflow; no `gh`, a signed-out `gh`, a git conflict, a hand-edited vendored file, no IDE server, no jupyter, low memory), the journeys, a scripted MLflow REST server (state kept across a restart) and a process that holds a port under the name `fakeleaf` (a stand-in for LeafGit). `journey_titles.py` holds the titles and what each journey covers. |
| `run_matrix.py` | The runner (below). |
| `matrix.md`, `matrix.json` | Generated. Do not edit. |
| `../../tests/test_qa_matrix.py` | The proof: fails when a flow is in no scenario, a scenario names something gone, a valid pair is uncovered, an automated scenario asserts nothing, or a generated file is stale. Needs no podman. |

## The installed target

`--target installed --container ai-agents` tests the DLNet that is already in the Toolbx and never installs, removes, downgrades or reinstalls a package (`tests/test_qa_installed.py` records every command and fails on one). The old `--target toolbox` refuses to start when DLNet is installed (it would remove the owner's program). Rows that install or remove (LC-*, UPG-*, J7) and rows that need the default ports (J11) run in fresh containers by themselves (they need `--rpm` or `--version`; otherwise they are SKIPPED with that reason). A before/after check of `rpm -q`, `~/.dlnet`, `~/.config`, `~/.claude*`, `~/.codex` is the row `GUARD-owner-files`. A failed network row whose probe (plain bash, outside DLNet) shows the network is gone is BLOCKED and runs again at the end. `--sample N --seed S` runs N seeded pairwise rows; `--results-json` writes the rows for `qa/release_qa.py`.

## What is covered, and how

- **Flows in the inventory: 100%.** A scenario `covers` the ids it exercises; the test fails if an id is in no scenario or a scenario names an id that no longer exists.
- **All-pairs over the axes.** Every valid pair of values of two axes appears in at least one `PW-nnn` row (`requires:` in `axes.yaml` says which pairs are impossible, for example `port-busy` only exists for the HTTP entry points). `coverage()` recomputes it from the rows.
- **Exhaustive sub-matrices.** `EO-<entry>-<op>` (entry point x operation), `DD-<data>` (every data kind through design), `LC-<channel>-<step>` (install channel x lifecycle step).
- **Depth differs by scenario family, and the matrix says which.** `CLI-*` proves every option is accepted by the real parser of the installed binary; `MCP-*`, `UI-*`, `CLIENT-*`, `NET-*`, `OPS-*`, `RES-*`, `RES2-*` (a researcher journey per dataset: scikit-learn digits / wine / breast-cancer / diabetes, a seeded HSI scene and time series; real budget, verdict, Top-1 package, seed repeat), `START-*` (`dlnet start` on each plugin sample, `doctor`, `plugins`) exercise behaviour; `PW/EO/DD` rows run the operation and judge the outcome (success, a graceful refusal, or recovery after a kill).
- **Journeys x entries (exhaustive).** `axes.yaml` `journeys:` lists, for each of `J1`..`J9`, `J11`, the entries that can drive it (CLI, dashboard `ui`, `mcp-stdio`, `mcp-http`); a step is `setup` (the user's own tools, the same for every entry) or `act` (through the entry: a command for cli / ui, a tool for ui / MCP). The list is derived: an entry is valid only when every `act` step has a form for it (MCP has no git, vendor, project or IDE tool, so J2 and J8 are CLI and dashboard only). `tests/test_qa_matrix.py` compares the list with `journey.valid_entries()` and requires one scenario `J-<journey>-<entry>` per valid pair and none for an invalid one. J5 is tier `agent` (NOT RUN without `--agent`, and NOT RUN, exit 78, when the target has no signed-in AI CLI; never a failure), J6 needs `--upgrade-from`, J7 installs and removes the package in a fresh container, J11 is `serial` (default ports 8780 / 8781, run alone after the parallel pool), and `J-J8-github` (real GitHub) is human tier. `python qa/matrix/support/journey.py J3 ui --dry-run` prints a plan and touches nothing.
- **Operation x failure.** Every failure branch that `requires` allows for an operation is a pairwise row (`test_every_failure_has_a_verdict_and_every_operation_gets_each_failure_it_allows`) and every failure has a verdict in `row.py` `MUST_FAIL`. Verdicts that need more than refused-or-ok (the message names `gh`, the edited file, the IDE server, the holder of a busy port; no conflict markers committed) are in `row_extra.judge_extra`.
- **Tiers.** `automated` runs on a real install; `agent` needs a logged-in AI CLI; `human` cannot run on this machine (macOS, Windows, pipx/uv/wheel, container image, dead-server error pages) and carries its exact steps. Every report lists them under "Not automated".

## Running

```sh
python qa/matrix/run_matrix.py --version 2.5.0 --target container          # downloads the release assets
python qa/matrix/run_matrix.py --rpm dist/DLNet-2.6.0-linux-x64.rpm --version 2.6.0 --target toolbox --jobs 3
python qa/matrix/run_matrix.py --version 2.6.0 --upgrade-from 2.5.0 --target container   # the update path
python qa/matrix/run_matrix.py --version 2.5.0 --group CLI,MCP --select PW-001
python qa/matrix/run_matrix.py --dry-run                                     # select and report, no podman
```

Reports go to `qa/reports/<version>/matrix-<date>-<target>.md` (a pass / fail / skip table, the human-tier list, the tail of every failure) with full failure logs in `matrix-<date>-<target>-logs/` and the dashboard screenshots in `ui-screenshots/` (copied from the run's `artifacts-<target>/`). A skip always says why. Failed scenarios are root-caused: a scenario bug is fixed in `support/`, a product bug is written to `qa/reports/<version>/bugs/BUG-NNN.md`.

`--upgrade-from X` installs release X (a GitHub rpm asset; only releases that publish an rpm, today 2.5.0 onward) or `--upgrade-from-rpm PATH` a local old rpm (offline),  lets it write a workspace (design, trial, sweep plan), updates to the version under test (`--update-via dnf|dlnet`), then runs the matrix; `UPG-workspace` checks that the old workspace opens. Run it on every new release.

Podman bind mounts need a path the engine can see: the runner uses `/tmp` instead of the sandbox's default temp directory. The toolbox run uses a throwaway HOME and workspace per scenario and removes the package afterwards; it never touches the user's real `~/.config` or workspace.

## After a change

- A new CLI option, MCP tool, UI page or client: run `python qa/matrix/inventory.py --write` and `python qa/matrix/generate.py`; the test then names what lacks a scenario. Add the scenario (usually nothing: the per-command probes pick up options by themselves).
- A new axis value: edit `axes.yaml`, regenerate. Add a data generator to `support/lib.py` (`make_data`) for a new data kind.
- Commit `inventory.json`, `matrix.json` and `matrix.md` with the change.

The version under test is `--version Y` (downloaded) or `--rpm PATH` named `DLNet-Y-linux-x64.rpm`; the runner refuses the same or a newer old version, a missing new package and a name it cannot read a version from (`plan_upgrade`, tested in `tests/test_qa_matrix.py`). Recipe for the 2.5.0 -> 2.6.0 path: `python qa/matrix/run_matrix.py --upgrade-from 2.5.0 --version 2.6.0 --target container` once the 2.6.0 release has its rpm; before that, build the rpm from the dev head (`/tmp` build as in the research round), rename it `DLNet-2.6.0-linux-x64.rpm` and pass `--rpm`.

## Findings from the v2.10.0 extension

Running the new rows and journeys for real in the dev image found two product bugs, written to `qa/reports/2.10.0/bugs/`: BUG-019 (`git commit --all` in an unresolved merge commits conflict markers; the row `git-conflict x git-commit` now requires the refusal) and BUG-020 (`ide start --port <busy>` waits and does not name the holder; the row `ui ide-start [port-busy]` now requires `in use by`). `example-run` is SKIPPED where `nbclient` is not installed, and `ide-start` where there is no code-server; both say so in the report.

## Pending features

A scenario with `pending` in `scenarios.py` is for a feature that is not built yet (today the Chat of v2.7.0: since 2.9.0 the dock of the Chat toggle, a placeholder until the chat package fills it; `CHAT-drive-mouse`, `CHAT-drive-keyboard`, driven by `support/chat_drive.py` against the fake `claude`/`codex`/`agy` CLIs of `support/fake_agent.py` placed on PATH in the target). It runs for real and must fail cleanly: the script prints `CHAT FEATURE MISSING: <what>` and exits 1, and the report shows PENDING with that reason (listed under "Pending features", not counted as a failure). A crash without the marker is a FAIL. When the feature works the run reports UNEXPECTED PASS and exits 1: delete `pending`, add the new inventory ids to `covers`, adjust `CHAT_NAMES` in `chat_drive.py` to the final UI strings.
