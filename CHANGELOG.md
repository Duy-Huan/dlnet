# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning follows [SemVer](https://semver.org/) (before 1.0: bump minor when adding features or changing behavior, bump patch when fixing bugs).

Rule: every user-visible change must add a line to `[Unreleased]` in the same commit. On release, rename `[Unreleased]` to `[x.y.z] - YYYY-MM-DD` and bump the version in `pyproject.toml` and `dlnet/__init__.py`. See `agent.md` §11 and `skills/release/SKILL.md`.

## [Unreleased]

## [2.11.0] - 2026-12-23

### Added
- **An agent can do the whole experiment without a shell (BUG-035)**: `commit` and `train` in the MCP tool `dlnet_experiment`, on the command line (`dlnet exp commit E012 "what changed"`, `dlnet exp train E012 [--seeds 1,2,3] [--device cuda]`) and in `dlnet.exp`. `commit` records every change of the worktree on the experiment's branch; `train` runs the project's `scripts/train.py` there in the project's python, as a job with a log, only from a committed tree and never next to another training. The line `dlnet exp start` prints now names the permission the agent needs (`--permission accept_edits`), and `dlnet chat --exp` says when its level only reads. `merge` and `close` still need `full` or your Allow.
- **Experiment cycle from an AI agent and from the browser** (v2.11.0, package `exp-ui-mcp`, `dlnet/exp_service.py`, `mcp_tools_exp.py`, `exp/summary.py`, `ui/js/pages/project_exp.js`): MCP tool `dlnet_experiment` (`list`, `status`, `start`, `update`, `validate`, `merge`, `close`; `destructiveHint`) and a new **Experiments** tab on the Projects page: a table (state, agent, runs, best metric with seeds, provisional verdict in the words of `dlnet exp status`, MLflow link when configured), **Validate** (every gate step with its reason and fix; the project's tests run as a job with a log and a **Cancel** button), **Merge** (only after a passing validate of the same commit and the same main; asks for confirmation; a tie or below-best shows which accept is needed and why, never pre-ticked, with the reason required), **Update from main** (conflicts listed with files and what to do), **Close** (reason required; says what happens to runs, branch and log row). `dlnet exp validate|merge` gained `--progress` and `--report FILE`; the report has `needs`; `dlnet exp status` prints the provisional verdict. **Who may write is decided by the caller, not by the server's environment**: `guard.acting_as` marks every tool call of the MCP server as an agent's (HTTP: no level; stdio: the level of the chat turn), so `merge`, `close` and every gitops writer refuse an agent below `full` even though the HTTP server process carries no agent variable; a refused call (`E-CONFIRM`) becomes a request the user allows once on the Experiments tab; `dlnet_write_file` into a registered project on `main` is refused for an agent. `dlnet doctor`: a port held by DLNet itself is `running` (it used to warn "in use ... stop that program"); new `leafgit` check (installed, port 8765, no conflict). User guide section "DLNet + leafgit in one toolbox"; QA journey J10 (the cycle through CLI, MCP stdio and HTTP, dashboard) and J11 (side by side with a stand-in leafgit on 8765). Review hardening: an approved `close` carries its permission explicitly (it failed in a stdio server started by `dlnet chat`, which inherits `DLNET_AGENT_SESSION=1`); a `validate` that an agent asked for keeps the agent session variables and the caller's level (only a `merge` that a person asked for or allowed runs as a person, so a `conftest.py` in the project cannot run `dlnet exp merge` as a person); the MCP tool no longer takes `python` (an agent must not choose the program whose exit code decides step 2; for an agent the gate report names the python used and where it came from); the approved branch head and main go to the merge job (`dlnet exp merge --expect-head/--expect-target`) and the merge is refused, under the lock, when either moved since the user allowed it.
- **Experiment merge gate** (v2.11.0, package `exp-merge-gate`, `dlnet/exp/gate.py`, `verdict.py`, `mergetree.py`, `landing.py`): `dlnet exp validate E012 [--json]` runs five steps and reports each as ok / failed / skipped with the reason and what to do, changing nothing: (1) the tree is clean, nothing runs, `main`'s checkout (if any) is clean and a merge into the CURRENT `main` has no conflict (`git merge-tree`, no checkout); (2) the project's own `pytest` on the merged result in a scratch checkout; (3) `project check` on that result, the shared data against `data/manifest.json` (a script that writes through the `data/` links is caught), no real data file in the experiment, no change of the manifest or the splits; (4) the verdict against the baseline (`--baseline`, else the one the log names, else the best result on `main`) on the validation metric with at least 3 shared seeds through `dlnet.stats` (paired t-test, Holm, difference above the seed noise): only `better` passes, `tie` needs `--accept tie --reason`, `worse` and too few seeds never pass, test is reported and never decides; (5) every run came from a clean commit on the branch with the same data version, split and epochs as the baseline. The report also says how the choice of baseline and repeated validation affect the claim and counts the validations (the merged row says `validated 3x`). `dlnet exp merge E012 [--tag]` runs the same steps under `exp.main_lock` and merges `--no-ff` with `exp(E012): <hypothesis> | <metric> <value> vs <baseline> | mlflow:<link>`, the log row `merged` inside that commit, optional tag `exp/E012`; `main` moves in one compare-and-swap `update-ref` and is put back exactly if anything after the commit fails; it works with `main` checked out in the project folder (refused when that checkout is dirty) and without. `experiments/LOG.md` merges by row (union by ID) in `exp merge` and `exp update`; the same ID changed on both sides stays a conflict; no other file is resolved. `dlnet exp close E012 --reason "..."` records `rejected` with the numbers in one log-and-config commit on `main` (no checkout), removes the worktree, keeps the branch as `dlnet/archive/E012` (`--delete-branch`), and refuses while an agent or a trial runs there, with uncommitted work (`--discard-uncommitted`) or an open merge; the runs are copied to `runs/archive/E012` first (`--discard-runs`), as `merge` does. Runs now record `epochs` and `split_sha256` (`project/runinfo.py`). Review hardening: no run disappears silently (unreadable, unfinished, non-finite, missing metric, missing or repeated seed: step 5 names the run); both sides need exactly the same seeds (`seeds_differ`); the direction of the metric comes from whole words and an unknown name is refused; only `val_*` decides; code changed after the runs fails step 5 (a change that came from `main` is a note); the project's tests run in the project's python (`test_python`, `.venv`, `--python`, never the installed `dlnet`); a merge killed after `main` moved is repaired on the next run; baseline runs must come from `main`; `--accept below-best` (repeatable `--accept`); notes for deleted/changed tests and metric-like files; the archive is a copy. Python API: `dlnet.exp.validate|merge|close`, `Options`, `report_shape()`.
- **Closed three gaps of the worktree package**: an agent session (`DLNET_AGENT_SESSION=1`) can no longer switch `protect_main` or `default_branch` off (`dlnet project config --set` and `gitops.project.update_config` refuse; handlers that serve an agent pass `via_agent=True`); `exp merge` and `exp close` write on `main`, so an agent may run them only at the permission level `full` (the chat runner now sets `DLNET_AGENT_PERMISSION`; unknown means the lowest); `dlnet git push` takes a plain local branch name only and pushes `refs/heads/<name>`, so `HEAD:main`, `+dlnet/exp/...`, `a:b`, `refs/...` and a tag cannot get around the push rules, and `dlnet git release` never pushes a tag `exp/*`.
- **Experiment worktrees** (v2.11.0, package `exp-worktree`, `dlnet/exp/`): `dlnet exp start [E012] "hypothesis" [--from main] [--agent claude|codex|agy] [--model M]` creates the log row and `configs/exp/E012.yaml` (through the same code as `dlnet project exp new`, which gained an optional `exp_id`), commits them as the first commit of branch `dlnet/exp/E012-<slug>` in a `git worktree` at `.dlnet/worktrees/E012`, and records it in `.dlnet/registry/worktrees.json` (id, branch, base and base sha, agent, model, state, MLflow experiment; atomic writes under a lock, so two starts at once get different IDs). `E012` with no hypothesis starts a row that `project exp new` planned. `.dlnet/` is added to `<git-common-dir>/info/exclude`, so `git status` stays clean on main and in every worktree. `dlnet exp list|status|update E012` (`--json` on all): `update` merges the base branch into the experiment, restores a worktree folder deleted by hand, and lists conflicts without resolving them (finish with `dlnet git resolve --repo <worktree>`). It refuses a dirty base, an existing ID, a detached HEAD, a dirty tree and a worktree where something runs. The older `dlnet worktree add` worktrees (`.dlnet/worktree/`) are listed apart and are never experiments. The project's `data/` is linked into the worktree file by file (symbolic links, ignored like the data), so training and `dlnet project check` find the data without a copy while `runs/` stays in the worktree. Runs made in an experiment worktree carry `exp`, `branch`, `commit` and `seed` in `runs/<ID>/run.json` and `dlnet.exp`, `dlnet.branch`, `dlnet.commit` in the MLflow tags. `dlnet chat --exp E012` pins the agent session to the worktree (the experiment's agent and model are the defaults); one writing agent per worktree, a second session is read-only. `protect_main` (default on, `dlnet.project.yaml`): in an agent session, `dlnet git commit|push|pull|resolve|version|branch delete|stash apply` refuse on `main` (and on a detached HEAD at main), and a chat in a project checked out on `main` may only use `--permission ask`; experiment and archive branches are never pushed (`dlnet git push` refuses them). New error id `E-EXP`; Python API `dlnet.exp` (start, list_experiments, status, update, registry, running_in, runs, log_rows, main_lock, claim_agent, protect_main) for the merge gate and the dashboard/MCP packages that follow.
- **The module zoo as a toolbox** (package `toolbox-nn`, upgrade/v2.12.0.md scope 8): every registered zoo op is a toolbox entry `nn.<op>`, generated from the zoo registry in `dlnet/toolbox/nn.py` (no second list; a new op appears by itself and a test fails when it has no runnable example). `dlnet toolbox list|search|doc --domain nn` and `doc nn.<op>` give the summary, kinds in and out, parameters with defaults and choices, source paper or repository with the licence of that source, the cross-check status, parameter count and forward FLOPs of a small default instance and a runnable example (build, forward, backward, output shape). The cross-check status is read from `THIRD_PARTY.md` (`dlnet/toolbox/crosscheck.py`, stored in `dlnet/data/crosscheck.json` by `scripts/gen_docs.py`): `cross-checked` only where the text names the block in a comparison with the original code, otherwise `not cross-checked` with the reason (the `THIRD_PARTY.md` Cross-check paragraphs of the PyG graph layers and of the flash-linear-attention cores now name the ops their scripts build). `dlnet toolbox list --domain hsi` still does not import torch (the nn entries are generated on first use; `toolbox.domains()` names the domains without loading them). The dashboard Toolbox page gets the domain "Neural blocks (zoo)" with the kinds, licence, cross-check, size, parameters, **Copy as code**, **Copy the vendor command** and **Copy the vendored code** (a search opens every domain that has a match), and the MCP tool `dlnet_toolbox` describes `nn.<op>` with the same facts. Checked in a scripted headless Chromium with 260 more entries: search, domain open and close, ArrowLeft, detail and Copy, no console error, no task over 500 ms.
- **`dlnet vendor add nn.<op>`**: copies a zoo block and exactly the helpers it needs into `lib/` (the existing vendor closure and lock file; `from lib.nn import se`). The file header keeps the origin and the source with its licence (`Reference: <source> (licence of the source: ...)`, also for the older `zoo.<op>` form). The copy imports only torch and the standard library; a test vendors all 257 blocks into one project and runs them in an interpreter where `dlnet` cannot be imported, with the zoo block's weights, and the outputs match. `nn.avgpool`, `nn.conv` and `nn.maxpool` cannot be extracted (they import another DLNet module inside their body): `vendor add` refuses with that reason and writes nothing. `vendor check|update|sync` work for the nn entries.
- **`python scripts/verify_gpu.py`** (developer-facing): trains every network family of every plugin for one epoch on the real GPU, with the same Trainer as a design run, and names what fails. CI has no GPU, so a network that breaks only on CUDA (BUG-024) was invisible; the release checklist (`skills/release`) asks for this run before a version is called stable.

### Fixed
- **A chat or a job inside a project no longer blocks every merge (BUG-036)**: the folders `chats/` and `jobs/` that DLNet creates ignore themselves in git; they used to make the checkout of `main` look changed, which the merge gate refuses.
- **The agent that asks for the gate no longer blocks it (BUG-037)**: an agent window, an MCP server or an editor that only sits in the worktree does not stop `dlnet exp validate`, `merge`, `train` and `update` (a training or a script does); before, a call over HTTP or a click in the dashboard was refused because of the agent itself, and `update` refused the session that called it. `close` still waits for them.
- **The request of an agent reaches the dashboard (BUG-039)**: a refused `merge` or `close` is shown with **Allow** on the Experiments tab of every dashboard of the user, whatever workspace it was started with; `dlnet chat` and `dlnet ui` use different default folders, so the request was never seen. The refusal also names the command to run yourself (`dlnet exp merge E012`).
- **Refusals say what to act on (BUG-038)**: `dlnet project check` lists each error and warning; the gate names the changed files of `main` and the command of a program that runs in the worktree, and next to a tie the rule it applied (paired t-test, p < 0.05 and a difference above the seed noise) and what to do. The project template says in which order an experiment goes and to fix the number of seeds first; `scripts/train.py` marks a scratch run `+dirty` on the console.
- **A research project can pass its own merge gate (BUG-033)**: `scripts/train.py E001` of `dlnet project new` made one run per experiment, while `dlnet exp validate` needs three seeds on both sides. It now trains every seed of `seeds: [1, 2, 3]` (`configs/base.yaml`; `--seeds`) into `runs/E001/seed-N/`, prints mean and standard deviation, writes the mean and `seeds=3` into the log, and uses the GPU when there is one (`--device`, `train.device`); the synthetic data no longer change with the training seed.
- **An experiment worktree trains its own code (BUG-034)**: after `pip install -e .` in the project folder, `scripts/train.py` in `.dlnet/worktrees/E001` imported the package of the main checkout, so a change of the code was not measured, and the run was recorded under the experiment's commit. The scripts and `pytest` now put the `src/` of their own checkout first, and a run that would measure another checkout is refused. The project's own smoke test no longer needs the project's data (it failed, and with it step 2 of the gate, as soon as `data.source` was `file`), and the gate names the tests that failed. How to bring both fixes into a project made with 2.10: `doc/user-guide.md`, "Seeds and the GPU".
- **TabM trains on several targets and on multilabel targets (BUG-032)**: the loss of every ensemble member was only taken apart for a one-column target, so with `--target y1,y2` or a multilabel task every TabM network raised an error and was dropped from the search. Repeat a design of such a table: a TabM can now win it.
- **A network with a stored loss can be copied**: `copy.deepcopy` and `torch.save(model)` of a VAE raised "Only Tensors created explicitly by the user" after a training step.
- **The product container runs under an init process** (`init: true` in `compose.yaml`, `RunInit=true` in the Quadlet unit, `--init` in the documented `podman run -d` commands): `dlnet` is pid 1 and git leaves detached maintenance children that nobody reaped (this hung the coverage gate of a worktree).
- **`ci_local.py --podman` no longer leaves orphan containers or lets two gates share a worktree** (package `gate-guard`): the gate container now runs with `--init`, is named `dlnet-gate-<hash of the worktree path>` and labelled `dlnet.gate=<path>`, and is stopped (`podman stop`) when the script ends on Ctrl-C, SIGTERM or an exception. A second `--podman` run on a worktree whose gate container is still running exits 2 at once, naming the container, its start time, `podman stop <name>` and, for the orphan of a SIGKILLed `ci_local.py`, `podman rm -f <name>`. Finished containers never block (`--rm`); `--podman --full --coverage` is still one container. Regression tests in `tests/test_regression.py`.

## [2.10.1] - 2026-12-23

### Fixed
- **"Check for updates" on the dashboard works (BUG-031)**: the System page always said "not available in this build", because it read only the last line of the indented JSON of `dlnet update --check --json`, expected other field names, and took the exit code 1 (an update exists) for a failure. It now shows the installed and the latest version and the command to run (`dlnet update --yes`, or `dlnet update` where pip, pipx, uv or a container owns the install), and a failed check says why.
- **`python train.py --seed N` repeats (BUG-029)**: in every exported `train.py` the network was built before any seed was set, so the same seed gave other weights (SSRN on Indian Pines, 60 epochs: test 0.4792 and 0.4974); only the batch order was seeded. The seed is now set directly before the network is built, in the order the search uses, so a package starts from the weights the search gave that seed; the final retrain of `dlnet design` does the same. A trial that is stopped and resumed now gives the same weights as one that was not stopped (the checkpoint keeps the batch generator and the random state). **Packages exported by older versions keep the fault**: their `--seed` does not repeat, but their multi-seed means stay valid because the runs were independent; export again to get repeatable runs (there is no supported way to patch and re-seal an old package). The runs repeat on one machine with one torch version, not more: bit for bit on a CUDA GPU (100 of 100 runs measured) and on the CPU with one thread (`OMP_NUM_THREADS=1 python train.py ...`, 348 of 348); with several CPU threads about 4 % of the runs of an FFT network ended in other last bits.
- **`dlnet git commit` works in a repository without a commit (BUG-030)**: the branch lookup failed with "ambiguous argument 'HEAD'" before the first commit, so the first commit of a new project (CLI and dashboard) could not be made; it now reads the branch name from `symbolic-ref`.
- **The installed program (rpm, deb, exe) can use the GPU (BUG-028)**: `dlnet env setup` makes a real virtual environment `~/.dlnet/gpu` (`DLNET_GPU_ENV`) with a system Python 3.11 to 3.15, installs the torch of the table (BUG-023) and the wheel of the same DLNet version (`DLNET_WHEEL` = path or URL overrides the GitHub release) with the `design` extra and pytest, runs a matrix product on the device and writes a marker. A failed step names itself and the next `env setup` continues; `--dry-run` prints the commands and the disk needed (about 6 GB). From then on the installed program starts every command except `env`, `update`, `uninstall`, `doctor`, `version`, `completion` and `run-script` in that environment (`DLNET_BUNDLED=1` keeps the bundled CPU program); after `dlnet update` one stderr line says to run `dlnet env setup`. `dlnet doctor` reports the real GPU state, `dlnet uninstall --purge-env` removes the environment. A marker or interpreter that another user owns or that is world-writable is refused. The environment is started with `-P` (the current folder is never put first on `sys.path`, so a project folder with a `dlnet/` or `random.py` cannot run instead of DLNet); a dashboard or MCP server that was handed over still updates, uninstalls and diagnoses the installed program, not the environment; the wheel is checked against the digest GitHub reports; after `env setup` a running dashboard or MCP server must be started again to use the GPU; `env status` names the GPU environment folder and `doctor` no longer says the CPU runs the commands once the environment is ready.
- **The tests of an exported package run from any folder (BUG-027)**: every package has a `tests/conftest.py` that puts the package folder on `sys.path`, so `python -m pytest <package>/tests -q` no longer fails with `No module named 'model'`.
- **A machine without git says so (BUG-026)**: `dlnet git commit`, `worktree add`, `project new --git`, `project check` and the dashboard print "git is not installed, and this command needs it. Install it (sudo dnf install git ...)" with the error id `E-GIT-MISSING`, instead of "file not found: git". The `.rpm` and `.deb` now `Recommends: git`.
- **The installed program no longer starts itself as a Python (BUG-025)**: MCP `example run` (it always failed), the MCP client entry made when `dlnet` is not on PATH, the Claude status line helper, `dlnet env status` (it printed an argparse usage text as the torch of "a fresh Python") and the Jupyter start use `service.python()`, `run-script` or the program itself. A test sweeps `dlnet/**/*.py`: every use of `sys.executable` is in `service.py` or on a short list with a reason.
- **`dlnet env` reads the CUDA version of the new nvidia-smi (BUG-022)**: `CUDA UMD Version: 13.5` (header), `CUDA UMD version : 13.5` (`--version`) and `CUDA Version : 13.5` (`-q`) are accepted in any case; an unreadable version says "could not read the CUDA version" instead of "older than 12.6".
- **GPU wheel tags that exist (BUG-023)**: one table in `envsetup.py` (cu134 and cu132 with torch 2.15.0, cu130 and cu126 with 2.14.1, rocm7.2 with 2.14.1; the first row the driver can run; the reason says when the torch is older than the 2.15.0 DLNet is tested with). `--wheel` takes any tag of the table. A test ties the first row to the torch pin of `requirements.txt`; `scripts/verify_torch_wheels.py` asks the real PyTorch index whether every row exists.
- **CUDA: networks with a 3-D convolution can be built (BUG-024)**: `Trainer` converted the whole model to `channels_last`, which torch refuses for a 5-D weight, so SSRN, SSFTT, HybridSN, CNN3D, FNO2d and FAHM were dropped on a GPU. `core.to_channels_last` converts only the 4-D weights of 2-D convolutions. The leaderboard warning now names the families that raised an error and the first error.

## [2.10.0] - 2026-12-23

### Added
- **Toolbox function browser** (`dlnet/ui_toolbox.py`, `dlnet/ui/js/pages/toolbox.js`, package `toolbox-ui`): the Toolbox placeholder is now a tree by domain (hsi, plot) with search and a detail pane (summary, signature, citation, docstring, example, "Copy as code") and, for plot functions, a live preview drawn from sample data and sanitised before it is shown. New read-only routes `/api/toolbox`, `/api/toolbox/fn`, `/api/toolbox/preview`, `/api/toolbox/run_plot`. Results gets a **Ranking** tab (`ranking_bars`) and the **Confusion** tab draws `confusion_matrix` when the run holds `confusion.json`. Trials, Jobs and Commands stay as tabs.
- **Examples page of the dashboard** (`dlnet/ui_examples.py`, `dlnet/example_runall.py`, `ui/js/pages/examples.js`, `#/examples`): replaces the placeholder with a gallery of the packaged examples grouped by field (card: title, task, data, CPU runtime), tabs Built-in and My examples, an Open dialog (folder, git init, GitHub none / create / link, public or private named in the dialog) that calls the existing `dlnet.notebook` open flow, **Run all** (one job, live offset log, same log as Toolbox > Jobs), per-example Run, a results view with the benchmark table (designed network vs baselines, Holm p, verdict) and **Open in Editor** (`#/editor?folder=...`). New routes: `GET /api/examples`, `/api/examples/show`, `/api/examples/results`, `POST /api/examples/open`, `/api/examples/run`, `/api/examples/run_all`; only folders opened from the dashboard can be run or read.
- **`dlnet example open ID --jupyter`** (package `example-jupyter`): after the lab folder is created, starts `jupyter lab` rooted in it (`--ServerApp.root_dir`, loopback `127.0.0.1` by default; `--no-browser`, `--port N` and `--ip IP` are passed through, a non-loopback `--ip` prints a one-line warning). Uses `jupyter` from `PATH` or `python -m jupyterlab`; when missing it fails before copying anything with the new error id `E-JUPYTER-MISSING` that names `pip install jupyterlab` (the `notebook` extra already holds it; no new hard dependency). The dashboard form shows the options through `cli_schema`; the MCP tool `dlnet_example` has no `open` action and never starts Jupyter. Tests guard the `jupyter` binary and use `fake_bins` (argv, cwd, missing binary, exit code).
- **Stress rows S1..S8 for the installed product** (v2.10.0 QA, package `qa-stress`, QA code only): `python qa/stress/run_stress.py --version X [--select S1,S4] [--long] [--duration S] [--memory 8g] [--dry-run]` runs each row in its own throwaway Fedora container with the release rpm (the install and cleanup code of `qa/matrix/run_matrix.py`): 8 designs + 8 trials in parallel, 3 dashboard tabs polling, 200 concurrent MCP calls with wrong tokens, 1M-row tabular and 512x512x200 HSI data under a memory limit, 20 random SIGKILLs of a trial with resume, a full disk and a read-only workspace, the update chain N-2 -> N-1 -> N, and a long HSI design. Pass/fail limits are in `qa/stress/thresholds.yaml`; the report is `qa/reports/<version>/stress.md`. S2 and S8 take hours and only run with `--long`. See `qa/README.md`.
- **`dlnet vendor`: copy the DLNet code a project uses into its own `lib/`** (package `vendor-core`, `dlnet/vendor/`, experimental): `dlnet vendor add hsi.pca se model <run>/<design>` follows the AST closure of a toolbox function, zoo block or exported standalone `model.py` (same approach as `dlnet/standalone.py`), copies only the definitions it needs into `lib/`, rewrites the imports to relative ones and refuses (instead of importing silently) anything that would still need `dlnet` at run time, so a clean `git clone` runs with only numpy/torch. Writes `lib/MANIFEST.json` (DLNet version, origin module, LF-normalised sha256 and paper reference per file), `lib/LICENSES/README.md` (DLNet is UNLICENSED: vendoring is marked experimental) and a minimal `requirements.txt`. `vendor sync` vendors what scripts and notebooks use, `vendor check` detects hand edits, stale or missing files, a `dlnet` import and an incomplete closure (also `vendor.check(project) -> list[Problem]` for `dlnet project check`), `vendor update` shows the diff and refuses to overwrite hand-edited files without `--force`. `vendor.bootstrap_cells()` / `bootstrap_percent()` generate the notebook bootstrap cells (`sys.path`, `from lib import ...`, `lib.env_check()`).
- **Research project template** (v2.10.0, package `project-template`, `dlnet/project/`): `dlnet project new NAME [--dest DIR] [--git] [--github create|owner/name] [--visibility]` writes the long-running layout (`pyproject.toml`, `src/<pkg>/` with `data.py`, `models/`, `losses.py`, `metrics.py`, `training.py`, `lib/`; `configs/base.yaml`, `configs/exp/`; `data/README.md`, `data/manifest.json`; `splits/`; `notebooks/`; `scripts/train.py|eval.py|make_figures.py`; `tests/`; `experiments/LOG.md`; ignored `runs/`; `paper/figures|tables`; `requirements.lock`; `AGENTS.md` with a `CLAUDE.md` link; `.agents/memory.md`; `.gitignore`; `.gitattributes`). `--template research` is the default; `--template bare` gives the 2.9.0 repository-only behaviour (`dlnet.project.yaml`, `AGENTS.md`, git branches), and `--dest`, `--git` and `--github` never change the template. Log statuses `merged` and `rejected` are reserved for the experiment merge and close of v2.11.0; the parser and `project check` accept them and refuse unknown statuses. `dlnet project check` also verifies, in a research project, that the config of every logged experiment is committed and unchanged, data hashes match the manifest, splits are fixed, the lock file exists and runs came from a clean commit; `dlnet project promote LAB_DIR` brings a lab into `notebooks/` as an experiment (safe to repeat); `dlnet project exp new "hypothesis"` allocates `E0NN`, its config file and a `planned` row in `experiments/LOG.md` (one machine-readable table: ID, hypothesis, config, commit, data, result, mlflow, status). `lib/` holds copies of the stdlib-only log, manifest and run helpers, so the project's own tests pass with `python -I` after `pip install -e .` without DLNet. `dlnet chat --project DIR` runs the agent CLI inside the project folder (DLNet's tools keep using `--workspace`). New skill `dlnet-research-project` (eleven user skills). `project check` now accepts `data/*` as the `data/` ignore entry.
- **MLflow tracking** (v2.10.0, package `mlflow-track`, `dlnet mlflow set|status|off|sync`, MCP tool `dlnet_mlflow`): every training run can be recorded on your own MLflow server (for example a mini PC on your LAN) with no `mlflow` package. `dlnet/mlflow_log.py` (standard library only, MLflow REST `/api/2.0/mlflow/...`) is copied next to `core.py` into every exported package and imported optionally by it; `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_TRACKING_TOKEN` or `MLFLOW_TRACKING_USERNAME`/`MLFLOW_TRACKING_PASSWORD` switch it on. Per epoch `log-batch` with `step=epoch`; params from `config.yaml`, tags (`dlnet.trial_id`, `dlnet.package`, git sha, parent run); final `val_*`/`test_*`; artifacts `config.yaml`, `report.md`, `metrics.jsonl` (weights only with `DLNET_MLFLOW_MODEL=1`). Tracking never stops training: 3 s timeout, the first failure prints one warning and turns MLflow off for the run; `<trial>/mlflow.json` keeps the run id and last epoch so a resumed run repeats no step. `dlnet mlflow set` stores `<workspace>/mlflow.json` (mode 0600, not readable through the file tools); trials, sweeps, the dashboard and `dlnet design` (a parent run plus one child run per Top-K entry) get the settings, a Colab trial is recorded from this machine after it finishes, and `dlnet mlflow sync` backfills or completes runs (safe to repeat). The trial page shows "Open in MLflow". New error ids `E-MLFLOW-UNREACHABLE` and `E-MLFLOW-AUTH`. A package exported before 2.10.0 trains as before; a trial of it gets the current `core.py` and `mlflow_log.py`.
- **Projects pages in the dashboard** (package `projects-ui`, `#/projects`, `dlnet/projects_service.py`, `/api/projects/*`): the Projects placeholder is replaced by a project list (name, path, branch, changed files, GitHub link, sync state; New project, Open folder), a **New project wizard** (name and folder, empty or a tabular / image / HSI template, git init on `main` + `dev`, agent memory, Git LFS, GitHub none / public / private: a GitHub repository is created only after its visibility is typed back), **Git & Sync** (commit graph with branch lanes and a row for uncommitted changes, changes with checkboxes and Commit / Commit and push / Push, branch switcher with stash-and-switch, live diff with revert per hunk and per file, per-hunk conflict resolution (mine, theirs, both, both reversed), versions, stash), **Worktrees**, **GitHub** (sign-in state, visibility as GitHub reports it now, make public / private with a typed confirmation, issues, pull requests and releases read-only) and **Health** (`dlnet project check`). The routes call `dlnet.gitops` through a small service layer that serves registered projects only, ignores any `force` field (a push is never forced, a push that is behind is refused) and offers no way to delete a remote repository or branch. `dlnet.gitops.project.new_project` gained `agent_memory`, `lfs` and `extra_files`; `repo.log_graph` is now topologically ordered. See `doc/ui.md`.

### Changed
- **QA matrix extended for v2.10.0** (package `qa-extend`, QA code only): `qa/matrix/axes.yaml` gains 14 operations (`example-open|check|run`, `toolbox-doc`, `plot`, `vendor-add|check`, `project-new|check`, `git-commit`, `worktree-add`, `ide-start`, `mlflow-set|status`), the failures `gh-missing`, `gh-not-signed-in`, `git-conflict`, `vendor-hand-edited`, `ide-missing`, `jupyter-missing`, `low-memory` (and `port-busy` for `ide-start`, with the holder named) and the data kind `hsi-block-split`; ten journeys `J1`..`J9`, `J11` (`support/journey.py`) run through every entry that can drive them (`J-<journey>-<entry>`, CLI, dashboard, MCP stdio and HTTP; J5 is tier `agent` and NOT RUN without a signed-in AI CLI, J8 on real GitHub is human tier, J11 runs alone on the default ports); a scripted MLflow REST server (`support/fake_mlflow.py`) and a port holder (`support/port_holder.py`); `tests/test_qa_matrix.py` proves flows, pairs, journey x entry and operation x failure at 100%. Found on the way: BUG-019 (`dlnet git commit --all` commits conflict markers in an unresolved merge) and BUG-020 (`dlnet ide start --port` does not name the holder of a busy port), written to `qa/reports/2.10.0/bugs/`.
- **Toolbox and Examples are real dashboard pages** (package `ui-pages`; Run and Run all start `run-script` in the installed (frozen) program instead of `dlnet example.py`, Run all through a small entry file `<workspace>/examples/run_all.py`; `opened.json` is replaced atomically; merges the finished branches `toolbox-ui-2` and `examples-ui-2` into 2.10): the placeholder module `ui/js/pages/coming.js`, its `coming.*` strings and its tests are removed because no page uses them any more. Reviewed as new code: the Examples Open call now refuses a relative destination, a project name outside `[A-Za-z0-9._-]` (it was written unchecked into `dlnet.project.yaml` and `AGENTS.md`) and a GitHub target that starts with `-`; a registry entry naming an example this DLNet does not ship no longer breaks the gallery; the Toolbox SVG sanitiser drops every element outside the SVG namespace (an XHTML `<img>` would have become a live element when imported). The Open dialog shows the `dlnet example open ... --jupyter` line as text to copy (the server never starts Jupyter); the Toolbox count says "1 function". The QA UI drive (`qa/matrix/support/ui_drive.py`) walks both pages by mouse and by keyboard.
- **QA matrix extended for v2.10.0** (package `qa-extend`, QA code only): `qa/matrix/axes.yaml` gains 14 operations (`example-open|check|run`, `toolbox-doc`, `plot`, `vendor-add|check`, `project-new|check`, `git-commit`, `worktree-add`, `ide-start`, `mlflow-set|status`), the failures `gh-missing`, `gh-not-signed-in`, `git-conflict`, `vendor-hand-edited`, `ide-missing`, `jupyter-missing`, `low-memory` (and `port-busy` for `ide-start`, with the holder named) and the data kind `hsi-block-split`; ten journeys `J1`..`J9`, `J11` (`support/journey.py`) run through every entry that can drive them (`J-<journey>-<entry>`, CLI, dashboard, MCP stdio and HTTP; J5 is tier `agent` and NOT RUN without a signed-in AI CLI, J8 on real GitHub is human tier, J11 runs alone on the default ports); a scripted MLflow REST server (`support/fake_mlflow.py`) and a port holder (`support/port_holder.py`); `tests/test_qa_matrix.py` proves flows, pairs, journey x entry and operation x failure at 100%. Found on the way: BUG-017 (`dlnet git commit --all` commits conflict markers in an unresolved merge) and BUG-018 (`dlnet ide start --port` does not name the holder of a busy port), written to `qa/reports/2.10.0/bugs/`.
- **`python scripts/ci_local.py --coverage`** (developer-facing): runs exactly the commands of the CI `coverage` job (whole suite under coverage, combine, report with the 100% floor; add `--podman` for the dev image, `--full` to run both). Merge rule in `CLAUDE.md` and `agent.md` section 11: a branch reports `merge_ready` only when `--full` and `--coverage` are green, and no second container runs on the same worktree during a gate.
- **New default ports (`ports-8780`)**: the dashboard (`dlnet ui`) listens on `127.0.0.1:8780` (was 8766) and the MCP server (`dlnet serve`) on `127.0.0.1:8781` (was 8765, which LeafGit uses). Both are constants in `dlnet/ports.py`; the container files, Quadlet unit, compose file, health checks and docs follow. A saved MCP port equal to 8765 becomes 8781 with one notice line; a port you chose is kept. `dlnet mcp register <client>` moves only the `dlnet` entry of an HTTP client configuration that points to `127.0.0.1:8765` (token kept) and never touches other entries.
- `dlnet ui`, `dlnet serve` and `dlnet doctor` check the port before binding and name the program that holds it (`port 8780 is in use by leafgit (pid 123)`); DLNet never falls back to another port by itself.
- Release-notes hint: the dashboard moved from 8766 to 8780 and the MCP server from 8765 to 8781; bookmarks, `-p` mappings and client URLs that name the old ports need the new ones.
- An epoch budget (`-b 400ep`) on a CPU device now resolves auto threads (`--threads 0`) to 1 (UX-001): the same command and `--seed` gives the same leaderboard whatever the machine load (two identical runs gave top-1 0.98779 and 0.99249 with 6 and 5 auto threads). An explicit `--threads N` is honoured, a time budget keeps the idle-CPU default, a GPU device is not pinned, and the `[threads]` log line says why it pinned. `doc/user-guide.md` and `--threads -h` describe it.

### Fixed
- **Install hints no longer name a `dlnet` package on PyPI** (BUG-021, found on the built 2.10.0 rpm): DLNet is released on GitHub and npm, not on PyPI, so `pip install "dlnet[notebook]"` (printed when Jupyter or the notebook packages are missing) and `pip install -U dlnet` (`dlnet doctor`) always failed. The hints now name the packages themselves (`pip install jupyterlab`, `pip install nbclient nbformat jupytext`); the installed program, which cannot load extra packages, points to `dlnet run-script example.py` and the Examples page.
- **`dlnet project check` in a folder without git says what to do** (UX-006): `dlnet project new NAME` without `--git` followed by `project check` printed git's raw `fatal: not a git repository`. The message now names the folder and the `git init` command (also for the other project, experiment and git commands), and `project new` prints that step itself.
- **`dlnet git commit` refuses in an unresolved merge** (BUG-019): with conflicted files it stops with `E-GITOPS`, lists them and points to `dlnet git resolve` / `--complete`, instead of committing the conflict markers (CLI, dashboard and MCP share the check).
- **`dlnet ide start --port N` names the holder of a busy port at once** (BUG-020): `port N is in use by <program> (pid P)`, code-server is never started, no 10 s wait.
- **A burst of clients no longer gets `Connection reset by peer`** (BUG-017, found by the v2.10.0 stress row S3): `dlnet serve` and `dlnet ui` listened with the stdlib backlog of 5, so 32 clients connecting at once lost 7 to 11 of 200 calls; the queue now holds 128 connections, the same number the MCP server accepts at once.
- **A full disk, a read-only workspace or a quota stop a run with one line, not a traceback** (BUG-018, row S6): an `ENOSPC`, `EDQUOT`, `EROFS`, `EACCES` or `EPERM` error anywhere in a CLI run (the search cache, the output folder, a trial) is reported as `E-DISK-WRITE` with the path and exit code 1; before, only the final export did this. Other `OSError`s are unchanged.
- `dlnet mcp --stdio` treats SIGTERM like Ctrl-C (BUG-015, never merged since 2.5.0): the server stops the jobs it started and exits 0, instead of dying with exit -15 and leaving a `dlnet design` running. Now true for every transport (`serve`, `ui`, `mcp --stdio`).
- `dlnet update` on a system without CA certificates says so and points at `SSL_CERT_FILE` / `dlnet doctor` instead of printing the raw CERTIFICATE_VERIFY_FAILED error (BUG-001; the bundled-CA part is `netutil.tls_context`, 2.9.1).
- **A top-1 far below the reference is no longer "still valid to try"** (UX-002): when the val margin is negative beyond the noise the verdict says top-1 is worse than the best reference, with the numbers, and a top-1 at or within the noise of the majority-class share (accuracy) or 1 / classes (balanced accuracy) is flagged. The single-seed, optimistic and leaky texts add the same sentence (the original UX-002 run was a single seed). Wording only: the rule and the JSON fields are unchanged.
- The exported `report.md` says how to run the package tests (`pip install pytest`, `python -m pytest tests`; an installed DLNet does not bundle pytest) (UX-004).
- **The "no win" verdicts show how close it was** (package `fix-292`, QA matrix 2.9.1 `RES2-hsi`): the `## Verdict` text for "Inconclusive: the test numbers are optimistic" and "Not reliable: leaky split" still declares no win (rules unchanged) and now adds the best reference, the val margin vs noise and the test margin vs noise, like the other branches.
- **Two warnings now say what to do**: the HSI block-split warning (repeat the design with another `--seed`, which gives another block layout, and trust the test margin only if the top-1 stays) and `Optimistic test numbers ...` (`--cv-splits 1` for an honest test).
- **QA `RES2-*`**: the verdict-wording check also accepts "no win", "inconclusive" and "not reliable"; the same-seed repeat check is a hard check again: the default epoch-budget command must repeat exactly (UX-001). The `RES2-digits` repeat difference (same val 0.99249, different test) was the auto thread count, fixed by the UX-001 line above (the test is scored from the best-validation epoch, so a last-bit weight difference moves it by a sample or two).

## [2.9.1] - 2026-12-22

### Fixed
- **QA scenarios that went stale with the 2.9.0 product** (package `qa-scenarios-291`, found by the QA matrix run on the installed 2.9.0): `START-skills` no longer hard-codes the number of skills, it compares what `dlnet skills install` / `uninstall` report with `dlnet skills list`, so it follows the packaged list (ten now, eleven in 2.10.0). `UI-drive-mouse` and `UI-drive-keyboard` (`qa/matrix/support/ui_drive.py`) walk the new shell (Home | Projects | Editor | Toolbox | Examples | Results, the Chat toggle, the Jobs popover and the Settings gear) instead of the five old sections, with the same coverage intent. `CHAT-drive-*` now look for the Chat dock instead of a Chat section; the 2.9.0 dock is a placeholder without a message composer, so they stay PENDING until the chat package fills it. `tests/test_qa_matrix.py` fails when the drives drift from the router and the top bar again. The QA HSI scene (`DD-hsi`, `PW-017..021`) is 48x48 with diagonal class stripes, so the default block split (patch 9, block 16) keeps every class in train, val and test; a test checks it.
- **HSI `plan` / `design` no longer end in a traceback on a small scene** (QA matrix 2.9.0 `DD-hsi`, `PW-017..021`): a block split of a small cube could put every training pixel in one class (the 4 blocks of a 24 x 24 scene, patches dropped at the block edges), and the reference SVM then raised `ValueError: The number of classes has to be greater than one`. The split now tries smaller blocks (down to patch + 2; whole blocks still go to one split and patches that touch another split are still dropped, so no leakage) until every class is in train, records the block size used in `config.yaml`, and, when even that leaves fewer than two classes in train, stops with `E-DATA-UNUSABLE` naming the missing classes and what to do (smaller `--block-size` or `--patch`, larger `--frac`, more labelled pixels). A reference model that cannot be fitted is skipped with a `[reference] ... skipped` line, and a data error (not a traceback) is raised if none can.
- **`dlnet update` works from the Ubuntu `.deb`** (`LC-deb-update`, BUG-001 family): a minimal Ubuntu has no `ca-certificates`, so the frozen program found no CA store and failed `CERTIFICATE_VERIFY_FAILED`. The lookup is now `SSL_CERT_FILE`, the system bundles (Fedora, Debian/Ubuntu, ...), then the `certifi` bundle shipped inside the frozen program; the `.deb` also recommends `ca-certificates`.
- **The Budget section of `leaderboard.md` records the thread count** (`RES2-*`): it now reads `Threads: N (torch, BLAS, OpenMP); results depend on it, add --threads N to repeat this run.`, as `doc/user-guide.md` already said.
- **A rejected POST/PUT no longer breaks the next request on the connection** (BUG-016): after a restart of `dlnet ui`, an open tab showed a raw `501` page, because the dashboard answered the stale token with 401 before reading the request body, and the unread body was parsed as the next request line. Every early answer to a POST/PUT (401, 403, 400, 404, 413, 415) now reads and drops a body of up to 1 MiB, or sends `Connection: close` for a bigger or chunked one, in `dlnet ui` and in `dlnet serve` (`mcp_http.py`, same pattern), so the page gets the JSON error and shows its normal "reload" state.

## [2.9.0] - 2026-12-17


### Changed
- **Releases ship Windows, Fedora and Ubuntu installers only** (package `release-linux-npm`, owner decision 2026-12-22): a release holds `DLNet-<v>-windows-x64-setup.exe`, `DLNet-<v>-linux-x64.rpm` (Fedora), `DLNet-<v>-linux-x64.deb` (Ubuntu), their `SHA256SUMS`, the wheel/sdist, and the npm launcher (unchanged). Dropped: the macOS `.pkg`/`.tar.gz`, the portable Windows `.zip` and Linux `.tar.gz`, and Linux ARM64. `scripts/release.py` `PLATFORMS`, `installers.yml` (windows-latest + ubuntu-22.04), `build_installer.py`, `test_install.py` and the QA matrix channels follow; `env-setup` / `env-requirements` run on ubuntu-latest and windows-latest. `dlnet update` on an old macOS, portable or ARM64 install still detects it and now says there is no release asset for it (install the setup/.rpm/.deb or use npm/pip); the portable folder swap and `dlnet update --dir` are removed. `packaging/windows` and `packaging/macos` files stay in the repo (macOS is simply not built).
- **New dashboard shell** (v2.7.0, package `ui-shell`, `dlnet ui`): the five sections (Start, Designs, Lab, Files, Connect) and the left sidebar are replaced by a top bar, Home | Projects | Editor | Toolbox | Examples | Results, with the Chat toggle, a Jobs popover (running count badge) and the Settings gear on the right. **Home** is the new front door (drop data or pick a workspace file, target column, budget preset, **Design**; "More options" opens the full form; the latest runs). **Results** shows the verdict banner, the ranking and the tabs Diagram / Curves / Confusion / Report / Code. **Settings** holds theme, workspace, AI & MCP (was Connect) and System with the health check (was on Start). Projects, Editor, Toolbox and Examples are real placeholder pages that link to the page that does the job today; Files is under Projects, Trials / Jobs / Commands under Toolbox. A Chat dock (Alt+C, empty until the chat package) and keyboard shortcuts (Alt+1..6, Alt+S, Alt+J) are in. Every old hash (`#/start`, `#/designs/run/<name>`, `#/lab/jobs`, `#/files`, `#/connect/system`, and the nine-page ones) redirects. Tests, the QA matrix inventory and the browser-tier scenarios follow the new routes. See `doc/ui.md`.

### Added
- **HSI toolbox group 2 and the `dlnet_toolbox` MCP tool** (`dlnet/toolbox/hsi/matching.py`, `enhance.py`, `segment.py`, `dlnet/mcp_tools_toolbox.py`, skill `dlnet-toolbox`): ten more NumPy/SciPy functions, each with its paper in the docstring and a hand-computed test: target detection `hsi.cem` (Harsanyi), `hsi.matched_filter` (Manolakis), `hsi.ace` (Kraut/Scharf); `hsi.sam_classify` against a spectral library; `hsi.ppi` endmember extraction (Boardman 1995); `hsi.band_selection` (variance ranking, or mutual information with labels, Chang 1999 / Guo 2006); `hsi.mnf_denoise` (top-k MNF components, inverse transform); `hsi.pansharpen_brovey` and `hsi.pansharpen_pca` (Gillespie 1987, Chavez 1991); `hsi.slic` superpixels on the leading PCA components (Achanta 2012). The read-only MCP tool `dlnet_toolbox` (`action` list, search, describe) lets an agent find a function and its citation; the packaged skill `dlnet-toolbox` explains when to use which (ten user skills now). `doc/toolbox.md` is regenerated.
- **Domain toolbox registry and HSI toolbox** (`dlnet/toolbox/`, `dlnet/toolbox/hsi/`): plain NumPy/SciPy classical domain functions registered with name, domain, summary, docstring example, and citation, extensible via the `dlnet.toolboxes` Python entry point group. First HSI group (13 functions): `hsi.read_cube` (`.mat`/`.npy` with optional ENVI `.hdr`/`.json` header), `hsi.colorize` (RGB, CIR, false colour), `hsi.select_bands`, `hsi.resample_bands` (linear and Gaussian FWHM), `hsi.pca`, `hsi.mnf`, `hsi.sam`, `hsi.sid`, `hsi.spectral_index` (NDVI, NDWI, NDBI, NBR, custom), `hsi.nfindr`, `hsi.fcls`, `hsi.rx_detector`, and `hsi.isodata`. CLI: `dlnet toolbox list|doc <name>|search <text>` (with `--domain`, `--json`, automatically exposed as a dashboard form via `cli_schema`); generated reference at `doc/toolbox.md`.
- **Projects, Git, GitHub, worktrees and versions (`dlnet/gitops/`)**: backend and CLI (`dlnet project new|open|list|check|config`, `dlnet git status|diff|log|commit|push|pull|branch|stash|resolve`, `dlnet worktree list|add|remove`, `dlnet github auth|repo|visibility|issue|pr|release`, `dlnet version create|restore|release`). Calls the user's own `git` and `gh` via subprocess (`cli_util.child_env`, no tokens stored). Includes safety guards: backup commits before `pull` and `version restore`, push refused when behind, typed confirmation required for `--force` push and remote repository deletion, explicit confirmation for visibility changes, public-by-default repo creation with `--private` option, per-hunk conflict resolution (`mine`/`theirs`/`both`/`both-reversed`, nothing merged until chosen), git-ignored worktrees under `<repo>/.dlnet/worktree/<name>` with "newer edits elsewhere" notices, and `project check` (secrets, file size limits, misplaced data, LFS hints, missing `.gitignore` entries) blocking the first push on errors.
- **Example/notebook framework (`dlnet/notebook/`, `dlnet example`, MCP `dlnet_example`)**: two-level `examples/<field>/<topic>/` layout (`example.py` percent cells as source of truth, generated `example.ipynb`, `README.md`, `expected.json` metric ranges), generated `examples/INDEX.md` and packaged `dlnet/examples_pkg/` tree (`scripts/gen_examples.py` with staleness tests), optional `dlnet[notebook]` extra (`jupytext`, `nbformat`, `nbclient`, `jupyterlab`) with clear errors when absent, structure + English-only + output-size + `dlnet/leakage.py` split linter (`dlnet example check`), `dlnet example open` scaffolding external user projects (`AGENTS.md`, `.agents/memory.md`, `.gitignore`, `.gitattributes` LFS, `dlnet.project.yaml` with no tokens/absolute paths, and `--git`/`--github` through `dlnet.gitops`: `git init` with a first commit on `main` and work on `dev`, `--github create` via the user's own `gh`, public by default, never pushed), MCP tool `dlnet_example` (`list`, `show`, `copy`, `import`, `check`, `run`, `status`, `results`, `register`), and a tiny runnable sample (`examples/tabular/sample_classification/`).
- **Plotting and comparison toolbox (`dlnet/toolbox/plot/`, `dlnet plot`)**: SVG-first, stdlib-only plotting library (`Figure` with `.svg`, `.data()`, `.caption`, `.save(path)`, colour-blind-safe Okabe-Ito palette, light/dark CSS variables, no inline JS; statistics via `dlnet/stats.py`). Includes Group 1 design comparison plots (`ranking_bars`, `paired_difference`, `verdict_strip`, `cd_diagram` per Demsar 2006 with caveat, `seed_variance`, `pareto_front`, `learning_curves`, `budget_vs_score`), Group 2 classification diagnostics (`confusion_matrix`, `per_class_metrics`, `oa_aa_kappa`, `roc_curve`, `pr_curve`, `calibration_curve` + ECE), CLI `dlnet plot list|show <name> --run R --out F` reading `leaderboard.json`/`metrics.jsonl`/`profile.json`, and `scripts/gen_docs.py::render_plot_docs()`.
- **Local VS Code Server (`dlnet ide`, `dlnet/ide.py`)**: detects external MIT-licensed `openvscode-server` or `code-server` on `PATH` (never packaged) and launches it on `127.0.0.1` only with a random per-workspace connection token kept mode `0600` in `<folder>/jobs/ide.token` (never logged, never stored in the repo; blocked from `/files/` and `dlnet_read_file`). Supports `dlnet ide start|stop|status|url --folder DIR`, process-group stop, and Remote-SSH / Dev Containers install guidance when neither binary is installed. Added the dashboard **Editor** page (`#/editor`) with Start/Stop controls, status line, iframe embed, and exact loopback CSP `frame-src`, plus an optional `ide` profile in `compose.yaml` and Podman Quadlet unit `packaging/container/dlnet-ide.container` (off by default, loopback only).

### Fixed
- **Installer smoke test** (`scripts/build_installer.py`): it fetched `js/pages/start.js`, which the new dashboard shell removed, so the release build failed with HTTP 404; it now fetches `js/pages/home.js`, and a regression test checks that every static file the smoke scripts fetch exists under `dlnet/ui`.
- **Parallel gates of sibling worktrees** (`scripts/ci_local.py --podman`): the shared git directory was mounted with `:Z`, so each container relabelled it with a private SELinux label and the gate running next to it lost access (`Permission denied: '/src'`, unit and e2e steps killed). It is now mounted with `:z` (shared label).
- **Merge fixes found by CI**: English-only test exemption for the checker of `dlnet example check`, unused dashboard keys removed, the Editor is a real page in the placeholder test, `scripts/test_container.py` fetches `js/pages/home.js` (the start page is gone), `dlnet.notebook` again exports the baseline cell tables `DATA` and `SHOW`, and the packaged-examples staleness check ignores `__pycache__` written when an example runs.

## [2.8.1] - 2026-12-17

### Fixed
- **Container image job (`image.yml`) and CI job `container`**: the 2.8.0 image build (and then the CI job `container`) died pulling `python:3.12-slim` with "unable to retrieve auth token: unauthorized" because the runner carried stale docker.io credentials. The job now drops every saved registry login (`podman logout --all`, `~/.docker/config.json`, `auth.json`) and lets Podman try `mirror.gcr.io` before Docker Hub, before the build (a shared action `.github/actions/podman-registry` for CI, the same steps inline in `image.yml`, which builds an older tag when dispatched by hand). There is no 2.8.0 image: `ghcr.io/duy-huan/dlnet:latest` moves from 2.7.0 to 2.8.1.

- **Docs rule on a patch release**: `release.py docs` no longer counts `dlnet/__init__.py` alone (the version line of the release commit) as a change to the package, so a release that only touches CI files does not demand README and doc pages.

## [2.8.0] - 2026-12-17

### Added
- **PyG graph layers, batch 1** (v2.10.0, `dlnet/zoo/ops_pyg.py`): ops `cheb_conv`, `tag_conv`, `arma_conv`, `graph_conv`, `res_gated_graph_conv`, `transformer_conv`, `gated_graph_conv`, `ssg_conv`, `agnn_conv` and `le_conv`, dense-adjacency versions of the PyTorch Geometric layers (pyg-team/pytorch_geometric, MIT, commit d1f2f8642387) with PyG's parameter names; all 25 test configurations match PyG 2.6.1 on the same weights to 4.8e-07 (`scripts/verify_pyg.py`, CI job `verify-pyg`). `torch_geometric` sources now carry the MIT licence in the catalog. Library catalog: the eight layers the zoo already had are recorded as covered, the layers that need edge features or node types as rejected, a second batch as planned.
- **Library catalog, HSI fusion extras** (v2.10.0): FusionMamba, LE-Mamba and EFGN are recorded as rejected and DSTrans as planned, each with the clone commit read and the reason: all four official repositories have no licence file (paper-only), and the papers do not specify the modules (FusionMamba, EFGN), the LE-Mamba state sharing cannot cross the one-tensor zoo ops, and the DSTrans paper could not be fetched.
- **Invertible coupling block** (v2.10.0, `dlnet/zoo/ops_inn.py`): op `inn_coupling_block` (K affine-coupling layers of CDDFuse eq. 4, exactly invertible, identity at initialisation), written from the paper alone because the CDDFuse repository has no licence file; checked by its closed form and the exact inverse. Library catalog: HSSDCT is recorded as rejected (no licence and the paper does not specify the module), the rest of CDDFuse as rejected (defined by citation only), MCNet stays planned (paper not identified).
- **CST blocks** (v2.10.0, `dlnet/zoo/ops_hsisr_cst.py`): ops `cst_block` (cross-window spatial attention with dynamic position bias and shifted windows, spectral attention, gated feed-forward) and `cst_stage` (the CST stage: blocks, 1x1 conv, channel-attention branch), ported from Tomchenshi/CST (MIT, commit 23974f8) in plain PyTorch for HSI super-resolution; bit-exact with the original blocks for a batch of 1 (`scripts/verify_cst.py`, CI job `verify-cst`). One deliberate deviation: the window-pooled query is tiled per sample, because the original's `repeat` pairs windows with another sample's query when the batch is larger than 1.
- **`dlnet design --final-share FRAC`** (0-0.5, default off): reserves that share of the budget to retrain the Top-K with the full recipe (warm-up + cosine, best-validation checkpoint) after the search. Each model gets `final_train` (epochs, validation, test) in `leaderboard.json`, a "Final training" table in `leaderboard.md` and a line in `report.md`; the ranking, groups and verdict still come from the search and the test split picks nothing. Opt-in: it helps only when the share per model is well above the search epochs (about 480 epochs of budget or more); at `--budget 60ep` it did not (15 retrain epochs against 12, a quarter less search; `qa/reports/2.7.0/final-share/`). The reason it exists: the Top-1 is ranked at 12 epochs at `--budget 60ep` (`qa/reports/2.6.0/rank-stability.md`).

### Fixed
- **Sweep promotion**: a sweep with `promote_best` reported `done` a moment before the best configuration was written (a poller could read `promoted: null`); `done` is now written last.
- **`.ts` export on torch 2.16**: torch 2.16 removed TorchScript, so a `.ts` export now stops with a message naming `.pt2`, `.onnx` or torch < 2.16 instead of an `AttributeError`. CI pins `torch<2.16` (PyG and the reference code import `torch.jit.script`).
- **Connect page**: the `npx -y @winxkin/dlnet` line no longer says the package may not be published (it is on npm since 2.7.0); `dlnet update --via npm` already names `@winxkin/dlnet`.
- The 2.6.0 notes said the two verdict limitations were fixed in 2.6.1; they were fixed in 2.7.0 (no 2.6.1 exists), and the 2.7.0 notes no longer list `dlnet advise` twice.

## [2.7.0] - 2026-12-16

### Added
- **`dlnet chat`: chat with your own agent CLI over DLNet's tools** (`dlnet/chat/`, first part of upgrade/v2.7.0.md): talk to Claude Code, Codex or agy from a terminal (`dlnet chat --message "..."`, or a loop without `--message`; `--json`, `--list`, `--session`, `--provider`, `--model`, `--permission`, `--effort`). A turn runs the CLI headless in a background thread and writes normalized events (`text`, `tool_call`, `tool_result`, `usage`, `error`, `done`) to `<workspace>/chats/<uid>/events.jsonl`; sessions (`meta.json`, `messages.jsonl`, `attachments/`) keep one native session id per provider and fall back to a fresh session when the old one is gone. The agent gets DLNet's stdio MCP server from a throwaway per-turn configuration (claude `--mcp-config --strict-mcp-config`, codex `-c mcp_servers.dlnet=...`; your own client files are never touched; agy has no per-session way, see doc/user-guide.md). The default permission is `ask`: read-only DLNet tools only; tools that start work, file edits and destructive tools need `approve_safe`, `accept_edits` or `full`. `chats/` is write-protected and each `meta.json` private for the agent's own DLNet tools. Argv and stream parsers were checked against claude 2.1.337, codex 0.172.0 and agy 1.5.24; the recorded outputs are test fixtures.
- **DLNet skills** (v2.7.0, `dlnet/skills/`, `dlnet/skills_cli.py`, `dlnet/mcp_tools_skills.py`): nine user-facing skills for AI agents (`dlnet-quickstart`, `dlnet-design-workflow`, `dlnet-pick-data-and-plugin`, `dlnet-read-results-honestly`, `dlnet-compose-architecture`, `dlnet-train-export-predict`, `dlnet-hsi-super-resolution`, `dlnet-troubleshoot`, `dlnet-research-study`), packaged as `dlnet/skills/<name>/SKILL.md` and linted against the code (tool names, `--options`, commands and error ids must exist; `tests/test_skills.py`). The MCP tool `dlnet_skills` lists and reads them, `resources/list` serves them as `dlnet://skills/<name>`, `dlnet skills list|show|install|uninstall` copies them to the skill folder of claude (`~/.claude/skills`), codex (`~/.agents/skills`) or agy (`~/.gemini/config/skills`) without touching skills DLNet did not write, and `dlnet.skills.context_for(prompt, provider)` picks the skills that fit a prompt for the chat runner. `skills/` at the repository root stays the developer playbooks.
- **Chat building blocks: model pool, usage limits, handoff** (v2.7.0, `dlnet/chat/models.py`, `usage.py`, `handoff.py`): `models.ModelPool` lists the models of Claude, Codex and agy from the provider API (key in the environment), the agent CLI (`codex debug models`, `agy models`), `<chat config>/models.json` or an offline list, every entry and provider labelled `live|cli|config|offline` with the reason a better source was skipped, cached 300 s (a cached answer says so). `usage.UsageTracker` reads limit windows (percent used, label, reset time) from `codex app-server`, `agy usage --json` and Claude's `rate_limit_event` plus a session-only `--settings` statusLine helper (`~/.claude/settings.json` is never touched); a number an agent does not report is `None`, never 0%; `usage.turn_tokens` gives per-turn tokens and the context-window percent. `handoff` builds the handoff prompt (workspace, runs, latest leaderboard, pinned files, goal, last 6 turns), forks a session onto another provider/model and compacts a session. Library layer only: the chat runner, `dlnet chat` and the page come with their own packages. Fixtures from the installed CLIs are in `tests/data/chat/`.
- **`dlnet advise`** (`dlnet/explore.py`, first slice of upgrade/v2.7.0.md): a dataset-to-method advisor. From a run's `profile.json` (ProblemSpec block, intrinsic dimension), the module catalog and optionally the meta store it lists ordered hypotheses (families, the profile field behind each reason, catalog modules, a falsifier with the validation noise) and always reserves one slot for a family the rules did not favour. Deterministic, no network, no agent; `explore.check` accepts only family and catalog names. The rules are unmeasured priors (see doc/algorithms.md 3c).
- **`video` plugin** (v2.8.0 Tier 2): `.npz` with `clip` (N, T, H, W[, C]), `y` and `video` (the video each clip was cut from; the split keeps every video whole); a clip is the zoo's `vol` kind with time as the depth axis (3D-convolution families `cnn3d`, `resnet3d`, no flip or shift augmentation). `dlnet start --sample video`, conformance case `video`, `tests/test_video.py`.
- **`pointset` plugin** (v2.8.0 Tier 2): `.npz` with `points` (N, P, D) sets of points, `y` and optionally `object` (the object each set was sampled from; the split keeps every object whole). The zoo reads a set as a `seq` of tokens and the families `deepsets` (mean pooling), `pointnet` (max pooling) and `set_transformer` (ISAB + PMA) aggregate it symmetrically, so permuting the points never changes the output (tested for every family); the classical baselines read order-free statistics (mean, std, min, max of each coordinate). `dlnet start --sample pointset`, conformance case `pointset`, `tests/test_pointset.py`.
- **`text` plugin** (v2.8.0 Tier 2): `.npz` with `text` (N,) strings or `tokens` (N, L) integer ids, `y` and optionally `document`; raw text is read character by character with a vocabulary built from the TRAINING documents only (no tokenizer dependency, nothing downloaded; unseen characters become UNK), `--max-len` cuts or pads, and the split keeps every document whole (a warning says so when there is no `document` array). The zoo gets `embed_tokens` (one shared embedding table plus learned positions, kind `ids` to `seq`) and the families `bag`, `text_cnn`, `text_gru`, `text_transformer`; references read the bag of tokens (logistic regression / ridge, random forest, gradient boosting); `predict.py` encodes new text with the stored vocabulary. `dlnet start --sample text`, conformance case `text`, `tests/test_text.py`.
- **`anomaly` plugin** (v2.8.0 Tier 1, task on an existing kind): `.npz` with images `X` and a 0/1 `anomaly` array; an autoencoder from the reconstruction families is trained on the NORMAL images of the training split only (anomalies that fall in it are dropped and reported), the anomaly score is the reconstruction error and the metric is AUROC (with average precision) on validation and test, which are stratified on the label so both classes are present. References: isolation forest and a PCA residual fit on the same normal images. `predict.py` prints one score per image (higher = odder). `dlnet start --sample anomaly`, conformance suite case, `tests/test_anomaly.py`.
- **Image regression** (v2.8.0 Tier 1): an image `.npz` whose `y` is real-valued (or `--task regression` for whole-number counts) is a regression scored by RMSE and R2 with regression references (ridge, random forest, gradient boosting); proven by the conformance case `image_classification:regression` (design, package tests, `train.py`, `predict.py`) and `tests/test_multitarget.py`.
- **TabM-mini and TabM-packed** (v2.10.0, `dlnet/zoo/ops_tabm.py`): ops `tabm_mini` (k members sharing every weight but one input scaling) and `tabm_packed` (k independent MLPs), the other two arch types of TabM next to the BatchEnsemble `tabm`; ported from yandex-research/tabm (Apache-2.0, commit b53fd7c), bit-exact with the `tabm` package in `scripts/verify_modern.py`. New tabular families `tabm_mini` and `tabm_packed` (head `ensemble`) are searched by default. The TabPFN-style in-context block is recorded as rejected in the library catalog (no reference code read; needs a support set at inference).
- **flash-linear-attention mixers** (v2.10.0, `dlnet/zoo/ops_fla.py`): ops `gla_block` (gated linear attention), `retention_block` (multi-scale retention, rotary), `hgrn2_block` (HGRN2), `gsa_block` (gated slot attention), `rebased_block` (ReBased) and `linear_attn_block` (kernel linear attention: elu + 1 / relu / identity feature map), ported from fla-org/flash-linear-attention (MIT, commit e84f389) as the repository's reference recurrences in plain PyTorch; `scripts/verify_fla.py` matches the originals' reference functions (CI job `verify-fla`). Library catalog: DeltaNet, SimpleGLA, HGRN, Based, RWKV6 and the Mamba layers are recorded as rejected with the reason; the newer and sparse designs stay planned.
- **TensorLy-Torch layers** (v2.10.0, `dlnet/zoo/ops_tensorly.py`): ops `tt_conv` (k x k convolution with a Tensor-Train kernel: 1x1, k x 1, 1 x k, 1x1), `tcl` (tensor contraction layer, every mode of the map projected to `ceil(ratio * size)`) and `tensor_regression` (the whole map contracted with a CP / Tucker / TT weight tensor, unit-variance initialisation), ported from tensorly/tensorly-torch (BSD-3-Clause, commit 25c915d) in plain PyTorch; `scripts/verify_tensorly.py` matches the original `tt_conv` bit for bit and `TCL` / `TRL` to float rounding (CI job `verify-tensorly`). Library catalog row ported, the Tucker convolution, factorised linear layers and tensor dropout stay planned; tntorch needs a clone.
- **DeepInverse denoisers** (v2.10.0, `dlnet/zoo/ops_deepinv.py`): ops `dncnn_block` (residual DnCNN, optional batch / instance norm) and `drunet_body` (4-scale residual U-Net of bias-free blocks, blind variant, any input size), ported from deepinv/deepinv (BSD-3-Clause, commit 4379445) in plain PyTorch with the original state-dict keys; `scripts/verify_deepinv.py` matches the original modules bit for bit (CI job `verify-deepinv`).
- **Library catalog** (v2.10.0, `doc/library-catalog.md`, generated): the plan and progress report of the module library, a hand-kept source table (`dlnet/zoo/library.py`: repo or paper, licence, module axis, status ported / planned / rejected, commit read) joined with registry metrics (ops per domain and kind, share reachable by the grammar, licences recorded); `tests/test_library_catalog.py` and `tests/test_third_party.py` fail on a malformed row, a ported op that does not exist, an op claimed by two rows and a source missing from `THIRD_PARTY.md`.
- **HSI-MSI fusion** (v2.6.0): `dlnet design --plugin hsi_sr --task fusion [--msi-bands 4] [--msi-response R.npy]` fuses a low-resolution cube with a high-resolution multispectral image simulated from the ground-truth cube with a spectral response (cube-level split, scaling from the training part only, deterministic per seed). Input is the packed `[upsampled HSI | MSI]`, the new `fuse` head returns the HSI part plus a zero-initialised correction; families `fusion_concat`, `fusion_gated`, `fusion_attn`, `fusion_inject`, `fusion_hybrid`; the references add `lowrank_subspace_fusion` (per-pixel low-rank least squares, `dlnet/hsi_fusion_ref.py`); an exported package's `predict.py` takes `--msi`. `--task fusion` on a table is refused. The MSI is simulated, not a real sensor pair.
- **HSI super-resolution, fusion line, now in the search** (follows v2.6.0 blocks-only entry; `dlnet/zoo/ops_hsisr_fusion.py`): ops `fuse_concat`, `fuse_gated` (gated multimodal unit), `fuse_cross_attn` (queries from the HSI, keys and values from the MSI, attention across channels), `fuse_inject` (spectral-response data-consistency step) and `fusion_out`. The two inputs of LR-HSI + HR-MSI fusion travel packed in channels as `[hsi | msi]`. They are assembled by the `fusion_*` families of `--task fusion`. Written from the papers.

### Fixed
- **UX-003 (honest evaluation): HSI no longer defaults to a leaky split.** `--split` is now `auto`: `block` when `--patch` > 1, `pixel` otherwise. A forced `--split pixel` with patches marks the data `leaky_split`: the verdict reads "Not reliable: leaky split" and declares no win, and every `report.md` carries the caveat.
- **UX-005 (honest evaluation): one run never claims a win.** With a single run the +/- is only the validation sampling error, which research QA measured at 1.7 to 3.2 times smaller than the gap between two seeds. When the top-1 has one run the verdict reads "Indicative, single seed" (`single_seed`, `indicative_win` in `leaderboard.json`), `beats_reference` stays false and `report.md` carries the caveat; a larger `--budget` lets the best models run on 3 seeds, which decides it. No new formula: the existing margins and noise are reported, only the claim is withheld (project protocol: several seeds, agent.md 12.3).
- A model ranked on a short search says so: leaderboard rows carry `trained_to_full_budget`, and `leaderboard.md` (table note and verdict section) and each `report.md` state "ranked at N epochs, not trained to full budget" when the search epochs are below the full recipe. Verdict statistics unchanged. `design --split block` on hyperspectral data warns that the validation ranking may not transfer to test (by split kind only).
- The AI advisor CLI is started in an empty temporary folder, not in the current directory, so an agent that writes files cannot change the user's workspace (agent eval `an_advisor_never_edits_the_workspace`, `tests/test_evals.py`).
- `dlnet mcp list/register` on Python 3.10 (no `tomllib`) now reads a stdio entry of the Codex config with its `command` and `args` (the line-based fallback returned only `url` and `auth`).

## [2.6.0] - 2026-12-16

### Added
- **HSI super-resolution, fusion line (blocks only)** (v2.6.0, `dlnet/zoo/ops_hsisr_fusion.py`): ops `fuse_concat`, `fuse_gated` (gated multimodal unit), `fuse_cross_attn` (queries from the HSI, keys and values from the MSI, attention across channels), `fuse_inject` (spectral-response data-consistency step) and `fusion_out`. The two inputs of LR-HSI + HR-MSI fusion travel packed in channels as `[hsi | msi]`. The blocks are registered and tested but not in any search grammar yet: the `--task fusion` data protocol of `hsi_sr` does not exist. Written from the papers.
- **HSI super-resolution, hybrid line** (v2.6.0, `dlnet/zoo/ops_hsisr_hybrid.py`): ops `sr_unfold_init`, `sr_pg_stage` and `sr_unfold_out` and the family `unfold` of `dlnet design --plugin hsi_sr`: an unrolled proximal-gradient network (ISTA-Net scheme) whose data term is the explicit blur + decimate operator and whose prox is a small conv net; with an untrained prox the network equals the classical gradient iteration. Written from the paper; tests compare the stage with the dense operator.
- **Several targets per sample** (v2.8.0 Tier 1, task on existing kinds): `--target a,b` on a CSV, or a 2-D `y` (N, K) in an image / series `.npz`, is a multi-output regression (one output per target, each standardised on its own, R2 is the mean of each output's R2, the reference list drops the one-output model) or, when every column is 0/1 (or `--task multilabel`), a multi-label classification (`BCEWithLogitsLoss`, primary metric macro F1 with micro F1, per-label and exact-match accuracy, `predict.py` returns one 0/1 column per label, references fit one logistic regression per label). The profile carries `out_dim` so generated models get K outputs. Conformance cases `tabular:multioutput`, `tabular:multilabel`, `image_classification:multioutput|multilabel`, `timeseries:multioutput`.
- **`forecasting` plugin** (v2.8.0 Tier 1, task on an existing kind): `.npz` with `series` (T[, C]) and `--lookback` / `--horizon`; windows are split in TIME ORDER (60 % | gap | 20 % | gap | 20 %, gap = horizon, no sample shared, scaling fitted on the training segment); the network is a multi-output regression over the next `horizon x channels` values; the reference is persistence plus ridge and a random forest on the same window; `predict.py --data series.npz` forecasts after the newest sample. Passes the conformance suite.
- **HSI super-resolution, tensor line** (v2.6.0, `dlnet/zoo/ops_hsisr_tensor.py`): ops `cp_conv` (CP-factorised convolution) and `spectral_subspace` (rank-r projection of every pixel spectrum) and the family `lowrank` of `dlnet design --plugin hsi_sr`. Written from the papers; closed-form tests against the dense operators.
- **HSI super-resolution, transformer line** (v2.6.0, `dlnet/zoo/ops_hsisr_transformer.py`): ops `swinir_rstb` (SwinIR residual Swin block, Apache-2.0) and `spectral_msab` (MST++ spectral-wise attention block, MIT) and the families `swinir` and `mst` of `dlnet design --plugin hsi_sr`. Both are bit-for-bit identical to the authors' code (`scripts/verify_hsisr.py`, CI job `verify-hsisr`).
- **Module catalog and composability gate** (`dlnet/zoo/catalog.py`, v2.10.0 first slice): one catalog row per op (kinds in/out, source, licence, tags, domains); `doc/zoo.md` is now generated from it and gained `domains` and `licence` columns (licences are recorded only where `THIRD_PARTY.md` states them, otherwise "not recorded yet"). `tests/test_zoo_catalog.py` fails an op that lacks catalog metadata, fails the static check at two scales, or chains with no neighbour on either side.
- **`volume` plugin** (v2.8.0 Tier 1): `.npz` with `vol` (N, D, H, W[, C]), `y` and a `subject` id per volume; the split keeps every subject whole, the zoo's `vol` kind (3D convolutions) with the families `cnn3d` and `resnet3d`, classification or regression. `audio` and `volume` share one base (`plugins/grouped.py`). Both pass the conformance suite.
- **`audio` plugin** (v2.8.0 Tier 1): `.npz` with `wave` windows, `y` and a `recording` id per window; the split keeps every recording whole (`array_data.split_by_groups`), a waveform is the zoo's `ser` kind, and the exported `train.py` rebuilds the same split (`--group-key`). Without a `recording` array it says so in a warning. It passes the plugin conformance suite.
- **Module catalog and composability gate** (`dlnet/zoo/catalog.py`, v2.10.0 first slice): one catalog row per op (kinds in/out, source, licence, tags, domains); `doc/zoo.md` is now generated from it and gained `domains` and `licence` columns (licences are recorded only where `THIRD_PARTY.md` states them, otherwise "not recorded yet"). `tests/test_zoo_catalog.py` fails an op that lacks catalog metadata, fails the static check at two scales, or chains with no neighbour on either side; `dlnet/zoo/reach.py` adds the reachability check (grammar tag or preset/family) and the duplicate-op check (`tests/test_zoo_reachability.py`).
- **Release notes per version**: `docs/releases/v<version>.md` (what changed, upgrade notes, what was not verified) for 2.5.0; `scripts/release.py check` and `tests/test_release.py` fail when the current version has no notes file or its "What changed" differs from the CHANGELOG section; `release.yml` publishes the file as the GitHub Release body (`release.py body`).
- **`dlnet plugins`** lists the domain plugins with their file formats, tasks, split unit and metrics, generated from the registry (`dlnet/plugins_cli.py`); `doc/plugins.md` is generated from the same table. New plugin metadata: `formats`, `tasks`, `split_unit`.
- **Plugin conformance suite** (`tests/test_plugin_conformance.py`, upgrade/v2.8.0.md): every registered plugin is checked for router detection that does not claim another plugin's file, a deterministic `prepare`, a planted-leak split, buildable candidates within the budget, a reference on the same rows, a deterministic profile without raw data, and an exported package that trains and predicts standalone.
- The leak warning of every plugin's `prepare` also reports near-duplicates (equal after rounding to 3 decimals) and overlapping windows (an evaluation window starting inside a training window, as when sliding windows of one recording are split at random). Warnings only; the split is unchanged.
- Every plugin's `prepare` now reports exact duplicates of training samples found in validation or test as a warning in the leaderboard (`dlnet/leakage.py`); before, such a split passed silently and the score measured memorisation.
- **`dlnet doctor` v2** (`dlnet/doctor.py`): one implementation behind the CLI, the new MCP tool `dlnet_doctor` and a health-check panel on the dashboard's first-run page (`GET /api/doctor`). New checks: install kind, disk space, free ports (8765 / 8766), the CA store, and update-server reachability (a TLS failure is reported as a CA problem, being offline as a warning; `--offline` skips it). Every check has an id, a status and a fix; `--json` adds the ids.
- **`dlnet start`** (`dlnet/start.py`, `dlnet/samples.py`): a guided first run in four plain-text steps (health checks, data, a design run, the Top-K and what to run next), with no prompts. Without `--data` it generates a tiny synthetic sample of the plugin named with `--sample` (all nine plugins; nothing is downloaded) and runs a light search on it in about a minute.
- **Error catalog** (`dlnet/errors.py`): every `CliError` names an `error_id` with a cause and a next step. The CLI prints `next: ... [E-ID]` under the message, an MCP tool error carries the same text, and the dashboard API returns `error_id` and `next`. `tests/test_error_catalog.py` fails when a raise site has no catalogued id or an entry has no next step.
- **Release gate** (agent.md 11.3): `release.yml` has a `gate` job that runs the whole `ci.yml` (lint, tests on 3.10-3.12 with no skip, regression, e2e, coverage at `fail_under = 100`) before any installer is built or a tag is created, unless `promote.yml` already ran it on the same tree (`ci_done`). `tests/test_release.py::test_release_gate_cannot_be_weakened` pins the wiring and the 100 % floor.

### Changed
- **npm launcher renamed to the scoped public package `@winxkin/dlnet`** (was `dlnet-mcp`, never published): `npx -y @winxkin/dlnet` starts the stdio MCP server (the package keeps one bin, `dlnet-mcp`); `dlnet update --via npm` checks `https://registry.npmjs.org/@winxkin%2Fdlnet/latest` and runs `npm i -g @winxkin/dlnet@latest`; `dlnet uninstall` of an npm install prints and runs `npm uninstall -g` for both `@winxkin/dlnet` and the old `dlnet-mcp`; the tarball is `winxkin-dlnet-<version>.tgz`.
- **Every error has an id and a next step**: the remaining `SystemExit(message)` sites of the CLI modules are `CliError`s and all `ServiceError`s (MCP tools, dashboard) carry an `error_id` from `dlnet/errors.py` (21 new ids, e.g. `E-NOT-FOUND`, `E-PATH-REFUSED`, `E-JOB-BUSY`, `E-FILE-MISSING`, `E-DISK-WRITE`, `E-DATA-EMPTY`). Messages from the loaders that also run inside exported packages (`core.py`, `array_data.py`, ...) are mapped to `E-INPUT-INVALID` by the CLI. Exit code of those input errors is now 2 (was 1). `tests/test_error_catalog.py` fails for a new site without an id.
- `promote.yml` is manual (`workflow_dispatch`): a push to `dev` only runs CI, and the agent that owns `main` starts the `dev -> main` merge and the release by hand.
- **Known limitations that affect a verdict (fixed in 2.7.0)**: for `hsi` with a patch model the default split is still by pixel, so the verdict is computed on a split with spatial leakage (the leaderboard warns; use `--split block` for an honest number); and with `runs = 1` the reported `+/-` is only the validation sampling error, which can be several times smaller than the seed-to-seed gap on cheap budgets, so a "clearly beats" verdict at a small budget is indicative only.

### Fixed
- Dashboard, New design: the "Other budget" field keeps keyboard focus while typing (the preset redraw no longer re-attaches it), so `40s` can be typed; Run now opens the job page (`#/lab/jobs?id=...`) instead of a run page that shows "no run" until the folder exists (BUG-013, BUG-014).
- `dlnet mcp register` leaves a client config alone when it already holds the same entry (no rewrite, no `.dlnet-backup`), and a rewrite keeps the file owner as well as its mode; `unregister` of an entry that was never added touches nothing (BUG-012).
- `dlnet serve` and `dlnet ui` treat SIGTERM like Ctrl-C (`cli_util.sigterm_as_interrupt`): the server stops its jobs and exits instead of leaving a running `dlnet design` child behind (BUG-011 part B).
- A header-only CSV given to `trials train` / the dashboard is refused in one line before a trial folder is made (`E-DATA-EMPTY`) instead of a `too few samples (0)` traceback in the trial log (BUG-011 part A).
- `dlnet uninstall --yes` / `update` run the package command without `sudo` when DLNet is root, and say "sudo is not installed" with the command to run by hand when a normal user has no `sudo`, instead of `[Errno 2]` (BUG-010).
- A broken YAML/JSON paper card ends in one line naming the file, line and column (exit 1) instead of a parser traceback (BUG-009).
- A full or read-only disk while writing the packages ends in one line (`cannot write <out>: No space left on device`, `E-DISK-WRITE`, exit 1), removes `.dlnet_export_tmp` and keeps the previous output, instead of an `OSError` traceback (BUG-007).
- A CSV cell with `inf` / `-inf` is treated as a missing value (with a warning naming the column) instead of crashing `design` in scikit-learn (BUG-006).
- A missing file given to `gan`, `unfold`, `paper check` and any other command ends in one line with a next step (`E-FILE-MISSING`, exit 2) instead of a `FileNotFoundError` traceback (BUG-008).
- Ctrl-C during any command prints one line (`dlnet: interrupted`) and exits 130 instead of a traceback (BUG-005).
- `dlnet serve` honours `DLNET_WORKSPACE` like `dlnet mcp`, `trials` and `sweep`: `--workspace`, else the variable, else `./dlnet-workspace` (BUG-004).
- Programs `dlnet` starts (the `--advisor` agent CLI, `dlnet update`/`uninstall` package commands, the dashboard's reveal opener, `envsetup`, `colab`) no longer inherit the frozen bundle's `LD_LIBRARY_PATH`; `cli_util.child_env()` restores the user's value (BUG-003).
- `dlnet mcp --stdio` no longer drops the reply of a tool call that is about to finish when stdin ends (`printf ... | dlnet mcp --stdio` ran the call but printed no answer): calls in flight get `EOF_GRACE` (5 s) to answer before they are cancelled (BUG-002).
- `dlnet update`, the MCP fetch tool and every other HTTPS request of the installed rpm/deb/portable bundle failed with `CERTIFICATE_VERIFY_FAILED`: the bundled OpenSSL knew no CA store. `netutil.tls_context()` now adds `SSL_CERT_FILE` or the first system CA bundle that exists (Fedora, Debian, Alpine, macOS paths) and the opener passes that context to every connection (BUG-001).
- Install detection no longer reports `unknown` for a package install under `/opt/dlnet` when `rpm -qf` / `dpkg -S` give no answer (seen on the x64 CI container): it also asks about `/usr/bin/dlnet` and then falls back to the package manager the system has.
- `dlnet update --yes` and `dlnet uninstall --yes` ask `apt` / `dnf` not to ask again (`-y`): without a terminal the package manager aborted at "Is this ok [y/N]" and the package stayed installed. The rpm build skips rpm's post-build `rmbuild` step (it failed after the rpm was written), and the install test shows the container's output when it fails.
- `Promote dev to main` no longer fails at startup: its `release` job now grants `id-token: write` (needed by the npm provenance job of `release.yml`; a called workflow cannot exceed its caller) and passes `secrets: inherit` so `NPM_TOKEN` reaches the publish step.

## [2.5.0] - 2026-12-15

### Added
- **Roadmap and QA scenarios** (docs and tooling only): `upgrade/` holds one file per planned version (2.5.0 to 3.5.0) with scope, test plan and acceptance; `qa/scenarios/` has runnable install, update, uninstall, MCP, client-registration and agent-CLI scenarios and `qa/run_scenarios.py` runs them on an RPM in a Fedora container or in a toolbox with a throwaway HOME and writes `qa/reports/<version>/install-<date>.md`; checklist group I covers them.
- **`dlnet update` and `dlnet uninstall`.** `dlnet update [--check] [--json] [--via github|npm] [--yes] [--dir DIR]` finds the newest stable release for the way DLNet was installed (deb, rpm, macOS pkg, Windows setup, portable archive, pip/pipx/uv wheel, source, container, npm launcher), never installs an older or equal version, downloads to a fresh temporary folder, verifies the SHA-256 against `SHA256SUMS-<os>-<arch>.txt` (a mismatch aborts and cleans up) and applies it (portable: swap keeping `<dir>.old`) or runs / prints the package command; `--check` exits 0 / 1 / 2 (current / newer / lookup failed). No background checks. `dlnet uninstall [--dry-run] [--yes] [--purge-env] [--purge-workspace PATH] [--keep-clients] [--json]` is user-level and plan-only without `--yes`: stops DLNet servers, removes the `dlnet` entry from every known AI client file (rest of the file kept, backups listed and kept), deletes the dashboard state with the MCP token and, on request, the torch env (marker file required) and the workspace (path must be typed back), then prints or runs the package-removal command. The npm launcher sets `DLNET_INSTALLED_VIA=npm` for the program it starts. See [doc/install.md](doc/install.md).
- Dashboard polish: header tooltips, 200-row cap with "Show more", skeleton loading, themed chart colours, no inline styles, idle-aware polling (one request for the navigation badge), stacked-card tables keep multi-part cells together, mobile navigation fits, the AI sections stay off an empty Start page, `dlnet mcp` shows where it lives on Commands, the "Baselines to export" field is no longer 16 px wide, and a "Check for updates" button on Connect > System (calls `dlnet update --check --json` only when pressed).
- **Dashboard journey (dataset -> good designs)**: the run page explains the result ("Why #1": gap of ranks 2-3 to #1 against the noise, indistinguishable group, cost order, verdict, from `dlnet_explain`, fetched once), shows live progress (rung i of n, candidates, elapsed, time left, best rung so far; only that area is redrawn, polling every 10 s with back-off) and, for a failed / lost / cancelled run, a card with the reason, the last 15 log lines and "Start again with these settings"; the leaderboard names its metric and direction ("Val accuracy ↑"), adds a FLOPs column, tags (classical / paper / `≈ #1`) instead of bare letters and says "single run, no noise estimate"; tick 2-4 designs in a run or in Models and press **Compare (n)** (`dlnet_compare`); New design validates budget / baselines / name inline, offers named budget presets (Quick look, Balanced, Thorough, Reproducible), explains and lets you change the guessed target and task, shows sample values, ignores stale detection answers, lists data outside `data/`, keeps start errors on the page, hides the command and the paper comparison under collapsible panels with a sticky Run bar; an empty workspace shows a 3-step checklist instead of zero counters (AI / MCP counters live on Connect). `/api/runs` rows gain `started`, `finished` and `reason`.
- **CLI ergonomics for people and agents.** `dlnet` with no arguments prints a welcome; new `dlnet quickstart` (offline synthetic CSV -> design -> next commands), `dlnet doctor [--json]` (python, torch, device, writable folder, optional tools, a 5 second smoke design; ok/warn/fail with fix hints; exit 0/1), `dlnet info [--json]`, `dlnet completion bash|zsh|fish` (generated from the CLI, no dependency). `design --json` prints the result (out dir, leaderboard, `top_k`, `beats_reference`, `warnings`, `artifacts`) on stdout; `zoo`, `latex` and `paper check` got `--json`. Short flags `-d -t -b -o -k` for `design` / `plan`, env defaults `DLNET_BUDGET`, `DLNET_OUT`, `DLNET_DEVICE`, `--workspace` defaults to `$DLNET_WORKSPACE`. `--budget` accepts `1h30m`; `gan` takes `--budget` (`--budget-s` stays as a hidden alias) and `--device` / `--amp` (with `unfold`; both still train on the CPU). Documented exit codes: 0 ok, 1 check failed, 2 usage/input, 3 data, 4 no valid candidate, 5 budget exhausted.
- **npm launcher `dlnet-mcp`** (`packaging/npm`): `npx -y dlnet-mcp` starts DLNet as a stdio MCP server (uses `dlnet` on PATH, else Podman/Docker with `ghcr.io/duy-huan/dlnet:<version>`, else an error with install links; `--workspace`, `--image`, `--engine`, and `--url/--token` to bridge stdio to a running HTTP server). `release.yml` gets an `npm` job (pack, smoke test, attach the tarball to the Release, publish with provenance only when `NPM_TOKEN` exists); `scripts/release.py check|bump` keep `packaging/npm/package.json` on the project version. Needs `dlnet mcp --stdio` (stdio transport feature).
- **Fedora RPM** (`DLNet-<v>-linux-x64.rpm`, `-linux-arm64.rpm`): every release also ships an rpm for Fedora (`sudo dnf install ./DLNet-<v>-linux-x64.rpm`, remove with `sudo dnf remove dlnet`). It installs the same bundle to `/opt/dlnet` with the `/usr/bin/dlnet` command as the `.deb`. CI builds it with `rpmbuild` in a Fedora container, then installs it with dnf in a clean Fedora container, runs `dlnet --version` and `dlnet selfcheck`, removes it and checks it is gone. `scripts/release.py assets` now requires both rpm files, so a tag is not created without them.
- **MCP over stdio and client registration**: `dlnet mcp --stdio [--workspace DIR]` serves the MCP protocol on stdin / stdout (one JSON-RPC message per line; no port, no token; same tools, sandbox and jobs as `dlnet serve`; `DLNET_WORKSPACE` sets the workspace; stdout carries nothing but protocol messages, logs go to stderr, EOF shuts it down), so `claude mcp add dlnet -- dlnet mcp --stdio` and `podman run -i --rm -v ws:/workspace ghcr.io/duy-huan/dlnet mcp --stdio` work. `dlnet mcp register|unregister <client>` and `dlnet mcp list` edit the user-level configuration of Claude Code, Codex CLI, Antigravity and now Cursor, VS Code, Gemini CLI and Claude Desktop (stdio entry, or `--url` for a running `dlnet serve`; backup kept). The Codex `config.toml` is read with a real TOML parser and never written unless it parses. `dlnet mcp` without `--stdio` or an action is still `dlnet serve`.
- **MCP: an agent can go profile -> plan -> design -> compare -> explain -> train -> export without leaving MCP.** New tools `dlnet_compare` (packages side by side), `dlnet_explain` (the facts behind a rank, from `leaderboard.json`), `dlnet_export` (ONNX / TorchScript / `torch.export` of a trained package; `inference.export` also writes `.ts`) and `dlnet_delete_run`; MCP `resources` (`resources/list`, `resources/read`: `leaderboard.md`, `report.md`, `model.py`, `architecture.svg`); an `outputSchema` on every tool; `dlnet_job` `offset` follows a log; chunked `dlnet_write_file` (`offset` / `append`, up to 2 GB) so an MCP-only agent can load data over 5 MB. See [doc/mcp-server.md](doc/mcp-server.md).

### Fixed
- **Result integrity.** (1) The run cache key now includes the training recipe, AMP and device: re-running into the same `--out` with `--recipe plain` or `--amp bf16` no longer returns the scores of the old setting. Old `.dlnet_cache.json` entries are not reused after this upgrade. (2) `--tolerance` is relative to the best score for unbounded scores (-RMSE, PSNR); accuracy-like scores in [0, 1] keep the absolute meaning. (3) With `--cv-splits` > 1 all splits share the fold-0 test set (before, about 80 % of the test rows of folds 1-2 were train/validation rows of fold 0, i.e. selection rows); data types whose splitter cannot share it (HSI block, super-resolution) mark the test numbers `test_optimistic` and no win is declared from them. (4) Failed seed runs are recorded (`failed_runs`), warned about, and unequal run counts are listed in the verdict; `equalize` no longer leaves a half-trained trainer for `more_runs`. (5) A candidate whose validation score is NaN in every epoch raises a clear "training diverged" error instead of a `TypeError`. (6) Export builds the new output in a temp folder and swaps it in, so a cancelled export keeps the old output readable and the folder can be re-run.

### Changed
- `design` / `plan` progress lines (`[plugin]`, `[budget]`, `[cost]`, `[done]` ...) go to stderr, so `plan --json` is pure JSON on stdout. `design` options are grouped (Data, Budget and hardware, Search, Objective, Advisor and papers, Plugin options); every option has help; `design -h` and `plan -h` have examples; the top-level help lists each command once.
- Bad input is rejected before any startup output: unknown plugin, missing or unsupported `--data`, a `--target` that is not a CSV column (the message lists the columns); `--budget` <= 0 and `--topk` < 1 fail at parse time; `colab status` exits 1 when colab is missing or not logged in; `paper check|build|verify` without cards fails with a clear message.
- The SSRF-safe HTTPS opener (public addresses only, https-only redirects) moved from `dlnet/mcp_tools.py` to the new `dlnet/netutil.py`, shared with `dlnet update`; behaviour of `dlnet_fetch` is unchanged. Package scripts stay root-only and never touch user homes (comments added to `prerm` and the rpm `%preun`).
- **Dashboard restructured around the agent workflow.** Navigation goes from nine pages to five sections: **Start** (overview with status-pill KPI cards, New design, Workspace), **Designs** (runs, run detail, models, model detail, with breadcrumbs), **Lab** (trials, sweeps, Colab, jobs, Commands), **Files**, **Connect** (AI & MCP, System). Old `#/runs`, `#/run/<name>`, `#/jobs`, `#/ai`... hashes redirect to the new ones and an unknown route shows a real "Page not found" page. A primary **New design** button is always in the header.
- **Connect page lists the exact registration commands** with copy buttons: `npx -y dlnet-mcp` (stdio, labelled as possibly not published yet), `dlnet mcp --stdio`, the HTTP url + token (the token stays hidden on screen, Copy copies the real one) and the Podman command; the recent tool calls list stays on the page.
- `dlnet/ui/app.js` (1.6k lines) is split into ES modules under `dlnet/ui/js/` (router, api, components, one file per page), still with no build step; `ui/js/*.js` and `ui/js/pages/*.js` are in the package data.
- Accessibility: skip link; focus moves to `<main>` and the page title is announced on every route change; clickable table rows contain real links; dialogs are `role="dialog"` with a focus trap, Esc and focus restore; status pills carry an icon next to the text (never colour alone); job status changes are announced through an `aria-live` region.
- Errors and empty states: an expired token shows a "reload" banner, a stopped server shows a banner with Retry, server errors show a friendly message with a technical-details disclosure; every empty list offers a next step. On screens under 640px tables collapse to stacked cards.
- **English only.** The dashboard no longer has a Vietnamese translation or a language toggle (`dlnet/ui/i18n/vi.json` removed; `en.json` is the only string table), and all documentation, skills, QA reports and release tooling are in English. `tests/test_english_only.py` keeps it that way. The context keywords of seed selection no longer include Vietnamese words.
- Development runs in Podman: `Containerfile.dev` and `python scripts/ci_local.py --podman`.
- `dlnet_zoo` is paged (`offset`, `limit`, default 40; it returned the whole catalogue), `dlnet_check_spec` leaves out a diagram over 100 kB, `dlnet_profile` cuts very long lists and strings, and `dlnet_read_file` streams the file instead of loading it whole.
- The result of `dlnet_train` no longer comes from regular expressions over the log: `train.py` writes `result.json` (validation, test, parameters) into the trial's folder.

### Fixed
- **Jobs, trials and MCP robustness.** A tool that crashes (IndexError, AttributeError, ...) now returns an `isError` result with the exception type, on stdio and HTTP, instead of leaving the client waiting; a job worker thread can no longer die and leave later jobs `queued` (any exception finalizes the job as failed; "could not save" is no longer reported as "could not start"). Epoch budgets (`400ep`, `epochs=`) obey the server limit (5000 epochs unless `--max-budget` is given in epochs). `dlnet_leaderboard` keeps `val_noise`, `noise_source`, `group`, `roles`, `n_splits`, `test_std` and shows `val_std: null` plus `single_run: true` for one run instead of an exact-looking 0; `dlnet_compare` / `dlnet_explain` say "single run". `ok` is false when a job's result could not be read. Run names are reserved while a job holds them (two queued `dlnet_design` with one `name` no longer delete each other). `trial.json` is written through unique temp files under a per-trial lock, and a sweep driver that crashes marks the sweep `failed` with the reason. A sweep whose trials all failed is `failed`, not `done`; configurations are ranked only among groups with the same number of successful seeds and the same epochs (the others are listed as `unranked` with the reason); `batch=0.5`, `lr=nan`, `lr=inf` are refused. Automatic promotion (`dlnet_train`, `promote_best`) only replaces a package's weights when the trial's best validation beats the score promoted before (`lab/promoted.json`); an explicit `dlnet trials promote` still forces it; `model.pt` and `preprocess.json` are swapped together. A resumed trial truncates `metrics.jsonl` to its checkpoint instead of appending the replayed epochs again. After a restart an orphaned job process is stopped (not just reported `lost`), and `dlnet_delete_run` also checks the jobs of other servers on the workspace.
- Tracebacks on tiny or unreadable data: `design` / `plan` turn the loader's `ValueError` / `OSError` into exit code 3 with a fix hint; `notebook` and `latex` on a folder without `leaderboard.json` say "run `dlnet design ... --out X` first"; a run whose budget ends before any Top-1 exits 5 with a hint instead of an `IndexError`.
- The dashboard printed the word "null" inside the MCP server card (and any card built with an optional child): all modules now fill containers through `put()`, which skips empty children.

### Security
- The file API of the MCP server (`dlnet_write_file`, `PUT /files`) can no longer write into `runs/`, `trials/`, `sweeps/` or `jobs/` (a client could plant a `train.py` that `dlnet_train` then ran), and `jobs/dashboard.json`, which holds the server token, can no longer be read or listed through it.
- `dlnet_fetch` checks the address it actually connected to (DNS rebinding) and follows redirects only to https.
- Download file names can no longer break the `Content-Disposition` header; token comparison in the dashboard no longer fails on non-ASCII headers; the generated GAN `predict` script loads weights with `weights_only=True`.
- **Package manifest.** `dlnet design` (and the GAN and unfold runs) write `MANIFEST.sha256.json` into each package; `dlnet_train`, `dlnet_predict`, trials and sweeps refuse a package whose `train.py`, `model.py`, `predict.py`, `core.py`, zoo files or `config.yaml` changed after the export. Older packages: `python -m dlnet.manifest seal <package>` or `DLNET_ALLOW_UNSEALED=1`.
- Paper cards with an `official:` repository: the generated `model.py` no longer clones anything unless `DLNET_ALLOW_OFFICIAL_CLONE=1`, and then only over https at the full 40-character commit sha (the checked-out commit is compared).
- `dlnet serve`: socket timeout (30 s), at most 128 connections (`503` beyond), failed-token throttle (10 per minute per address, then `429`), a warning when `--token` is on the command line; a tool that raises any exception now returns `isError` instead of dropping the request.
- Dashboard: the state file (it holds the MCP token) is created with mode 0600 from the first byte; `?t=` tokens only work for GET downloads; `/api/import` refuses non-regular files and stops copying at the 8 GB limit.
- `backend=colab` (`dlnet_train`) and colab in `backends` (`dlnet_sweep` start) need `confirm_upload=true`; otherwise the compute-unit estimate is returned and nothing is uploaded.
- Container image runs as the non-root user `dlnet` (uid 1000) and no directory is world-writable; the compose healthcheck probes `/healthz` on 8765 and the Quadlet unit has a `HealthCmd`. Rootless Podman with a bind mount: add `--userns=keep-id:uid=1000,gid=1000`.
- `doc/mcp-server.md` security section rewritten as an honest threat model.

## [2.3.0] - 2026-12-07

- **Training Lab (v2.3): real training, GPU, Google Colab, sweeps, reports.** A roll-up of the phases below; guide and checklist for trying it on a real GPU / Colab: [doc/lab.md](doc/lab.md). Not yet verified on a real GPU or a real Colab account (CI has neither).

- **Training Lab, phase 5: hyperparameter sweeps** (`dlnet/sweep.py`, `dlnet sweep plan|run|list|show|rank|cancel|promote|delete`, MCP tool `dlnet_sweep`, "Hyperparameter sweeps" card on the Lab page): from one or more packages (Top-K) and a dataset, generate trials by grid or random choice over `lr`, `wd`, `batch`, `epochs`, `seed`, `amp` (each configuration is repeated for `--seeds` seeds; if left empty, the tuned lr x0.5/x1/x2 is tried), run them in parallel on this machine (`--local-slots`) and on Colab (`--backends local,colab`, respecting the maximum number of sessions; compute units are estimated against the balance before running, and the run is refused if they are insufficient). Ranking is by the mean over seeds, with a paired t-test (seed against seed) against the best configuration and Holm correction; a single seed = "not tested". `promote` writes the best configuration into the package's `best_hparams.json` (later training runs use it as the default) and copies the best trial's weights. Packages exported before v2.3 (whose train.py has no `--lr/--wd/--batch`) are rejected with a clear message.
- **Training Lab, phase 4: training on Google Colab** (`dlnet/colab.py`, `colab_runner.py`, `colab_cli.py`; `dlnet colab status|usage|login|logout|sessions|stop|settings`, `dlnet trials train --backend colab --gpu T4|L4|G4|H100|A100|cpu`, MCP tool `dlnet_colab_usage`, `dlnet_train` has `backend`/`gpu`): wraps the `colab` program (google-colab-cli). A Colab trial is a job running on this machine: create a session, upload the package + data, run `train.py` with tracking, download `metrics.jsonl` every 20 seconds (curves update in near real time), download the results, then always stop the session (even on error or when Stopped). OAuth login happens right on the Lab page (shows the URL, paste the code); the token lives in a separate `/colab` volume. Compute unit monitoring: balance, rate per hour, hours remaining, balance history (`lab/colab_usage.jsonl`) drawn as a line, units spent by each trial, a session list with a Stop button, warning / blocking thresholds and a maximum number of sessions that you set, and a cost estimate before running. Data and packages leave this machine for Google (the interface warns about this). Colab cannot resume (clone the trial instead). Tested with a fake `colab` that runs the real `train.py`; not yet tried with a real Colab account. The image installs `google-colab-cli` + `keyrings.alt`.
- **Training Lab, phase 3: GPU scan and automatic installation of a suitable PyTorch** (`dlnet/envsetup.py`, `dlnet env scan|plan|setup|status`, MCP tool `dlnet_env`): scans `nvidia-smi` (GPU, memory, driver, highest CUDA), ROCm, Apple MPS; picks a `cu128` / `cu126` / `rocm6.4` / `cpu` build, checks that the index has the right torch version, installs into `DLNET_ENV_DIR` (container: `/workspace/.env`, in the volume) and runs a matrix-multiplication smoke test; `--dry-run`, `--auto`. Every process and every training run uses that directory first. A container with a GPU runs `env setup --auto` by itself on first start (`DLNET_AUTO_ENV=0` to turn it off); `compose.yaml` and Quadlet have a GPU line; the System page has a GPU card with an install button. Multiple GPUs: a new trial gets the least busy GPU. Not yet verified on a real GPU (CI has no GPU; scanning and build selection are tested with a fake `nvidia-smi`).
- **Training Lab, phase 2: the Training Lab page** on the dashboard (`#/lab`): a list of training runs (filter by status, live updates), details with SVG loss / validation curves, a hyperparameter table (used versus the designed values found), an analysis report, Stop / Resume / Clone / Use weights / Delete buttons, a New training dialog (network, data, target column, epochs, seed, lr, wd, batch, device, numeric precision) and a comparison of several runs with overlaid curves. `dlnet_train` has an additional `promote` (false: weights stay only inside the trial).
- **Training Lab, phase 1: real training with recording** (`dlnet/trials.py`, `dlnet/report.py`, `dlnet/trials_cli.py`): each training run is a *trial* `trials/<id>/` (hyperparameters, per-epoch `metrics.jsonl`, checkpoint `last.pt` for resuming, rule-based analysis `report.md`, `curves.svg`); `dlnet trials list|show|curve|report|compare|logs|train|resume|clone|promote|cancel|delete` (every command has `--json`); MCP tools `dlnet_trials`, `dlnet_trial`, `dlnet_trial_curve`, `dlnet_trial_report`, `dlnet_trial_compare`, `dlnet_trial_control`; `dlnet_train` now creates a trial (still saving weights into the package) and accepts `lr`, `wd`, `batch`, `amp`; every plugin's `train.py` has `--lr/--wd/--batch`. Packages exported by an older version automatically get the new `core.py` when a trial is run.
- **Dashboard bug fixes** (found with Playwright, browsing every page at desktop and 390 px, light/dark, then trying the buttons): library errors of the `SystemExit` kind (e.g. a CSV missing `--target`) made the server drop the connection without replying, and now return a 400 error with a message; the New run page has a **target column** selector for CSV (previously tabular data could be neither estimated nor run); the Train button on the Models page has a dialog (target column, ground truth for HSI, epochs, seed, device) instead of running with missing parameters; the Params / FLOPs / Val / Test cells of the Models page no longer show "—".
- **Container image**: split the image push job into `image.yml` (called from release, and runnable by hand for an already tagged version) and fixed the qemu package for Ubuntu's new name; `promote.yml` is granted `packages: write` as well (without it the workflow cannot start).

## [2.2.0] - 2026-12-07

- **`dlnet ui` dashboard rebuilt** (see `doc/ui.md`): a navigation bar with Overview, Runs, Models, Jobs, Files, Commands, AI, System.
  - Tracks every network that was designed (diagram, family, parameters, FLOPs, val/test; train, predict, plain PyTorch, download the zip right on the page); jobs and logs scroll live, jobs can be stopped; choose and change the workspace directory, import files from your machine, open the folder, move runs to `runs/_trash/`.
  - Every CLI command is a form taken directly from the CLI's parser (`dlnet/cli_schema.py`, `cli.build_parser()`), so the interface always matches the CLI; the Advanced section of New run has every option of `design`.
  - The AI page manages the MCP server (turn on / off / restart / test the connection, settings, a token kept between runs, auto-start), the log, sessions and recent tool calls; Claude Code, Codex CLI, Antigravity cards with Connect / Disconnect buttons (`dlnet/mcp_clients.py`) and the states not connected / needs update / server off / ready / connecting.
- **MCP server**: `GET /status` (needs a token) with clients, sessions and recent calls; jobs have an owner and a pid, so several servers sharing one workspace still see each other's jobs.
- **Container**: the image's default command runs the dashboard + MCP server; `compose.yaml`, Quadlet (`packaging/container/`), a multi-architecture image pushed to `ghcr.io/duy-huan/dlnet` on every release; the token is stored in the volume; `DLNET_CONTAINER`, `DLNET_UI_PUBLIC_PORT`, `DLNET_MCP_PUBLIC_PORT`.

## [2.1.0] - 2026-11-24

- **2024–2026 sequence architectures in the zoo** (`dlnet/zoo/ops_v21.py`, 6 new modules, a zoo of 221 modules):
  - `rwkv7_block` (RWKV-7), `kda_block` (Kimi Delta Attention, Kimi Linear), `fox_block` (Forgetting Transformer), `mla_block` (Multi-head Latent Attention, DeepSeek-V2/V3), `mamba3_block` (Mamba-3), and `scan2d_block`, which runs one of the five mixers over pixels in two directions for images / HSI.
  - New families: `rwkv7`, `kimi_linear` (KDA + one MLA), `fox`, `mamba3` for time series; `mamba3_vision` for images. The `--zoo` grammar uses the new blocks automatically.
  - Plain PyTorch, numerically checked against flash-linear-attention 0.6.0 and state-spaces/mamba `e9594ce`: new CI job `verify-v21`, 5/5 layers match (error ≤ 3.6e-7).
  - Regression test `tests/test_v21.py`: causality of all five mixers, the delta rule writing / reading back the right values, the forgetting gate closing attention to the past, one hand-computed Mamba-3 step, the RWKV-7 block starting as the identity. Coverage stays at 100 %.
  - Two old lines that were only reached through random draws of the grammar (`space._sample_dense` attaching scSE, `MobileViTv2Block` when the size is not divisible by the patch) now have their own deterministic tests.

## [2.0.0] - 2026-11-22

- **New plugin `hsi_sr`: hyperspectral image super-resolution** (reason for the major bump: a new kind of task, `super_resolution`, whose output is an image larger than the input).
  - Data: high-resolution cubes (a `.npz` with `hr` is recognized automatically; `.mat` / `.npy` with `--plugin hsi_sr`), one or more cubes. Low-resolution images are simulated following the Wald protocol: `--scale`, `--degrade bicubic|gauss`, `--sr-patch`. From 5 cubes the split is by cube (test on unseen scenes); with fewer, it splits tiles and warns.
  - Metrics: MPSNR (primary), MSSIM, SAM, ERGAS, RMSE. Classical baselines: nearest, bilinear, bicubic interpolation.
  - Models: families `srcnn`, `vdsr`, `edsr`, `rcan`, `sspsr`, `fcnn3d` and size-preserving zoo architectures; new head `srN` (pixel shuffle + bicubic residual); new blocks `edsr_block`, `rcab`, `ssb`, `sr3d` (`zoo/ops_sr.py`, written following the papers' structure, not numerically checked against the original code). L1 loss, flip / transpose augmentation shared between the input image and the target image.
  - Exported package: `train.py`, `predict.py` upscales any low-resolution cube of any size (overlapping tiles, averaged merging), `--export` `.pt2` / `.onnx`, a notebook with a low-res / bicubic / network / ground-truth image comparison, a block diagram that draws the upsample head.
  - MCP: `dlnet_design` / `dlnet_profile` accept `plugin: hsi_sr`, `scale`, `sr_patch`, `degrade`.
  - The `srN` head is initialized to 0: an untrained network is exactly bicubic (a random initialization was 8 dB worse than bicubic after 10 epochs on Salinas ×2).
  - Evaluation on Salinas and Indian Pines (`qa/reports/v2.0.0/`): in 10 minutes on CPU the network is only a few tenths of a dB better than or equal to bicubic; with full training, top-1 on Salinas ×4 beats bicubic by 0.55 dB.
- Fixed: hyperparameter estimation (`hparams`: LR range test, gradient noise scale) used cross-entropy for the `reconstruction` task (autoencoder), treating the normalized image as soft labels, so it measured on a different loss function than the training one. It now uses the task's own loss (`core.loss_for`: MSE; L1 for super-resolution).
- Fixed: the seed selection message printed "1000000000 per class" for data without classes.
- `predict.py` prints the shape of the result array instead of the number of rows.
- Regression test `tests/test_regression_v20.py` locks the two bugs above (red on v1.9.0); `tests/test_hsi_sr.py` covers the new plugin, including one real `design` → `train.py` → `predict.py` run. Coverage stays at 100 %.

## [1.9.0] - 2026-11-14

- **100 % coverage** (previously 97 %, floor 95 %): the `coverage` CI job now fails below 100 % (`fail_under = 100`). All tests run under coverage, including the CLI in child processes and e2e: 2,170+ tests. Only 4 lines have `# pragma: no cover`, each with a stated reason: 2 lines that only run with a CUDA GPU (`channels_last`, `cuda.synchronize`), 2 lines that only run on Windows (stopping a child process).
  - New tests for the rejection branches, fallback branches and size limits that the end-to-end runs do not pass through (`tests/test_cov_*.py`).
  - Removed code that never ran: `Swish`, `ChannelLast`, `cbr`, `meta_shape`, the old concat/add/mul wiring in `zoo/core.py`, dead branches in `paper_import.py`.
- **Regression tests**: `tests/test_regression_v19.py` locks the 4 bugs below; each test is red on v1.8.2 and green after the fix. Together with `test_regression.py` and `test_regression_v18.py` they run in the `regression` job (`pytest -m regression`).
- **Fixed (found while raising coverage to 100%)**:
  - `paper import`: `.float()` / `.to(dtype)` / `.type_as()` were treated as the identity, so `(x > a).float() + (x > b).float()` in a card became an addition of two bool tensors (torch computes OR: the result was 1 instead of 2). It is now a new primitive `cast`.
  - `paper import`: `x[:, True]` was read as `x[:, 1]`; it now reports unsupported.
  - `paper import`: `len(x.shape)`, `for d in x.shape`, `*x.shape` broke when tracing by real values (torch.fx's attribute proxies do not know the values). Every proxy now knows its value.
  - `dlnet serve` with an IPv6 host changed the `address_family` of the whole `Server` class, so every IPv4 server created afterwards in the same process broke.

- Docs: the Podman guide in `doc/install.md` was fully rewritten: installing Podman and `podman machine` (Windows / macOS, RAM ≥ 8 GB), the mount command for Linux / macOS / PowerShell / cmd, the `dlnet-c` shortcut, running in the background, updating to a new version, a table of common errors.

## [1.8.2] - 2026-11-14

- Fixed: the e2e test for prediction from CSV (tabular) trains 30 epochs instead of 5. With 5 epochs, the accuracy on one CI machine was exactly at the 0.6 threshold.

- **Container (Podman / Docker)**: a `Containerfile` at the repo root (Python 3.12, PyTorch 2.15 CPU, DLNet); a directory of the machine is mounted at `/workspace`. With rootless Podman, files written out belong to your user. Guide: `doc/install.md`.
  - `dlnet ui --bind ADDR` (or the variable `DLNET_UI_BIND`): the listening address, still 127.0.0.1 by default; the image sets 0.0.0.0 so that the published port is reachable. The UI still answers write requests only for `127.0.0.1` / `localhost` and with the page's token.
  - `scripts/test_container.py`: builds the image and then tries it as a user would: `--version`, `selfcheck`, `design` → `train.py` → `predict.py` on the mounted directory, `serve` (refuses 0.0.0.0 without a token) and `ui` through the published port, write requests from another host are rejected. The `container` CI job runs this script with Podman.

## [1.8.1] - 2026-11-14

- **`dlnet paper import` rebuilds more networks**:
  - traces by real values when plain `torch.fx` fails: `if` / `len` / `int` on sizes, `mask=None` arguments keeping their defaults, tensors that the model stores itself in forward (ConViT, CrossViT, NFNet, EfficientViT, MobileViT, TinyViT, Hiera, timm's VGG, ...);
  - everything computed only from sizes, constants and buffers is written as constants (coordinate grids, masks);
  - more operations on weights: tile / repeat, repeat_interleave, pad, interpolate, chunk / split / unbind, weight standardization (NF-Net), conv layers;
  - new primitives `unfold_axis`, `im2col`, `col2im` (`Tensor.unfold`, `F.unfold` / `F.fold`, `nn.Unfold` / `nn.Fold`; HaloNet, TNT, VOLO). The zoo has 210 modules;
  - `x.mul_(g)` followed by reading `x` again; `stack(xs, 0).sum(0)`; a learned query expanded over the batch and then passed through Linear; `pos.repeat(B, ...)` on weights (XCiT); `F.rms_norm`; scalar parameters.
- **Re-measured** (`scripts/bench_import.py`, random weights): timm 1.0.31, a fixed sample of 200 networks, **161/163 rebuilt bit-for-bit identical (99 %)**, previously 115/163; torchvision still 75/75. The two remaining networks mix samples within a batch (CSATv2) or use per-sample weights (CondConv). The `verify-v18` CI job keeps a 60-network timm sample at ≥ 90 %.
- Import uses less memory: Swin v2 at 384 px went from 9.9 GB down to 3.3 GB. A network built from a card (`graph`) frees each node's output after its last read: the forward of Swin v2 384 px dropped from over 13 GB to 4.4 GB.
- `rebuild_check` compares outputs on a different batch size than the import used, so a constant that accidentally depends on the batch is detected.
- Fixed: the head of an `nd` feature with only one axis averaged over the whole batch axis.

## [1.8.0] - 2026-11-14

- **Primitive layer library** (`dlnet/zoo/ops_prim.py`): nearly all of `torch.nn` and torch's tensor operations as paper card nodes, each node wrapping the torch layer / function of the same name with the same parameters.
  - Layers: conv and conv transpose with per-axis kernel / stride / padding / dilation, `padding_mode`; BatchNorm / LayerNorm / GroupNorm / InstanceNorm / RMSNorm / LRN with the authors' eps, momentum, affine; about 25 activations (`activation fn: ...`) and PReLU; max / avg / LP / adaptive pooling with all options; upsample; pixel (un)shuffle; channel shuffle; pad; embedding; LSTM / GRU / RNN.
  - Tensor operations: reshape (including when the batch axis is merged with another axis), permute, transpose, flatten, unflatten, squeeze / unsqueeze, slice, select, selecting by an index list, chunk / split, reduce, operations with constants, unary functions, clamp, normalize, roll, flip, cumsum, fft, fill, repeat_interleave.
  - New tensor type `nd` for layouts that fit none of the existing types.
  - Nodes that merge several inputs: add / sub / mul / div / maximum / minimum (with broadcast), concat / stack along an axis, matmul, scaled dot-product attention, `mha` (MultiheadAttention), einsum, `linear_fn` / `conv_fn` (weights computed from parameters).
  - `param`: learnable parameters such as class token, position embedding, layer scale.
  - `static`: computation on weights only, such as the relative position bias table looked up by index or Swin v2's bias MLP.
  - `share`: reuse a layer, with the same set of weights.
  - Tag `primitive`: search never picks these layers.
- **Swin v1 / v2**: `window_attention`, `patch_merge_pad` (`ops_lib.py`) ported from torchvision.
- **`dlnet paper import` rewritten**:
  - `torch.fx` plus one real run, so every size computed from shapes becomes a concrete value.
  - Each node records the original layer name (`ref`); `paper verify` copies weights **by layer name**.
  - Handled: torch.nn subclasses with their own forward (traced into); qkv permutes; LSTM's time-major tensors; a batch axis merged / split when partitioning into windows; constants in the model (saved to `<card>.constants.npz` if large).
  - The card is written as YAML that reads back with the right values: `null`, `1.0e-05`, quoted strings.
- **Measuring how well published networks can be rebuilt** (`scripts/bench_import.py`, random weights, nothing downloaded):
  - **torchvision: 75/75 classification networks rebuilt bit-for-bit identical** (before v1.8: 22/65). 5 networks above 160M parameters are not measured.
  - timm 1.0.31: a fixed sample of 200 networks, **115/163 rebuilt bit-for-bit identical (71 %)**; 37 networks are too large to measure. Details and the list of remaining failures: `agent.md` §16.8.
  - The `verify-v18` CI job keeps torchvision at ≥ 95 %.
- **5 new blocks for search** (`ops_v18.py`), ported from timm and checked bit-for-bit identical (`scripts/verify_v18.py`, 14/14 configurations):
  - `pconv_block` (FasterNet);
  - `gated_cnn_block` (MambaOut);
  - `mobilevit_block`, `mobilevitv2_block` (MobileViT v1 / v2);
  - `sdta_block` (EdgeNeXt).

  The zoo has 207 modules.
- Fixed:
  - an op built with wrong parameters now always reports `ValueError` instead of torch's `TypeError` / `RuntimeError`;
  - the `concat` node of old cards keeps the right tensor type.
- Known limitations:
  - `torch.fx` cannot trace models that branch on data (CrossViT, ConViT, NFNet, timm's EfficientViT, ...): use a level-A card;
  - there is no `~mask` (bool inversion) yet, and no multi-tensor output.

## [1.7.0] - 2026-11-13

- **Compare against 10–20 papers in one command** (`design --papers <directory>`):
  - cards run one after another, with progress `[papers] i/N`;
  - a failing card is recorded together with its error (`leaderboard.json` `papers_failed`, end of the Paper baselines table), and the other cards keep running;
  - each paper network is compared with top-1 run by run (same seed, same split): a Δ test column and the p of a paired t-test, Holm-corrected over all papers (`dlnet/stats.py`), with a better / worse / no significant difference conclusion.
- `leaderboard.json` records per-run scores (`runs.val`, `runs.test`) for every Top-K baseline and every paper.
- **LaTeX tables**:
  - `design` writes `results.tex` (booktabs): Top-K, the best classical baseline, the papers, mean ± std, the best test score in bold, papers with a significant difference marked † / ‡;
  - `dlnet latex <run>` rewrites it for an old run (`dlnet/latex.py`).
- **`dlnet plan`**: estimates a `design` run before running it (same options; `--json`, `--save`). It measures one training step of 8 candidates and of each paper network, then reports:
  - the number of candidates in each successive halving round;
  - the search time and the paper comparison time;
  - the cards that will be skipped, with reasons;
  - the classical score to beat.

  It does not predict scores. There is also an MCP tool `dlnet_plan`, so the server has 20 tools.
- **Optional web interface `dlnet ui`** (`dlnet/ui_server.py`, `dlnet/ui/`; docs `doc/ui.md`). The CLI remains primary.
  - Six screens: workspace, runs, files, new run (with a pre-run estimate), run details (Top-K + papers + Δ/p + diagram + LaTeX + command), AI/MCP (turn `dlnet serve` on/off, LAN, token, Claude Code / Codex / Antigravity configuration, connection test, tool list, log).
  - Every action shows the corresponding CLI command.
  - **Light / dark** following the operating system or chosen by hand. A test checks that every text color reaches a contrast of ≥ 4.5:1 in both modes.
  - Security: 127.0.0.1 only, a per-session token, `Host` and `Origin` checks, paths kept inside the workspace.
  - The installers also smoke-test `dlnet ui`.
- Known limitations:
  - `dlnet plan` does not yet estimate FLOPs/VRAM for papers and has no early score forecast;
  - the paper comparison cannot be resumed after an interruption and does not split across multiple GPUs;
  - a test with 3 runs has weak power.

## [1.6.0] - 2026-11-13

- **Installers for Linux ARM64** (`DLNet-<v>-linux-arm64.deb` / `.tar.gz`): Raspberry Pi 4/5 with a 64-bit operating system, AWS Graviton, Jetson CPUs. Built, smoke-tested, really installed and uninstalled on the `ubuntu-22.04-arm` runner like the other platforms. From v1.6 every tag must have 4 platforms (`scripts/release.py` `PLATFORMS`).
- The Installation section of `doc/user-guide.md` points to the installers; `doc/install.md` is among the hand-written docs that the docs rule checks (`scripts/release.py docs`).
- Known limitation: there is no package for macOS Intel (PyTorch has had no macOS x86_64 build since 2.3).

## [1.5.0] - 2026-11-13

- `dlnet design --rung-score val|tse|val+tse` and `--rungs 1,4,12,30`: rank each successive halving round by validation score, by TSE (training speed estimation: the sum of training losses over epochs, Ru et al., NeurIPS 2021, following the original code rubinxin/TSE), or by both; a custom round schedule (a 1-epoch screening round). `core.Trainer.epoch_losses` records the average loss of each epoch. **Measured; the default stays `val`, `4,12,30`**: after 1 epoch TSE correlates with the final score better than val (Spearman 0.60 versus 0.44) but val keeps the top networks better; end-to-end at 150 epochs on 3 image datasets, `val` and `val+tse` give the same top-1. Numbers and script: `qa/reports/v1.5.0/`.
- `dlnet run-script <script.py> ...`: runs the exported package's `train.py` / `predict.py` using DLNet's own program (for installations without a separate Python).
- **Installers for Windows, macOS, Linux in every release**: `DLNet-<v>-windows-x64-setup.exe` (Inno Setup, adds `dlnet` to PATH, a Start menu entry for the MCP server), `-macos-arm64.pkg`, `-linux-x64.deb`, ready-to-run `.zip`/`.tar.gz`, `SHA256SUMS`. They contain Python and PyTorch CPU (`packaging/`, PyInstaller). On each operating system's runner, `scripts/build_installer.py` smoke-tests the packaged program (`selfcheck`, `design`, `run-script` train/predict, `serve`), then `scripts/test_install.py` really installs the package just built, calls `dlnet` from PATH, uninstalls and checks that everything is clean. `release.yml` only creates a tag when every package is present (`scripts/release.py assets`). Guide: `doc/install.md`. Not yet available: code signing, macOS Intel, Linux ARM.
- Fixed: `doc/cli.md` is generated identically on Python 3.11 and 3.12+ (argparse 3.11 treats a positional `nargs=REMAINDER` argument as required), so CI no longer reports out-of-date docs.
- Fixed (Windows installer): uninstalling did not remove the PATH entry when DLNet was first in the list.

- **DLNet is an MCP service over HTTP: `dlnet serve`** (`dlnet/mcp_http.py`, `mcp_server.py`, `mcp_tools.py`, `service.py`; docs `doc/mcp-server.md`). Claude Code, Codex CLI, Google Antigravity or any MCP client connects to `http://<host>:8765/mcp` and uses DLNet to analyze data, write and check architectures, run `design`, train, predict, read results. 19 tools, 3 sample prompts; long work runs as background jobs with a queue (a tool waits `wait` seconds and then returns a `job_id` to poll, staying within the client's time limit), progress is sent over SSE; an isolated workspace (`data/`, `runs/`, `jobs/`), large files uploaded with `PUT` / `GET /files/...`.
- Protocol: the Streamable HTTP transport, two generations side by side: 2025-03-26 … 2025-11-25 (with an `MCP-Session-Id` session) and 2026-07-28 (sessionless, `server/discover`, `Mcp-Method` / `Mcp-Name` header checks, `resultType`). Security: loopback only by default, binding to an external address requires a bearer token, `Origin` and `Host` are checked (DNS rebinding), paths are kept inside the workspace.
- Verification: `scripts/verify_mcp.py` runs the whole flow (design → train → predict → download) with the **official MCP Python SDK 2.3.0** as the client for both generations (CI job `mcp-sdk` on Linux, Windows, macOS); 18 tests in `tests/test_mcp_http.py`.
- **Removed** the old stdio MCP server (`dlnet mcp` of v0.16–v1.4). `dlnet mcp` is now another name for `dlnet serve`; old clients must be reconfigured following `doc/mcp-server.md`. The `out` parameter of `dlnet_design` / `dlnet_leaderboard` is replaced by `name` / `run` (a directory in the workspace).

## [1.4.0] - 2026-11-13

- **Filling out the module zoo (137 → 158)**, `dlnet/zoo/ops_more.py`, written following the official code and numerically checked on CI (`scripts/verify_more.py`, job `verify-more`): time series `dlinear`, `tsmixer_block`, `tide_block`; graphs `gatv2`, `gcnii`, `appnp`, `sgc`; embedded fields (CTR) `cin`, `autoint_attn`, `senet_fields`, `bilinear_fields`; sets and token pooling `isab`, `pma`, `attn_pool`; images `inception_next_block`, `focal_block`, `non_local`, `pvt_block`, `blur_pool`, `simam`, `gem`. Result: 53/53 comparisons, bit-for-bit identical except the graph layers (a dense adjacency matrix versus PyG's edge list, difference ≤ 3.6e-7). A table of sources and what is not ported (TimesNet: reason) is in `THIRD_PARTY.md`.
- **13 new architecture families (80 → 93)** for `design`: `tide_mlp` (tabular); `dlinear`, `tsmixer` (time series); `inceptionnext`, `focalnet`, `pvt` (images); `gatv2_net`, `gcnii_net`, `appnp_net`, `sgc_net` (graphs); `xdeepfm`, `autoint`, `fibinet` (recommender).
- Standalone `model.py`: two ways of writing the same import (`import torch.nn.functional as F` and `from torch.nn import functional as F`) are no longer treated as a name conflict (previously the package fell back to the `model.py` + `zoo/` form).
- Measured on small data (doc/algorithms.md): no new family beats the old families; `dlinear` is at chance level on the sequence classification task (a linear model for forecasting), kept as a reference point.
- `paper import` runs on real original code (job `verify-papers`): StarNet-S1 produces a 163-node card reaching level B (output bit-for-bit identical); SSFTT cannot be imported because it uses einops, the tool says so clearly and the hand-written card stays at level B.
- Fixed: `doc/cli.md` is generated identically on Python 3.11–3.13 (`paper <cards>` has a default); `paper import` reports "cannot import" instead of crashing when `torch.fx` cannot trace the model (einops, data-dependent branching).

## [1.3.0] - 2026-11-12

- `dlnet paper import`: generates a draft card from the authors' original code using `torch.fx` (one line per layer; `add`, `mul`, `concat`, global pooling, the last Linear layer becoming the head); on an operation it cannot write, it stops and names it. New primitive layers for cards: `maxpool`, `avgpool` (137 modules).
- `dlnet design --papers <card or directory>`: after the search, trains the paper networks on the same data following top-1's protocol (same split, number of runs, epochs, lr / wd / batch); `--paper-recipe` adds one run following the authors' recipe (`--paper-epochs` caps the number of epochs). `leaderboard.md` has a three-column "Paper baselines" table (paper reported / common protocol / authors' recipe), `leaderboard.json` has `papers`, and the `paper_<name>/` package goes into the notebook.
- `core.Trainer` / `train_full` accept `optimizer` (`adamw` default, `adam`, `sgd` with momentum 0.9) to run a paper's recipe.

## [1.2.0] - 2026-11-12

- Card verification against the original code (GitHub Actions `verify-papers`): StarNet-S1 and SSFTT reach level B, output bit-for-bit identical, equal parameter counts; results in `papers/*.fidelity.json`. Sample packages of 4 cards in `examples/papers/`. A card with `official.skip_verify` (FAHM: the original code needs a CUDA kernel) is skipped and stays at level C.

- **Paper network cards** (`dlnet/paper.py`, directory `papers/`): a published network written as readable YAML (`paper`: source and numbers the paper reports; `official`: the authors' repo, commit, class; `architecture`: one line per block `{id, from, module, repeats, args}`; `blocks`: the paper's own blocks, with `$dim` parameters; `training`). The command `dlnet paper check | build | verify`. `build` exports a package like any baseline (plain PyTorch `model.py`, `architecture.svg`); `--into <output directory>` gives a package sharing the data, `train.py` and notebook of that run.
- **Measured fidelity level**: A = uses the authors' own layers; B = copy the original model's weights into the card's network and compare outputs (`paper verify`, CI job `verify-papers`, results written to `<card>.fidelity.json`); C = written from the paper, only checking sizes and the parameter count against the paper.
- Zoo: the `graph` combinator (a directed graph: `from`, `concat`, `add`, `mul`) and two primitive layers for cards `conv`, `linear` (135 modules); the block diagram can draw graphs with shortcuts.

## [1.1.0] - 2026-11-12

- **Training notebook `baselines.ipynb`** in every output directory (`dlnet/notebook.py`), running on Jupyter or Google Colab: setup (clone the repo or download the zip on Colab, install what is missing, pick a GPU), data (same split and preprocessing), one section per baseline (block diagram, layer-by-layer graph with torchview, full training, curves, test metrics, saving `model.pt`), a comparison, then reloading each baseline and plotting the results. The command `dlnet notebook <out> --data ...` for old directories (also updates the package's helper modules `core.py`, `inference.py`, ...).
- **Paper-style block diagram `architecture.svg`** for every package (`dlnet/diagram.py`, plain SVG, no dependencies): blocks colored by kind, key parameters, real output sizes; residual, parallel branches, repeated blocks, encoder–decoder with skips.
- `core.train_full` records `tr.history` (training loss, validation score, learning rate per epoch).

## [1.0.2] - 2026-11-12

- Fixed (QA of `examples/`, image segmentation): `design` pre-built every candidate before searching, so (a) a model that could not be allocated (an attention block on a 256×256 image demanding 60 GB) broke the whole run, and (b) 100 models sitting in memory at once ran the machine out of RAM. Candidates are now built one at a time when their turn comes (`search._open`); a candidate that cannot be built is dropped and recorded in the warnings; a candidate dropped for not fitting the budget is freed immediately.
- Fixed (QA of `examples/`, Oxford-IIIT Pet 37 breeds): image / sequence / graph files with integer labels 0..K−1 (or 1..K) and more than 20 classes were treated as a regression problem without any notice. `detect_task(y, labels=True)` now recognizes this as classification (integer type, consecutive codes, each class ≥ 2 samples); CSV tables keep the old rule. Every remaining ambiguous case (integers, more than 20 values) has a warning showing how to force `--task`.

## [1.0.1] - 2026-11-12

- Fixed: `predict.py --export model.pt2` wrote the whole dataset into the file as well (for example CIFAR-10: a model with 73 thousand parameters produced a 74 MB file), because the sample input was a slice sharing memory with the entire dataset. The sample input is now copied separately (`inference.export`): the file is 0.4 MB, and the graph and predictions are unchanged. Has a regression test.

## [1.0.0] - 2026-11-12

- v1.0 measurements (agent.md §9.9, doc/algorithms.md §7): tabular, image, time series with 3 seeds; HSI Indian Pines with 2 seeds (resnet2d 0.9841; fahm 0.9733; mambahsi_plus 0.9732; cnn2d 0.9720; ssftt 0.9620; mambahsi 0.9419). No new family yet beats the old families at a small budget on CPU.

- **The exported package's `model.py` is the generated network itself, written in plain PyTorch** (`dlnet/standalone.py`): the source of exactly the network layers used + `build_model()` with explicit constructor calls; it does not import DLNet, and there is no `zoo/` directory in the package. The file is run and compared with the searched network before being written (same parameters, same seed giving the same weights, same output); measured over the whole zoo: 238/238 (op, type) pairs and 79 families are all "identical". If it cannot be written, the old form is kept and the reason is recorded in `report.md`. The new command `dlnet standalone <package>` converts an old package (keeping `model.pt`). Gated DeltaNet: the untrainable parameter `D` is placed directly in the block class.

- `scripts/ci_local.py`: runs the CI gates on your machine before pushing (`--quick`, default, `--full`); `--install` installs a pre-push hook (`scripts/hooks/pre-push`) so that every `git push` checks first by itself. The rule is recorded in agent.md §10 and the skill `git-dev-main`.

- CI: a push that only changes example data / results (`examples/*/*/input|output|qc`) does not trigger CI and Promote; a new push to the same branch replaces the CI run still in progress (previously runs piled up).

- CI: `examples/<domain>/<dataset>/input/` (the publisher's original data files) is allowed up to 95 MB, under GitHub's hard limit of 100 MB; everywhere else the limit stays at 50 MB (`tests/test_env_setup.py`). Code generated by an example run (`examples/*/*/output`) is outside the scope of ruff.

- Fixed the time budget (found while running QA of `examples/`): `--budget 90s` ran for more than 12 minutes. The first candidate is always trained, and an untrained candidate was priced by FLOPs, but FLOPs do not count the cost of Python loops (MambaVision, KAT, xLSTM are 10–100 times slower than their FLOPs suggest). `Trainer.probe_epoch_seconds` now measures one real forward+backward step (leaving weights, buffers, RNG unchanged) to price them; rung 1 only runs candidates that fit the budget, and when there is no room it trains the cheapest candidate. The same command now finishes in 85 s. Has a regression test.

- Fixed performance: the Mamba scan loop (`selective_scan`) and Gated DeltaNet use `unbind` instead of indexing step by step; backward used to allocate a tensor of zeros the size of the whole block for each step (O(L²)). A FAHM training step went from 13.8 s to 2.1 s, MambaHSI 5.3 s → 1.3 s, MambaHSI+ 23.1 s → 5.8 s (batch 64, 1 CPU thread); numerical results are unchanged. Has a regression test.

- Docs rule: every change or upgrade must update `README.md` and `doc/` (agent.md §17 rule 0); `python scripts/release.py docs` checks it in the `lint` job (an error on a release commit, a warning on an ordinary commit); `tests/test_docs.py` checks the module count in the README and the README links.

Milestone M27: **v1.0**, filling out the block zoo following the survey `qa/reports/v0.24.0/module-survey.md`; `agent.md` §9.9.

### Added
- **33 new ops** (100 → 133), rewritten in plain torch following the official code (pinned commit), numerically compared with the original code on GitHub Actions:
  - attention / normalization: `gated_attn_block` (Gated Attention, NeurIPS 2025), `diff_attn_block` (Differential Transformer, ICLR 2025), `dyt` (DyT, CVPR 2025), `rope_vit_block` (2-D RoPE);
  - convolution: `wtconv`, `wtconvnext_block` (WTConv), `uib`, `mobile_mqa` (MobileNetV4), `lsnet_block` (LSNet, CVPR 2025), `star_block` (StarNet), `efficientvit_block` (EfficientViT), `msca`, `msca_block` (SegNeXt);
  - sequence: `gated_deltanet_block` (Gated DeltaNet, ICLR 2025), `mlstm_block` (xLSTM), `mambavision_block` (MambaVision, CVPR 2025), `gr_kan`, `kat_block` (KAT, ICLR 2025);
  - HSI: `mambahsi_block`, `mambahsi_plus_block`, `ssftt`, `fahm`;
  - tabular / time series: `realmlp` (RealMLP, NeurIPS 2024), `timemixer` (ICLR 2024), `timexer` (NeurIPS 2024);
  - graph: `gps_layer`, `rwse`, `graph_lin` (GraphGPS), `polynormer` (ICLR 2024), `sgformer` (NeurIPS 2023);
  - recommender: `finalmlp`, `dcnv3`, `wukong`.
- **17 new families**:
  - HSI: `mambahsi`, `mambahsi_plus`, `ssftt`, `fahm`;
  - tabular: `realmlp`;
  - time series: `timemixer`, `timexer`, `xlstm`, `gated_deltanet`;
  - images: `mambavision`, `kat`;
  - graph: `gps_net`, `polynormer_net`, `sgformer_net`;
  - recommender: `finalmlp`, `dcnv3`, `wukong`.
- Numerical comparison (CI `verify-next`, `verify-hsi`, `verify-domain`, `verify-seq2`): see THIRD_PARTY.md, section v1.0. `tests/test_v1.py`: closed-form answers, causality, autocast, `torch.export`.
- `scripts/bench_v1.py`: measures the new families against the old families on the same split (tabular, image, sequence); numbers in `agent.md` §9.9.

### Not done
- OverLoCK (NATTEN, three-branch architecture), xLSTM-Mixer (sLSTM), TabR/ModernNCA (kNN retrieval during training), pretrained models (the proxy blocks them).

## [0.24.0] - 2026-11-11

Milestone M26: frequency-domain modules (FFT/iFFT), `agent.md` §9.8.

### Added
- `dlnet/zoo/ops_freq.py`: frequency-domain ops written following the official code: `global_filter`, `gfnet_block` (GFNet), `afno`, `afno_block` (AFNO), `spectral_conv`, `fno_block` (FNO), `ffc_block` (FFC), `fca` (FcaNet, DCT), `fnet_block` (FNet); for hyperspectral images: `spectral_gf` (Fourier filtering along the spectral axis) and `spectral_rfft` (the Fourier coefficients of each pixel's spectrum). The search grammar uses these ops automatically.
- New HSI families: `gfnet2d`, `fno2d`, `afno2d`, `ffc2d`, `fcanet2d`, `spec_fft2d`, `fourier_ss`; spatial blocks `gfnet`, `fno`, `afno`, `ffc`, `fca` for composed models (`composed`).
- Measured on Indian Pines (`scripts/bench_freq_hsi.py`, 3 seeds): no frequency family beats ResNet on OA beyond the noise; `spec_fft2d` with all 200 bands reaches OA 0.987 (ResNet 0.986) and AA 0.984 (ResNet 0.969; better on 2/3 seeds). FNO/AFNO are worse than CNN on 9×9 patches. Full numbers: `agent.md` §9.8.
- `scripts/verify_freq.py` + CI job `verify-freq`: numerically compares GFNet, AFNO, FFC, FcaNet with the original code (pinned commit); `tests/test_freq.py`: closed-form answers for circular convolution, FNO's frequency corners, FNet, the DCT basis, autocast and torch.export.
- Numerical comparison of the v0.23.0 families with the original code: **7/7 match** (TabM, PLR, PatchTST bit-for-bit identical; iTransformer ≤ 4.8e-7). `verify_modern.py` copies weights by name.
- CI `verify-modern.yml`: runs `scripts/verify_modern.py` on GitHub Actions with original code pinned by version (tabm 0.0.3, rtdl_num_embeddings 0.0.12, PatchTST/iTransformer commits).

## [0.23.0] - 2026-11-11

Milestone M25 (Milestone 4 of the post-audit roadmap, `agent.md` §9.7).

### Not done
- Pretrained models (the proxy blocks the weight source); model-based search (DEHB, PriorBand); graph transformer, DCNv2, Mamba for HSI.

### Added
- Tabular families **`tabm`**, **`tabm_plr`**: TabM (Gorishniy et al. ICLR 2025) with an `ensemble` head (each member has its own output layer and its own loss; the prediction averages the probabilities), with the option of PLR(lite) numeric embeddings.
- Time series families **`patchtst`** (Nie et al. ICLR 2023) and **`itransformer`** (Liu et al. ICLR 2024).
- `scripts/verify_modern.py`: numerically compares the new blocks with the official code (`tabm`, `rtdl_num_embeddings`, the PatchTST repo, iTransformer). **Not yet run** in this version: the new blocks have only been compared by reading the code.
- Measured on the same split, 3 seeds: TabM+PLR 1.000 versus MLP 0.957 on wine, the other tabular datasets within the noise; PatchTST/iTransformer 1.00 versus the old Transformer 0.37 on a synthetic sequence dataset.

## [0.22.0] - 2026-11-11

Milestone M24 (Milestone 3 of the post-audit roadmap, `agent.md` §9.6).

### Added
- **`--recipe modern|plain`** (default `modern`): augmentation for images (shift, horizontal flip for color images and segmentation) and label smoothing 0.1; full training has a warm-up followed by cosine. Measured: CIFAR-10 3k +10 test points (2/2 seeds); small grayscale images unchanged beyond significance.
- The exported package is usable right away: `train.py` saves `model.pt` and `preprocess.json`; **`predict.py`** predicts a new file (CSV / `.npz` / cube) in the original labels for every kind of data; `--export model.pt2` (torch.export) or `model.onnx`; `inference.py` for use in Python code.
- Leaderboard: `search_coverage` (the number of candidates trained) and a warning when Top-K is short.

### Fixed
- `train.py` runs from any directory.
- A `.npz` with array names other than `X`/`y` is no longer wrongly sent to the HSI plugin; the message lists the arrays and how to name them.
- Clear messages for: a file that does not exist, `--max-params abc`, a limit that eliminates every candidate, a wrong `--target` (suggesting the nearest column).
- Installation docs: torch CPU before `requirements.txt`, Python 3.10–3.13; the requirements of each kind of package.

## [0.21.0] - 2026-11-11

Milestone M23 (Milestone 2 of the post-audit roadmap, `agent.md` §9.5).

### Changed
- Successive halving splits the budget evenly across rungs (4/12/30 epochs): fewer candidates but the Top-K is trained deeper (measured at 150 epochs: 12 → 30 epochs; top-1's test did not change significantly, +0.005 ± 0.02).
- Evolution is skipped automatically when the budget is not enough to train children to 12 epochs.
- The remaining budget re-runs the best finalists (measuring real noise) before hyperparameter estimation.
- **`--hparams auto|on|off`** (default `auto`: only estimates for finalists with ≥ 2 runs); the estimation cost is counted in the epoch budget; the suggested LR = the LR at the loss minimum / 10.
- The hand-written prior no longer votes in seed selection once a surrogate exists (and there is no `--context`).
- Hyperband and successive halving top up the Top-K with candidates from the previous rung when the last rung runs short of people.

## [0.20.0] - 2026-11-11

Milestone M22 (Milestone 1 of the post-audit roadmap, `agent.md` §9.4, `qa/reports/v0.19.0/SUMMARY.md`).

### Fixed
- `--scheduler hyperband` no longer crashes (`KeyError: 'val0'`) when the epoch budget runs out exactly on time.
- A candidate that raises an error or diverges (NaN/inf loss, a non-finite score) is dropped and recorded in `failed_candidates`, and no longer stops the run or spoils the ranking order.
- The final ranking only compares models with the same number of epochs: a model with fewer epochs is trained further if budget remains, otherwise it is ranked after. The leaderboard has `epochs` and `runs` columns.
- "± 0" when there is only one run is replaced by the sampling error of the validation set; the "indistinguishable" group uses this noise.
- The `best-small` role is no longer assigned to a model larger than top-1; `most-stable` is only assigned when there are ≥ 2 runs.
- The "beats the baseline" conclusion requires being better on test by more than the sampling error, and accounts for noise for regression problems.
- CSV: a numeric column with a few odd values is read as a number instead of being one-hot encoded into hundreds of columns; a wrong `--target` reports a clear error.
- The VRAM estimate of a very small model is no longer rounded to 0.

### Added
- A **Warnings** section at the top of `leaderboard.md` (and `warnings` in the JSON): top-1 with few epochs, a single run, a Top-K mixing epochs, failed candidates, HSI pixel split (spatial leakage), abnormal CSV columns.
- The quality audit agent team: `qa/CHECKLIST.md` (34 criteria: reliability, cutting edge, feasibility, algorithms), 4 agents in `.claude/agents/`, the skill `quality-audit`. Audit results of v0.19.0 and the roadmap: `qa/reports/v0.19.0/SUMMARY.md`, `agent.md` §18.1.

## [0.19.0] - 2026-11-11

Milestone M21 (see `agent.md` §9.3): training on GPU.

### Added
- **`--device auto|cpu|cuda|cuda:N|mps`**: trains on a CUDA GPU (or Apple MPS) when available; `auto` picks the GPU if torch sees it. Data is copied to the GPU once; HSI cuts patches right on the GPU.
- **`--amp auto|off|bf16|fp16`**: mixed precision (bfloat16, or float16 with loss scaling on older GPUs); `channels_last` for images on CUDA. On CPU it stays float32.
- Exported package: `train.py --device ... --amp ...` (uses the GPU automatically if present by default).
- MCP: the tool `dlnet_design` accepts `device`, `threads`.
- The leaderboard's `budget` block records the device and precision.

### Testing
- Not yet run on a real GPU (the development environment and CI have no GPU). Checked: every candidate of the 8 plugins runs `forward` (train and eval) on the `meta` device, where device-mismatch errors show up as on CUDA; the training loop runs through on `meta`; autocast bf16/fp16 and `GradScaler` run on CPU with the same precision as float32; the CPU float32 path gives results bit-for-bit identical to v0.18.0.

## [0.18.0] - 2026-11-11

Milestone M20 (see `agent.md` §9.2): stability when running in parallel and respected budgets.

### Added
- **`--threads N`** (`dlnet/threads.py`): limits the threads of torch, BLAS and OpenMP (scikit-learn, torch) for the whole run. Default `0` = the number of idle CPUs. New dependency: `threadpoolctl` (which already ships with scikit-learn).
- Budget reporting by phase: a `budget` block in `leaderboard.json`, a "Budget" section in `leaderboard.md`, a `[budget]` line on screen; a warning when exceeded by more than 10%.

### Fixed
- Several `design` commands running at the same time could hang for tens of minutes in the HistGradientBoosting baseline because OpenMP fought over threads (4 commands of 30 s: > 10 minutes; now 30–31 s).
- The budget is no longer exceeded by a training run that starts right before the deadline: DLNet only starts a run when it predicts it will finish before the deadline (search, Hyperband, the multi-seed phase, hyperparameter estimation). With an epoch budget, the number of epochs trained does not exceed the budget.
- JSON files are always valid: `NaN`/`inf` (for example the intrinsic dimension of data with duplicate samples in `profile.json`) are written as `null`.

## [0.17.0] - 2026-11-11

Milestone M19 (see `agent.md` §9.1, §18): full regression tests, reproducible budgets.

### Added
- **`--budget 400ep`**: a budget by number of training epochs (`dlnet/clock.py`). The same command gives the same leaderboard on a fast or slow machine; non-training steps are not counted.
- Coverage measurement (`coverage`, counting CLI commands in child processes too): 90% → 97%; the `coverage` CI job with a floor of 95% (`pyproject.toml`).
- New tests: `tests/test_cli_flows.py` (every option branch of `design`), `tests/test_coverage_gaps.py` (input checks, plugins, the GAN package, MCP, advisor, spec errors, RepVGG `fuse`, `train_full`).
- `--plugin autoencoder` / `reconstruction` are other names for `image_reconstruction` (the CLI help said so but it used to report an error).
- `agent.md` §18: the proposed upgrade roadmap (stability, efficiency, intelligence).

### Fixed
- `design` crashed when the advisor failed on the first call but answered in an evolution round; the `ai_advisor` block is now always present when an advisor is used.
- Constant or duplicate-point data: no more 0/0 warning in the intrinsic dimension estimate; `pca_dims_for_95pct_energy` does not exceed the number of features.
- The e2e tests that assert quality use an epoch budget, and no longer go red when the machine is slow.

## [0.16.0] - 2026-11-10

Milestones M17 and M18 (see `agent.md` §16.6, `doc/algorithms.md` §3, `doc/ai-advisor.md`).

### Added
- **Zero-shot surrogate ZAP** (`dlnet/surrogate.py`, Öztürk et al. 2022): learns a mapping (data card, architecture traits) → ranking using a pairwise ranking loss; takes part in seed ranking (`--surrogate-weight`).
- **Built-in meta-dataset** `dlnet/data/meta_image.jsonl`: 14 image datasets (CIFAR-10/100, flowers, MNIST, Fashion-MNIST, ...) × 24 architectures; turn it off with `--no-builtin-meta`. `--meta-store` now records the data card and each candidate's result.
- `scripts/build_meta.py`, `scripts/bench_surrogate.py` (leave-one-dataset-out): Borda(ZAP) Spearman +0.67 versus +0.19 for the hand rules and +0.33 for parameter counting.
- **Optional AI advisor** (`--advisor claude|codex|gemini`, `--advisor-cmd`): an AI CLI ranks seeds and proposes architectures before the search and at every evolution generation; the answers are checked like data. `leaderboard.json` has an `ai_advisor` block.
- **MCP server** `dlnet mcp` (stdio, JSON-RPC): tools `dlnet_profile`, `dlnet_candidates`, `dlnet_zoo`, `dlnet_check_spec`, `dlnet_design`, `dlnet_leaderboard`; configuration for Claude Code, Codex CLI, Antigravity, Gemini CLI in `doc/ai-advisor.md`.
- `--extra-specs file.json`: add hand-written (or AI-written) architectures to the pool.
- The skill `ai-advisor`.

## [0.15.0] - 2026-11-10

Milestone M16 (see `doc/user-guide.md` §5, `doc/algorithms.md` §2, `agent.md` §17): the optimization objective and the doc set.

### Added
- **`--objective accuracy | params | flops | balanced | pareto`** (`dlnet/objectives.py`): the smallest within `--tolerance` of the best model (ε-constraint); the MnasNet reward `acc × (cost/T)^w` (`--target-cost`, `--cost-weight`, `--cost params|flops`); Pareto ranking (non-dominated sorting + NSGA-II's crowding distance). Applied at every step: between rungs, evolution tournaments, Top-K. `leaderboard.md` always has a Pareto front table.
- `--max-params`; `--goal balanced`; seed selection by `--objective`.
- **The `doc/` directory**: `README.md` (table of contents, docs version), `user-guide.md`, `architecture.md`, `algorithms.md`, and `cli.md`, `zoo.md` generated automatically by `scripts/gen_docs.py`.
- `python scripts/release.py bump X.Y.Z`: fixes the version everywhere, the CHANGELOG section, the docs version, and regenerates the docs; `release.py check` reports an error when `doc/README.md` has a different version; `tests/test_docs.py` reports an error when the auto-generated docs differ from the code or have broken links.

## [0.14.0] - 2026-11-10

Milestone M15 (see `agent.md` §16.5): data analysis, seed selection, standard search algorithms.

### Added
- **Image data card** (`dlnet/datacard.py`): size, class imbalance, power spectrum slope, high-frequency energy, correlation length, edge density, positional dependence, color channel correlation, 1-NN, and two linear probes (pixels versus random convolutional features). Printed at `[datacard]`, recorded in `leaderboard.json`.
- **Seed selection** (`dlnet/seeds.py`, `--seeds N`, `--context "..."`, `--goal small`): architecture traits read from the modules in the spec, rules by data card and context (with the reason printed), Borda rank aggregation with meta-learning (kNN + the greedy portfolio of Auto-sklearn 2.0) and, when `--seed-proxies` is on, a majority vote of zero-cost proxies (Abdelfattah 2021). A ResNet is always kept as a reference point.
- **Hyperband** (`--scheduler hyperband`, Li et al. 2018, Algorithm 1) and **aging evolution** (Real et al. 2019, tournament `--tournament`, population `--evolve-population`) replacing picking the 6 best parents.
- **SNIP** and **ZiCo** proxies (following the official code); the Spearman report also has `vote` and `seed_prior`.
- `scripts/bench_seeds.py`: compares all / random N / data-driven N / data-driven N + Hyperband at the same budget.

### Measured (see `agent.md` §16.5)
- The prior from the data card does **not** yet predict the training ranking (Spearman −0.18…+0.35 on MNIST, Fashion-MNIST, two synthetic datasets); therefore `--seeds` defaults to 0 (no candidates are dropped) and proxies are still not used to drop candidates.

### Fixed
- Multi-channel images are stored contiguously in memory: previously a channels-last stride made torch 2.15 crash ("double free or corruption") in multi-threaded backward.
- The zero-cost proxy step gets 10% of the budget counted from when it starts (previously the data card and baselines had used it all up, and the proxy report vanished).
- An autoencoder is compared with a PCA whose number of components does not exceed its code size (previously always compared with PCA-32).

## [0.13.0] - 2026-11-10

Milestone M14 (see `agent.md` §13.8, `THIRD_PARTY.md`): image blocks from mainstream libraries.

### Added
- **Segmentation decoders of segmentation_models_pytorch 0.6.0**: `unet`, `unetpp` (UNet++), `fpn`, `deeplabv3`, `deeplabv3plus`, `pspnet`, `linknet`, `upernet`, `segformer`, with the option `attention: scse`; matching segmentation families; presets; the `decoder` mutation.
- **13 blocks from timm and MONAI** (`dlnet/zoo/ops_img.py`): `scse`, `coord_attn`, `gc_block`, `grn`, `sk_conv`, `split_attn`, `ghost_bottleneck`, `res2net_block`, `convmixer_block`, `repvgg_block` (with `fuse()`), `poolformer_block`, `segres_block`, `unet_res_block`; classification presets `ghostnet`, `repvgg`, `poolformer`, `convmixer`, `segresnet`, `nnunet_res`, `res2net`, `sknet`, `resnest`, `resnet_cbam/eca/coord/gc`.
- `scripts/verify_vision_libs.py`: numerically compares with timm, torchvision, smp, MONAI (39/39 match).

### Changed
- `cbam`, `eca`, `inception`, `window_attn`, `mixer_block` rewritten following the original code (timm, torchvision); the decoders `unet`, `fpn`, `aspp` replaced by the smp versions. The parameter counts and results of models that use them differ from v0.12; `dec: "aspp"` can still be read (it is `deeplabv3`).
- `window_attn` no longer demands that the size be divisible by the window (it pads like torchvision).

## [0.12.0] - 2026-11-10

Milestone M13 (see `agent.md` §13.7, `THIRD_PARTY.md`): ports of graph, id/recommender, autoencoder/VAE, GAN.

### Added
- **The `graph` type** and the `graph` plugin (a `.npz` with `X`, `A`, `y`): GCN, GAT, GraphSAGE, GIN layers and a readout; families `gcn_net`, `gat_net`, `sage_net`, `gin_net`, `graph_mlp`; a classical baseline on graph statistics. Two grid filters from rasbt (`grid_graph_avg`, `grid_spectral_conv`).
- **The `ids` type** and the `recsys` plugin (a `.npz` with `ids`, `y`): `embed_fields`, `gmf`, `pair_dots`; families `mf`, `ncf`, `fm`, `dlrm`; a one-hot baseline.
- **The `reconstruction` task** and the `image_reconstruction` plugin (a `.npz` with only `X`): families `conv_ae`, `vae` (`vae_bottleneck` with KL), a PCA baseline; metrics MSE, PSNR.
- **The `dlnet gan` command**: DCGAN from the zoo, ranked by MMD², Gaussian and training-image baselines; the exported package has `sample.py`.
- The zoo has presets and samplers for `graph` and `ids`; `head: "none"` for models that do not need a head.

### Fixed
- The cost model now also applies to the child candidates of the evolution round (previously their MFLOPs column was empty).
- `moe` is rejected on `ids` input (the gate needs real values); the residual projection reports `ValueError` for unsupported types.

### Known limitations
- Graph: only small dense graphs; on synthetic data the GNN is **worse** than the graph statistics baseline. Recommender: pointwise only, no BPR pairwise loss yet; the MF results are good because the synthetic data was generated exactly following the factorization. Autoencoder: 32-component PCA beats the conv-AE on digits; the PCA baseline does not match the code size by itself.
- GAN: only DCGAN, only MMD² in pixel space (no FID); no CVAE and conditional GAN yet.

## [0.11.0] - 2026-11-10

Milestone M12 (see `agent.md` §13.6, `THIRD_PARTY.md`): one single library, a FLOPs/VRAM cost model, numerical comparison with the original code.

### Added
- **Cost model** (`dlnet/zoo/cost.py`) for every candidate: FLOPs per sample (matrices and convolutions), activation memory and estimated training VRAM, measured on the `meta` device (costing no memory). `--max-flops 50M` and `--max-vram 4000` drop candidates before training; the leaderboard has MFLOPs and MB columns, and `report.md` has a cost model line.
- **Numerical comparison with the original code** (`scripts/verify_numeric.py`): copies weights from the original block into the zoo's block and then compares outputs. 24/24 blocks match, including Mamba and Mamba-2 (`selective_scan_ref` and `Mamba` from `mamba_ssm`, difference 0), cortex's transformer and conv1d residual blocks, the ViT encoder block, Swin PatchMerging, MobileNetV3, RegNet, ConvNeXt, EfficientNet, ShuffleNet, SqueezeNet, ResNet/ResNeXt.
- HSI modules in the zoo: `center_spectrum`, `to_vol`, `vol_to_map`, `tucker_conv`, `pool_flatten`; `conv_bn_act` and `pool` accept a per-axis kernel (`k=[7,3,3]`) and `pad: "valid"`; `par` has `merge: "gated"`.
- `dlnet/zoo/families.py`: 33 model families (tabular, image, segmentation, time series, HSI) written as recipes that generate zoo specs.

- **Mamba-2** (`mamba2_block`, chunked SSD, plain PyTorch): matches `mamba_ssm`'s `Mamba2Simple` to 2.4e-7 and `ssd_minimal` to 0; no length limit unlike the sequentially scanned version of Mamba.

### Changed
- **Removed `library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py` and the `blocks` command**: every family is a recipe over the zoo, so only one registry, one static checker, one cost model remain, and every mutation/crossover applies to the old families too. `model.py` in the exported package is a one-line shim using the `zoo/` directory. 22/33 families have parameter counts exactly equal to the old versions, the rest differ by ≤ 10%.
- `transformer_block` following cortex: no bias by default (`bias=0`), with `cortex_skip` added to reproduce cortex's skip branch.
- `conv1d_resid` uses cortex's exact per-channel LayerNorm. `pool` rounds up when the size is odd.

### Fixed
- The numerical comparison found and fixed: MobileNetV3's SE placed on the expanded channels; the difference between cortex's transformer and the standard transformer (now an option).

### Known limitations
- VRAM is an estimate, not yet compared with GPU measurements (there is no GPU in the development environment). FLOPs do not count elementwise operations, normalization, activations and Mamba's scan loop.
- Not yet compared with the original code: `window_attn` (no relative position bias), the reduced ASPP/FPN/FCN, CBAM, ECA, Inception, MLP-Mixer, GLU, DCN, FT-Transformer, U-Net.
- The families that differ by ≤ 10% from the old versions (see `THIRD_PARTY.md`), so their training results may differ from the previous version.

## [0.10.0] - 2026-11-10

Milestone M11 (see `agent.md` §13.6, `THIRD_PARTY.md`): refactoring the core into a typed module zoo and architecture search.

### Added
- **`dlnet/zoo/`**: a typed module zoo shared by every plugin (tabular, HSI, image, segmentation, time series). 54 modules with declared input/output types, parameter space, functional tags and origin; gathered from rasbt/deeplearning-models, prescient-design/cortex, ylongqi/openrec, yamsgithub/modular_deep_learning, pytorch/vision and state-spaces/mamba (licenses are not considered because it is for internal use). To list: `python -m dlnet zoo`; what is not ported and why: `THIRD_PARTY.md`.
- **Architecture is a JSON spec tree** composed of modules and the operators `seq`, `res`, `par`, `rep`, `moe`, `encdec`. `zoo.check` statically checks types, shapes and parameter counts (built on the `meta` device) before training.
- **Architecture search**: `design` now adds candidates from the zoo (`--zoo N`, default 12: at most half are presets of famous architectures written as specs, the rest are random samples from the grammar) and runs evolution (`--evolve G` generations, `--evolve-pop` children per generation) with 8 mutations and layer-wise crossover. The `origin` label is in `leaderboard.json` and `report.md`; the `module_zoo` block in `leaderboard.json` records the generations.
- The exported package also has a `zoo/` directory when the architecture comes from the zoo; it still runs standalone.
- `scripts/verify_zoo.py`: compares 14 ported blocks against torchvision's original blocks (parameter counts and shapes): 14/14 match. The numbers are pinned in tests.
- `scripts/bench_zoo.py`: compares the top-1 of the old families with the zoo + evolution at the same budget.
- New skill `module-zoo`.

### Changed
- The TT/TR/low-rank layers of `library.py` now come from `dlnet/zoo/ops_vec.py` (a single copy).
- The old families (`library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py`) still run in parallel with the zoo.

### Fixed
- The MobileNetV3 block was found wrong when compared with torchvision (SE must be placed on the expanded channels): fixed before release.

### Known limitations
- **There is no evidence yet that the zoo finds architectures that generalize better than the old families.** Measured on 12 pairs (6 small or synthetic datasets, 2 seeds, 100 s): the zoo's validation top-1 is higher in 8/12, but test is higher in only 4/12 and worse in 7/12; most of the validation advantage is selection bias. The zoo's winners often come from mutation or randomness (10/12), meaning the search does create newly structured candidates that get chosen. Details in `agent.md` §13.6.
- Every zoo candidate goes through the same time budget, so adding more candidates makes the early rungs shorter for each candidate.
- Mamba is a sequentially scanned version (maximum length 256), not yet compared with `mamba_ssm`. Blocks from papers are not yet compared with the authors' code. No `graph`/`ids` types, pretrained weights, autoencoder/GAN yet (they need a different training loop).
- The cost model still only counts parameters (no FLOPs/VRAM yet).

## [0.9.0] - 2026-11-10

Milestone M10 (see `agent.md` §8, §13.5, §14.4): a block library from four GitHub repos, image classification and segmentation plugins.

### Added
- `dlnet/blocks.py`: a shared block library (torch only): backbones (`lenet`, `allconv`, `vgg`, `resnet`, `densenet`, `mobilenetv2`), attention (`se`, `self_attention_2d`), decoders (`fcn`, `unet`, `deconv`), `MixtureOfExperts` (soft, top-k, product), `LatentFactor`, `SecondOrderInteraction`, `pairwise_log_loss`, `NeuralTree`/`SumTrunk`/`MeanPooling`. Each block records its source; list with `python -m dlnet blocks`. It is copied into the exported package (`blocks.py`).
- `THIRD_PARTY.md`: the repo, commit, license, and the used/unused parts of rasbt/deeplearning-models (MIT), prescient-design/cortex (Apache-2.0), ylongqi/openrec (Apache-2.0), yamsgithub/modular_deep_learning (no license, so only the method is reimplemented, with no code copied).
- Plugin `image_segmentation` (a `.npz` with `X` and mask `y`): families `fcn`, `unet`, `deconvnet` with encoders `vgg`/`resnet`/`densenet`/`mobilenetv2` and an optional attention; split by image; metric mIoU; a 5×5 pixel baseline.
- Plugin `image_classification` (renamed from `image`, the old name still works) also has the families `lenet`, `allconv`, `vgg`, `densenet`, `mobilenetv2`.
- Tabular data also has the families `moe_mlp` (mixture of experts) and `fm_mlp` (second-order interactions like a factorisation machine). `design` generates candidates from 8 families.

### Changed
- The router no longer returns a score of 0.3 for the image/sequence plugin when the shape does not match; if ambiguous, use `--plugin`.

### Known limitations
- No block is a verified reproduction of the original model; there are no pretrained weights.
- Measured: on digits (small real data) top-1 beats the baseline; segmentation was only measured on very easy synthetic data and does **not** beat the 5×5 pixel baseline significantly. No augmentation, Dice/focal loss, or large images yet.
- `NeuralTree`, `SumTrunk`, `MeanPooling`, `LatentFactor`, `pairwise_log_loss` have tests but no plugin uses them yet (there is no multi-input or recommendation problem yet).

## [0.8.0] - 2026-11-10

Milestone M9 (see `agent.md` §8, §14.3): image and time series plugins and a meta-learning recommender.

### Added
- Plugin `image`: `dlnet design --data images.npz` with `X` shaped (N, H, W) or (N, H, W, C) and `y`. Model families: `cnn`, `resnet`, `vit`.
- Plugin `timeseries`: `dlnet design --data series.npz` with `X` shaped (N, T) or (N, T, C) and `y`. Model families: `tcn`, `gru`, `ts_transformer`.
- Both support classification and regression (`--task`), other array names (`--x-key`, `--y-key`), and export a standalone `top<i>_*/` package like the other plugins. The router recognizes the data type by the number of dimensions of `X`.
- `--meta-store file.jsonl`: a meta-learning recommender. Each run is written to the store; earlier runs on similar datasets vote on the order of model families (recorded in `leaderboard.json`, key `meta_recommendation`). It only orders, and drops no family.
- `scripts/bench_meta.py`: measures the recommender by leave-one-dataset-out on 12 tabular datasets.
- New skills: `deep-unfolding`, `meta-recommender`.

### Known limitations
- The recommender **does not yet meet** M9's criterion: the best family is in the top-3 suggestions on 7/12 datasets (58%; random 51%; target ≥80%). A store of 12 datasets is too small and the labels come from the first 4 epochs so they are noisy.
- The image and time series plugins have only run on small synthetic data; there are no numbers on real data. The model families were written from memory, not compared with the authors' code. No Mamba/SSM and ConvNeXt for images yet. No augmentation.
- An `(N, S, S)` array is interpreted as square grayscale images; a time series with T = C needs `--plugin timeseries`.

## [0.7.0] - 2026-11-10

Milestone M8 (see `agent.md` §5, §8): deep unfolding for inverse problems with a forward model.

### Added
- The new command `dlnet unfold --data problem.npz [--layers 4,8,16] [--epochs 100] [--seeds 3] [--shared]`: for a problem `y = A x + noise` (a `.npz` file holding `A`, `Y`, `X`), trains an unfolding LISTA network for each depth K, compares it with ISTA and FISTA run for exactly K iterations (λ tuned on validation), and writes `leaderboard.md` / `leaderboard.json` and a package `top<i>_lista_K<k>/` (`model.py`, `weights.pt`, `train.py`, `config.yaml`, tests).
- `dlnet/unfold.py`: `ista`, `fista`, `LISTA` (the weight-coupled form of Chen et al. 2018), `nmse_db`, `tune_lambda`. An untrained network is exactly K ISTA iterations.
- `scripts/bench_unfold.py`: generates a synthetic sparse recovery problem and runs the comparison.

### Known limitations
- Measured on one synthetic problem (m=64, n=128, SNR 30 dB): LISTA beats the best classical solver by 3.3–6.3 dB at the same K = 4, 8, 16; the advantage shrinks as K grows. Not yet measured on real data and not yet compared with a solver run to convergence.
- Only an explicit matrix `A` and a sparse solution are supported. No ADMM/AMP, support selection, or the paper's layer-wise training schedule yet.

## [0.6.0] - 2026-11-10

Milestone M7 (see `agent.md` §4, §8): tensor modules and compression measurements.

### Added
- The model family `tr_resmlp` for tabular data: a ResMLP whose hidden layers are Tensor-Ring (`TRLinear`). `design` now generates candidates from 6 families.
- `dlnet/tensor_lora.py`: `TensorLoRALinear` (a frozen linear layer plus a trainable delta, formats `lora`, `tt`, `tr`, `kronecker`), `apply_tensor_lora` / `merge_tensor_lora` for whole models, `tt_svd` to decompose existing weights. The delta is 0 at initialization.
- `dlnet/tensor.py`: truncated HOSVD (`hosvd`, `tucker_to_tensor`), `multilinear_rank`, error bounds and `compress_report` for data tensors.
- `scripts/bench_tensor.py`: measures parameter compression, Tensor-LoRA and HOSVD on scikit-learn's digits data.

### Known limitations
- Measured on digits (3 seeds): the TT/TR layers cut 81–89% of the parameters, with accuracy changing within the seed noise (≤0.4 points). Low-rank usually gives equivalent results; there is no evidence yet that TT/TR is better.
- Tensor-LoRA is a library module, not yet used by `dlnet design` (there is no pretrained backbone yet). In a small measurement, the adapter is 9–30 points worse than full fine-tuning, and pretraining is no better than training from scratch.
- HOSVD is not yet used as HSI preprocessing (the spatial factors need all pixels including test).

## [0.5.0] - 2026-11-10

Milestone M6 (see `agent.md` §8, §16.4): intrinsic dimension estimation with stability measurement.

### Added
- `profile.json` has an `intrinsic_dim_estimators` block: two estimators (TwoNN and Levina–Bickel's MLE) run on 5 subsamples, with mean ± std, the gap between the two estimators and a `stable` flag. Available for both the tabular and HSI plugins.
- `profile.json` has a `capacity_hint` (a suggested minimum width, scaling exponent ≈ 4/d). Information only; it drops no candidates.
- The HSI plugin records `multilinear_rank_levels`: the Tucker rank at energy levels 0.90 / 0.95 / 0.99.
- `scripts/bench_estimators.py`: measures the estimators on 5 datasets with known dimension and 5 real scikit-learn datasets.

### Known limitations
- The estimates are stable across subsamples but biased low at high dimension (d=20 gives 13–16 with 1000 points). On real data the two estimators differ by 21–34%.
- The two estimators were written from memory, not compared with the original papers. `capacity_hint` has not been verified to predict the best width correctly.

## [0.4.0] - 2026-11-10

Milestone M5 (see `agent.md` §8, §16.3): zero-cost proxies with measured correlation, a cache for resuming, a time-saving measurement.

### Added
- `dlnet/proxies.py`: zero-cost proxies NASWOT (following the official code), SynFlow, grad_norm and a parameter-count baseline, with tests against analytic answers. Every `design` run measures the Spearman rank correlation of each proxy with the real validation score after rung 1 and records it in `leaderboard.json` (`zero_cost_proxies`) and `leaderboard.md`. The proxies are **not** used to drop candidates. Turn off with `--no-proxies`.
- A cache for resuming: training runs finished in the multi-seed phase and the hyperparameter verification step are saved in `<out>/.dlnet_cache.json`; re-running the exact same command reuses the results instead of training again. Turn off with `--no-cache`.
- `scripts/bench_search.py`: measures the time of successive halving versus fully training every candidate, and the correlation of the proxies with full-training results.

### Changed
- `--out` pointing at an unfamiliar directory is now rejected right at the start, not after the budget has been used up.

### Known limitations
- Measured on synthetic data (2 seeds each, 16 epochs): successive halving cuts 50–70% of the time; it picks the right top-1 of full training on tabular data (2/2) but not on HSI (0/2, top-1's validation score is 0.6–2.5 points lower, the same order as the noise of a 160-sample validation set). Not yet measured on real data.
- No proxy is consistently better than parameter counting (|Spearman| ≤ 0.6, SynFlow even correlates negatively on tabular data), so proxies are not yet used to drop candidates. NASWOT cannot be computed for networks without ReLU (every tabular family).
- The cache does not yet include successive halving: re-running still repeats this phase. No FLOPs/VRAM cost model yet.

## [0.3.0] - 2026-11-10

Milestone M4 (see `agent.md` §8, §13): an expanded library and automatic model composition by a typed grammar.

### Added
- HSI: a typed block registry (`hsi_lib.BLOCKS`, `@register`): spectral encoding (`cnn1d`, `transformer`), spatial (`conv`, `res`, `dwsep`, `convnext`, `tucker`), joint (`conv3d`, `ssrn`), fusion (`concat`, `gated`). Each block infers its output feature count by itself without creating a model.
- Grammar `Model := (Spectral ∥ Spatial | Spectral | Spatial | Joint) → Fusion → Head`: `plan_composed` drops wrongly composed configurations before the model is created; the `composed` family samples from the grammar.
- Five new preset families that are registry configurations: `resnet2d`, `dwsep2d`, `convnext2d`, `spec_transformer`, `ssrn`. In total HSI has 11 families.

### Changed
- Search walks candidates interleaved by family (round-robin). Previously, when the budget ran out in the middle of the first rung, the families at the back were never trained.

### Known limitations
- The blocks `res`, `convnext`, `ssrn`, `transformer` were rewritten from memory, not compared with the authors' code and have not reproduced the numbers in the papers; they are not official reproductions.
- No Mamba/SSM, ViT/Swin, cross-attention blocks yet. The new registry exists only in the HSI plugin.

## [0.2.0] - 2026-11-10

Milestones M2 and M3 (see `agent.md` §8): stable ranking across several data splits, every number with ± std.

### Added
- Ranking across several data splits: `--cv-splits K` trains the finalists on K different splits (split seed = `--seed` + i, preprocessing refit on the train part of each split). HSI splits by block with a default of K = 3; the others default to 1. The standard deviation and the "not yet distinguishable" group now include the noise from how the data is split. The reference baselines are averaged over the same splits.
- The leaderboard and `report.md` record the number of runs, the number of splits and the ± std of the test score.
- Hyperparameters accompany each baseline: `dlnet/hparams.py` estimates lr (LR range test, Smith), batch size (gradient noise scale, McCandlish) and weight decay (normalized, AdamW), verified by retraining and accepted only when clearly better. The `hyperparameters` block is in `config.yaml`, `leaderboard.json`, `report.md`; `leaderboard.md` adds lr, wd, batch columns. The last 20% of `--budget` is reserved for this step.
- `ref/optimazeDL/`: 22 papers on estimating network quality and hyperparameters (SNIP, GraSP, ZiCo, Zen-NAS, TE-NAS, GradSign, WeightWatcher, Hyperband, BOHB, ASHA, Optuna, PBT, ...) with official code pinned to a commit; the rule in `agent.md` §16 and the skill `implement-standard-algorithm`: you must consult and implement following the standard algorithm.
- A reproducible Python environment: `scripts/setup_env.sh` (Linux/macOS) and `scripts/setup_env.ps1` (Windows) create `.venv`, install torch CPU (falling back to PyPI if the index is blocked) together with DLNet and dev tools, then self-check; `.python-version` (3.12) and `requirements.txt`/`requirements-dev.txt` pin the verified versions, so that after a pull all that is needed is `python -m venv .venv`, activate, `pip install -r requirements.txt`. The venv is not committed because it exceeds GitHub's 100 MB/file limit and cannot be carried to another machine.
- The command `dlnet selfcheck` (proves the installation works, ~20 seconds) and `dlnet --version`.
- CI: the `env-setup` job runs the installation procedure like a user (script, activating `.venv`, `dlnet selfcheck`) on Ubuntu, macOS and Windows.
- A test blocks committing a venv or files larger than 50 MB by mistake.

### Fixed
- The seed now also determines weight initialization (previously the model was created before `torch.manual_seed`, so the same seed still gave different weights between runs).

### Known limitations
- Splitting by block still drops many pixels at block edges and can leave classes missing in train or test; multiple splits only expose this noise in the ± std, they do not make it disappear.
- The exported package trains on the first split (`split_seed`); the other splits are only used for ranking.
- Hyperparameter estimation has not shown a benefit on real data: in a trial run, every suggestion lost to the values already found and was dropped.

## [0.1.0] - 2026-11-10

First version: a prototype running from data to Top-K PyTorch baselines for tabular data and hyperspectral images (HSI).

### Added
- The command `python -m dlnet design --data <file> --budget 5m --topk 3 --out dlnet_out`: profile the data, generate candidates, search (successive halving, multiple seeds), diverse ranking and export of Top-K baseline packages (`model.py`, `train.py`, `config.yaml`, `tests/`, `report.md`) together with `leaderboard.md/json`.
- A plugin architecture by data type (`DomainPlugin`) with an auto-recognizing router: the `tabular` plugin (MLP, ResMLP, Tensor-Train ResMLP, low-rank MLP, FT-Transformer) and the `hsi` plugin (CNN 1D/2D/3D, Tucker-2 CNN, HybridSN-style).
- HSI: reads `.mat/.npz/.npy`, `pixel` and `block` splits (preventing patch leakage), a PCA stem fit on train, multilinear rank estimation (HOSVD), SVM/RF baselines with spectral and spectral-plus-spatial features.
- Estimates from data: intrinsic dimension (TwoNN), scaling exponent α≈4/d, PCA energy.
- A conservative acceptance rule: top1 only "wins" when it beats the baseline on validation (by more than noise) and beats every baseline on test.
- `agent.md` (architecture, roadmap, evaluation protocol, Git and CI/CD workflow), `skills/` (9 distilled procedures) and the rule to pick a skill before working, `ref/` (39 papers).
- CI/CD: `ci.yml` (lint, test py3.10–3.12, regression, e2e), `promote.yml` (when CI is green, automatically promotes `dev` to `main`), `release.yml` (tag and GitHub Release by version).
- A test suite: unit, regression (locking the bugs found during the audit) and e2e (the real CLI, then running the exported package).

### Fixed
- Running out of the time budget before the first rung no longer crashes the search; a candidate left behind when time ran out is no longer ranked alongside candidates trained for more epochs.
- `--out` no longer deletes the whole directory: it only replaces DLNet's old output and rejects unfamiliar directories.
- Missing-value filling uses the median of the train set (previously it used all the data, leaking test); rows missing a label are dropped.
- Data that is too small, an empty split or no candidates at all give a clear error message instead of a confusing error; a class with 3 or more samples is always present in every split.

### Known limitations
- Ranking when splitting by block is still noisy (validation has only a few blocks); there is no block-wise cross-validation yet.
- The time budget is only checked between candidates, so it can be exceeded.
- No zero-cost proxy, FLOPs/VRAM cost model, Tensor-LoRA, deep unfolding yet; no image and timeseries plugins yet.
- The results on Indian Pines and Pavia University are one short run on CPU: with splitting by block, the deep networks do not yet clearly beat the classical baselines.

[Unreleased]: https://github.com/Duy-Huan/DLNet/compare/v2.2.0...HEAD
[2.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.2.0
[2.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.1.0
[2.0.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v2.0.0
[1.9.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.9.0
[1.8.2]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.2
[1.8.1]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.1
[1.8.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.8.0
[1.7.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.7.0
[1.6.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.6.0
[1.5.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.5.0
[1.4.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.4.0
[1.3.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.3.0
[1.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.2.0
[1.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.1.0
[1.0.2]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.2
[1.0.1]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.1
[1.0.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v1.0.0
[0.24.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.24.0
[0.23.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.23.0
[0.22.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.22.0
[0.21.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.21.0
[0.20.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.20.0
[0.19.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.19.0
[0.18.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.18.0
[0.17.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.17.0
[0.16.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.16.0
[0.15.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.15.0
[0.14.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.14.0
[0.13.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.13.0
[0.12.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.12.0
[0.11.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.11.0
[0.10.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.10.0
[0.9.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.9.0
[0.8.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.8.0
[0.7.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.7.0
[0.6.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.6.0
[0.5.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.5.0
[0.4.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.4.0
[0.3.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.3.0
[0.2.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.2.0
[0.1.0]: https://github.com/Duy-Huan/DLNet/releases/tag/v0.1.0
