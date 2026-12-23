# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

DLNet takes a dataset (tabular, image, time series, HSI, arrays...) and returns a ranked Top-K of standalone PyTorch baselines (`model.py`, `config.yaml`, `train.py`, `report.md`, tests) plus a leaderboard. Pure-Python package, `dlnet` CLI, a dashboard (`dlnet ui`) and an MCP server (`dlnet serve`). Version source of truth: `pyproject.toml`.

`agent.md` is the design document **and the rulebook** (§10 conventions, §11 git/CI/release, §15 skills, §16 standard algorithms, §17 docs rules, §18 roadmap). It is long: read the section you need, not the whole file. `skills/README.md` lists task playbooks; per `agent.md` §15, pick the matching `skills/<name>/SKILL.md` before starting work.

## Project rules (from `agent.md`, enforced by CI)

- **Language: English everywhere** (code, comments, docs, commit messages, CHANGELOG, tests, UI strings). The dashboard is English only: the single string table is `dlnet/ui/i18n/en.json`. `tests/test_english_only.py` fails if any tracked text file (outside `ref/`, `papers/`, `examples/`) contains Vietnamese diacritics.
- **Develop in containers with Podman** (not a host venv, not Docker). See "Podman workflow" below.
- **Work flow (Orca):** every upgrade feature gets its own child worktree and its own agent, created from the integration worktree with `orca worktree create --name <feature> --parent-worktree active --agent claude --prompt "<brief>" --json` (never plain `git worktree`, never a shared checkout; one feature per worktree, no two agents in one worktree). The child works on its branch, runs the gates in Podman (`python scripts/ci_local.py --podman`), commits, then reports `merge_ready` to the parent with `orca orchestration send --type merge_ready`. The parent merges child branches into `dev` (resolving conflicts; docs/CHANGELOG/`doc/` updates belong to the feature's own commit), deletes the merged worktree, then tells the agent that owns `main` to run the GitHub release (the main agent runs `promote.yml` by hand with `workflow_dispatch`: it runs CI, opens and merges `dev -> main`, then calls `release.yml`, which tags and publishes; a push to `dev` only runs CI). Never push to `main`. Tags `vX.Y.Z` are created only by `release.yml`; never create, move or re-push one. In-process helper subagents (the Agent tool) are for read-only research only, not for changing the repo.
- **Merge rule:** a branch reports `merge_ready` only when both `python scripts/ci_local.py --podman --full` and `python scripts/ci_local.py --podman --coverage` are green (`--coverage` is the CI `coverage` job: whole suite under coverage, combine, report with the 100% floor). Never start a second container on the same worktree while a gate runs (`ci_local.py --podman` refuses it and names the container; it also stops its container on Ctrl-C/SIGTERM; after a SIGKILL run the `podman rm -f <name>` it prints).
- Every user-visible change adds a line under `## [Unreleased]` in `CHANGELOG.md` in the same commit, and updates `README.md` plus at least one hand-written page in `doc/` (`user-guide.md`, `architecture.md`, `algorithms.md`). `doc/cli.md` and `doc/zoo.md` are generated: run `python scripts/gen_docs.py`, never edit by hand. `python scripts/release.py docs` and `tests/test_docs.py` check this.
- **Test first, then code** (`skills/test-first`): write the failing test before the production code, for features, fixes and refactors alike; then prove coverage of the change (lines and branches at the 100% floor).
- Tests never reach a real `podman`, `docker`, `dnf`, `gh`, `claude`, `codex` or `agy`: a guard in `tests/conftest.py` makes them "not installed"; use the `fake_bins` fixture (scripted answers, recorded calls) or `fake_http` (local scripted HTTP service), see `tests/fakes.py`.
- Every bug fix needs a regression test in `tests/test_regression.py` (red before, green after; marker `regression`).
- Coverage floor is **100%** of lines and branches (`branch = true` in `pyproject.toml`; a partly taken `if` or loop counts as a miss). A line or branch only a CUDA GPU or Windows can run is marked `# pragma: no cover - <reason>`.
- Quality estimators and hyperparameter logic must follow the official paper/code in `ref/` (`agent.md` §16); do not invent formulas. Every new zoo module needs shape + forward/backward tests and a docstring naming the paper axis it implements.
- Never commit `.venv`, raw data, keys. Add dependencies in `pyproject.toml` extras (`design`/`dev`) and `requirements*.txt`, not in scripts only.
- Types: `mypy` passes (config and the list of still-exempt modules in `pyproject.toml`, baseline in `qa/reports/2.5.0/mypy-baseline.md`); new code in a listed module should not add errors, and a fixed module is removed from the list. `shellcheck` covers the shell scripts of `packaging/` and `scripts/`.
- Release notes: every version has `docs/releases/v<version>.md` (`release.py bump` writes the skeleton; `release.py check` rejects TODOs).
- Release = one commit `release: vX.Y.Z`, made with `python scripts/release.py bump X.Y.Z`; verify with `python scripts/release.py check`. Details: `agent.md` §11.2, `skills/release`.
- Honest-evaluation rules (no leakage, verdict with noise thresholds, same-epoch ranking) are in `skills/evaluate-honestly`; read it before touching `core.py`, `objectives.py`, `export.py` verdict logic or any split code.

## Commands

Python 3.12 (`.python-version`); package supports >=3.10. Inside the dev container:

Run everything in the Podman dev image (`Containerfile.dev`; the worktree is bind-mounted at `/src`):

```bash
python scripts/ci_local.py --podman           # builds dlnet-dev and runs the default gates in it (add --quick or --full)
podman build -t dlnet-dev -f Containerfile.dev .
# a worktree's .git points outside the checkout: also mount the common git dir (parent of .git/worktrees)
podman run --rm -it -v .:/src:Z -v "$GITCOMMON:$GITCOMMON:Z" dlnet-dev bash
```

Inside that shell (or with a host venv + `pip install -r requirements-dev.txt`):

```bash
python scripts/ci_local.py --quick           # seconds: ruff check, ruff format --check, mypy, shellcheck, release/docs checks, hygiene tests
python scripts/ci_local.py                   # default: quick + regression suite (~3 min), run before every push
python scripts/ci_local.py --full            # all CI gates on Linux incl. e2e (10+ min)
python scripts/ci_local.py --coverage        # the CI coverage job: unit + regression + e2e under coverage, floor 100%
python scripts/ci_local.py --install         # git pre-push hook running the gates
python -m pytest -q -m "not e2e"             # unit + regression
python -m pytest -q -m regression            # regression only
python -m pytest -q -m e2e                   # real CLI -> exported package -> its own pytest/train.py (slow)
python -m pytest tests/test_ui.py::test_name # single test
python -m ruff check . && python -m ruff format .   # line length 100; ref/ and examples outputs are excluded
python scripts/release.py check              # version/CHANGELOG/doc consistency
python scripts/gen_docs.py                   # regenerate doc/cli.md and doc/zoo.md
```

CI skips are failures (`test (py3.10-3.12)` fails if any test is skipped). Benchmarks and verification scripts live in `scripts/bench_*.py` and `scripts/verify_*.py`.

## Podman workflow

The repo ships `Containerfile` (the product image: python:3.12-slim, torch CPU, `dlnet` entrypoint), `Containerfile.dev` (dev/test image, no source baked in), `compose.yaml` and Quadlet units in `packaging/container/`. `scripts/test_container.py` (CI job `container`) builds and exercises the product image with Podman.

```bash
podman build -t dlnet -f Containerfile .
podman run --rm -v ./work:/workspace:Z dlnet design --data data.csv --target y --budget 10m --out runs/a
podman compose up -d                          # dashboard :8780 + MCP :8781, loopback only
python scripts/test_container.py --engine podman
```

Use `:Z` on volumes (SELinux); rootless Podman maps container root to the host user.

## Architecture (big picture)

Pipeline (`agent.md` §3): domain plugin picks loader/split/metric -> profile + estimators -> candidate generation (presets + grammar over the module zoo) -> staged search/ranking (zero-cost proxies -> successive halving/Hyperband/evolution -> multi-seed) -> compile `ArchSpec` to `nn.Module` -> export Top-K packages + `leaderboard.{md,json}`, `profile.json`, `reference/`.

- `dlnet/core.py` is the orchestrator (`design`); `search.py`, `proxies.py`, `seeds.py` (seed selection, TSE ranking), `hparams.py`, `objectives.py`, `surrogate.py` (ZAP zero-shot), `meta.py` + `data/meta_image.jsonl` (meta-recommender), `advisor.py` (AI advisor), `datacard.py`, `profile.py`, `stats.py` implement stages. `export.py` writes the packages and the verdict; `inference.py`/`generate.py` are templates that end up inside exported packages (keep them self-contained, PyTorch-only).
- `dlnet/plugins/` (`tabular`, `arrays`, `hsi`, `hsi_sr`) are domain plugins; add new data kinds with `skills/add-domain-plugin`. Data loaders: `array_data.py`, `hsi_data.py`, `hsi_sr_data.py`, `gan_data.py`.
- `dlnet/zoo/` is the module zoo: `ops_*.py` register ops (`ops_static.py` = static sub-graphs, `ops_paper.py` = paper primitives), `space.py` is the typed grammar/mutation space, `presets.py` has named published baselines, `cost.py` the cost model, `families.py` the families; `zoo_model.py` compiles specs. Adding ops: `skills/module-zoo`, then regenerate `doc/zoo.md`.
- `dlnet/paper.py` + `dlnet/paper_import/` (cards from papers, `torch.fx` importer; errors in `errors.py`), `skills/find-verify-papers`.
- `dlnet/tensor.py`, `tensor_lora.py` (CP/Tucker/TT), `unfold.py`/`unfold_run.py` (deep unfolding for inverse problems).
- Training Lab (v2.3): `trials.py`/`trials_cli.py` (a trial = `trials/<id>/` with `metrics.jsonl`, resumable `last.pt`), `sweep.py`/`sweep_cli.py`, `report.py`, `envsetup.py`/`env_cli.py` (GPU scan, picks the matching torch build into `/workspace/.env`), `colab*.py` (Google Colab as a remote training backend).
- Interfaces: `cli.py` (`build_parser()` is the single source; `design_run.py` holds the design pipeline; `cli_schema.py` turns the parser into dashboard forms, so every CLI option appears in the UI automatically), `service.py` (shared job/workspace layer), `mcp_server.py`/`mcp_http.py`/`mcp_schema.py` (declarative tool definitions)/`mcp_tools.py` (+ `mcp_tools_files|lab|explore.py`)/`mcp_clients.py` (MCP over HTTP with bearer token) and `mcp_stdio.py`/`mcp_cli.py` (stdio transport, `dlnet mcp register`), `selfmanage*.py` (`dlnet update`/`uninstall`), `ui_server.py` (+ `ui_state|mcp|app|routes.py`) + static `dlnet/ui/` (loopback only; random page token, Host/Origin checks, `X-DLNet-Token`; the MCP token is persisted in the workspace volume, mode 0600). Package data globs for `ui/` are listed in `pyproject.toml`.
- `ref/` holds third-party reference code and papers kept verbatim (excluded from ruff); `THIRD_PARTY.md` records licenses. `examples/` contains real runs whose `output/` and `qc/` are generated, not hand-edited.
- `upgrade/` holds one planned-version file per release after the audit roadmap (`upgrade/README.md` status table, `tests/test_upgrade_docs.py`); `qa/scenarios/` + `qa/run_scenarios.py` are runnable install / MCP / agent scenarios.
- `qa/` + `.claude/agents/dlnet-*-auditor.md` define a 4-agent quality-audit team (reliability R, SOTA C, feasibility F, algorithm A) scored against `qa/CHECKLIST.md`; reports go to `qa/reports/<version>/`; auditors must not edit repo code. Run via `skills/quality-audit`.
