# Upgrade roadmap (`upgrade/`)

One file per planned version, written before the work starts and kept after it ships. The file is the
contract between the integration agent and the feature agent: scope, non-goals, test plan and the
acceptance checklist. `agent.md` section 18 keeps the audit history (P0/P1/P2); this folder holds the
versions that come after it.

## Rules

- File name is `vX.Y.Z.md`; it follows [TEMPLATE.md](TEMPLATE.md) (same headings, same header lines).
- `Status:` is one of `proposed`, `approved`, `in-progress`, `done`, `dropped`. The table below
  must list every file and match its status.
- Every acceptance item names a test or a scenario ID from [`qa/scenarios/`](../qa/scenarios/README.md).
- A `done` version cannot be above the version in `pyproject.toml`.
- English only. Work follows `agent.md` section 11 (one worktree per feature, gates in Podman).
- The folder is excluded from the container build context (`.containerignore`, `.dockerignore`).

Dashboard layout for owner review: [ui-layout-proposal.md](ui-layout-proposal.md).

## Status

| Version | Title | Status | Branch | Depends on | Released in |
|---|---|---|---|---|---|
| [v2.5.0](v2.5.0.md) | `dlnet update` and `dlnet uninstall` | done | feat-update-uninstall | none | 2.5.0 |
| [v2.6.0](v2.6.0.md) | HSI super-resolution module library: transformer, tensor, hybrid tensor + deep learning, fusion | approved | - | v2.5.0 | - |
| [v2.7.0](v2.7.0.md) | Agent chat session in the dashboard and DLNet skills | approved | - | v2.6.0 | - |
| [v2.7.1](v2.7.1.md) | Per-dataset exploration coordinated by an AI agent (HSI super-resolution first) | approved | - | v2.7.0 | - |
| [v2.7.2](v2.7.2.md) | AI-written example notebooks: convert a MATLAB example, design a network, benchmark | done | - | v2.7.0 | 2.9.0 |
| [v2.7.3](v2.7.3.md) | Editor: VS Code Server embedded in the dashboard (notebooks run inside it) | done | - | v2.7.2 | 2.9.0 |
| [v2.7.4](v2.7.4.md) | Projects: repository, GitHub, worktrees and versions | done | - | v2.7.2 | 2.9.0 |
| [v2.7.5](v2.7.5.md) | Toolbox layer: domain function libraries, starting with HSI | done | - | v2.7.0 | 2.9.0 |
| [v2.7.6](v2.7.6.md) | Apps: HSI Viewer, Spectral Labeler and Benchmark Viewer | dropped | - | v2.7.5 | - |
| [v2.7.7](v2.7.7.md) | Studio and Toolbox pages: VS Code full frame, and the MATLAB-style workbench beside it | dropped | - | v2.7.5 | - |
| [v2.7.8](v2.7.8.md) | One capability list for CLI, MCP, dashboard and API, plus the public API facade | approved | - | v2.7.0 | - |
| [v2.7.9](v2.7.9.md) | Package layout: design, data, lab, interfaces as subpackages | approved | - | v2.7.8 | - |
| [v2.7.10](v2.7.10.md) | Toolbox plots: comparison, diagnostics and HSI figures | done | - | v2.7.5, v2.7.8 | 2.9.0 |
| [v2.7.11](v2.7.11.md) | Vendored lib/: projects that run after a clean clone | in-progress | vendor-core | v2.7.2, v2.7.4, v2.7.5 | 2.10.0 (CLI only) |
| [v2.7.12](v2.7.12.md) | Labs: manifest, reproducibility record, cross-branch comparison, report and data pointers | approved | - | v2.7.2, v2.7.4, v2.7.11 | - |
| [v2.7.13](v2.7.13.md) | Projects, second phase: commit graph, pull requests and issues | proposed | - | v2.7.4 | - |
| [v2.7.14](v2.7.14.md) | AI center: the chat opens from any page with the context to help with merges, diffs and code | approved | - | v2.7.0, v2.7.4 | - |
| [v2.7.15](v2.7.15.md) | Chat relay and quota failover: sessions hand work to each other, and a session moves to another provider when its quota runs out | approved | - | v2.7.0 | - |
| [v2.8.0](v2.8.0.md) | More domain plugins: DLNet as a general tool | approved | - | v2.5.0 | - |
| [v2.9.0](v2.9.0.md) | Dev, test and QA process hardening (learned from leafgit's process) | approved | - | v2.5.0 | - |
| [v2.10.0](v2.10.0.md) | Research project: long-running project layout, MLflow tracking, Jupyter launcher, new ports | done | - | v2.7.11 | 2.10.0 |
| [v2.11.0](v2.11.0.md) | Experiment worktrees: one agent per experiment, merge into main only when it passes | done | - | v2.10.0 | 2.11.0 |
| [v2.12.0](v2.12.0.md) | Module library expansion: the source of design breakthroughs | done | - | v2.5.0 | 2.12.0 |
| [v2.13.0](v2.13.0.md) | Diffusion blocks and diffusion restoration for HSI | done | - | v2.12.0 | 2.15.0 |
| [v2.14.0](v2.14.0.md) | Search at library scale: predictor-guided design space exploration | done | - | v2.12.0 | 2.15.0 |
| [v2.15.0](v2.15.0.md) | Design studies: ablation, statistics and design insights | done | - | v2.9.0 | 2.15.0 |
| [v2.16.0](v2.16.0.md) | Novelty check and design cartography | done | - | v2.12.0 | 2.19.0 |
| [v2.17.0](v2.17.0.md) | Reproducible research pack | done | - | v2.15.0 | 2.19.0 |
| [v2.18.0](v2.18.0.md) | Onboarding, doctor and a first successful run | done | - | v2.9.0 | 2.19.0 |
| [v2.19.0](v2.19.0.md) | Own-network benchmark: `dlnet benchmark --model mymodel.py:Net` | done | - | v2.15.0 | 2.19.0 |
| [v2.20.0](v2.20.0.md) | Numbers you can publish: paired verdicts, HSI protocols, many scenes in one table | in-progress | - | v2.19.0 | - |
| [v2.21.0](v2.21.0.md) | Your data as it is: import, more applications, more guidance | in-progress | - | v2.20.0 | - |
| [v2.22.0](v2.22.0.md) | See what you publish: task choice, picture viewer, paper page | in-progress | - | v2.20.0, v2.21.0 | - |
| [v3.0.0](v3.0.0.md) | Verifier and diagnostics | proposed | - | v2.5.0 | - |
| [v3.1.0](v3.1.0.md) | Agent adapters, config and doctor | proposed | - | v3.0.0 | - |
| [v3.2.0](v3.2.0.md) | MAP-Elites archive and memory | proposed | - | v3.0.0 | - |
| [v3.3.0](v3.3.0.md) | Explore and evolve loop | proposed | - | v3.1.0, v3.2.0 | - |
| [v3.4.0](v3.4.0.md) | MCP tools and Podman GPU runner | proposed | - | v3.3.0 | - |
| [v3.5.0](v3.5.0.md) | Paper export bridge and dashboard lineage | proposed | - | v3.2.0 | - |

## Renumbering (2026-12-22)

The owner approved a new order after 2.9.0: research project (v2.10.0), experiment worktrees (v2.11.0), the network library (v2.12.0), diffusion (v2.13.0), design space exploration (v2.14.0). Plans written before that date kept their content and moved:

| Old file | New file | Plan |
|---|---|---|
| v2.10.0 | v2.12.0 | Module library expansion (first phase shipped in 2.6.0-2.7.0; release notes of those versions say "v2.10.0") |
| v2.11.0 | v2.15.0 | Design studies |
| v2.12.0 | v2.16.0 | Novelty check and design cartography |
| v2.13.0 | v2.14.0 | Search at library scale |
| v2.14.0 | v2.17.0 | Reproducible research pack |
| v2.15.0 | v2.18.0 | Onboarding, doctor and a first successful run |

A file name is the plan, "Released in" is the release that shipped it (the v2.7.x plans shipped in 2.9.0). From v2.10.0 on, a plan ships in the release of the same number.

## Execution order and self-review (set 2026-12-15, approved by the integration agent under the owner's standing goal)

Goal: DLNet designs new networks for PhD research, and is genuinely usable.

1. Merge the four refactors and the QA matrix into `dev`; fix BUG-001 (HTTPS in the installed bundle) and BUG-002 (stdio EOF) with regression tests; patch release by the `main` agent.
2. v2.9.0 process hardening: branch-coverage baseline, then the gates, so every later version is built under them.
3. v2.12.0 library (was v2.10.0): catalog and composability gate first, then one track per domain.
4. v2.6.0 HSI-SR lines (the first deep use of the library), v2.8.0 more plugins.
5. v2.7.0 chat session and skills, then v2.7.1 exploration led by an agent, then v3.0.0 verifier, v3.1.0-v3.5.0 agents, archive, explore/evolve, MCP tools.

Self-review rule: after each merged version the integration agent re-reads this table against the product: install and update from the real release, the QA matrix, a real `design` run, and what a PhD user would still be unable to do. Anything missing becomes a new `upgrade/` file; a version that does not change what a user can do is dropped.

Known gap against "designs nobody has made": nothing yet measures novelty. The structural signature of a spec (SHA-1 in `zoo/space.py`) removes duplicates inside a run only. A novelty check against the library, the presets and earlier runs, then against the literature through `dlnet explore` (v3.3.0), must exist before DLNet claims a new design. Until then reports say "not seen in the library", never "new".

## Execution order (set 2026-12-22, approved by the owner)

1. Release 2.9.0, install it in the `ai-agents` Toolbx with `dlnet update`, run the QA matrix there.
2. v2.10.0: `vendor-core` and `projects-ui-2` merge first; then `ports-8780`, `project-template`, `mlflow-track` (at most three packages in parallel), then `example-jupyter` and the QA extension (`ci_local.py --coverage`, journeys J1-J9, stress tier S1-S8).
3. v2.11.0: `exp-worktree`, then `exp-merge-gate`, then `exp-ui-mcp`.
4. v2.12.0 second phase (`toolbox-nn`, `lib-audit`, `hsi-modules`), v2.13.0 diffusion, v2.14.0 predictor-guided search.

Each release goes through the QA process before it is called stable for PhD work: install or `dlnet update` in the Toolbx, QA matrix and stress tier on the installed product, report in `qa/reports/<version>/summary.md`.
