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

| Version | Title | Status | Branch | Depends on |
|---|---|---|---|---|
| [v2.5.0](v2.5.0.md) | `dlnet update` and `dlnet uninstall` | done | feat-update-uninstall | none |
| [v2.6.0](v2.6.0.md) | HSI super-resolution lines: transformer, tensor, hybrid, fusion | approved | - | v2.5.0 |
| [v2.7.0](v2.7.0.md) | Agent chat session in the dashboard and DLNet skills | approved | - | v2.6.0 |
| [v2.7.1](v2.7.1.md) | Dataset exploration led by an AI agent (HSI-SR first) | approved | - | v2.7.0 |
| [v2.7.2](v2.7.2.md) | MATLAB-style example notebooks: design a network, load it as a baseline, benchmark | approved | - | v2.7.0 |
| [v2.7.3](v2.7.3.md) | Editor: VS Code Server embedded in the dashboard (notebooks run inside it) | approved | - | v2.7.2 |
| [v2.7.4](v2.7.4.md) | Projects: repository, GitHub, worktrees and versions | approved | - | v2.7.2 |
| [v2.7.5](v2.7.5.md) | Toolbox layer: domain function libraries, starting with HSI | approved | - | v2.7.0 |
| [v2.7.6](v2.7.6.md) | Apps: HSI Viewer, Spectral Labeler and Benchmark Viewer | dropped | - | v2.7.5 |
| [v2.7.7](v2.7.7.md) | Studio: one workbench for editor, console, variables, apps, git and chat | dropped | - | v2.7.6 |
| [v2.7.8](v2.7.8.md) | One capability list for CLI, MCP, dashboard and API, plus the public API facade | approved | - | v2.7.0 |
| [v2.7.9](v2.7.9.md) | Package layout: design, data, lab, interfaces as subpackages | approved | - | v2.7.8 |
| [v2.7.10](v2.7.10.md) | Toolbox plots: comparison, diagnostics and HSI figures | approved | - | v2.7.5, v2.7.8 |
| [v2.7.11](v2.7.11.md) | Vendored lib/: projects that run after a clean clone | approved | - | v2.7.2, v2.7.4, v2.7.5 |
| [v2.7.12](v2.7.12.md) | Labs: manifest, reproducibility record, cross-branch comparison, report and data pointers | approved | - | v2.7.2, v2.7.4, v2.7.11 |
| [v2.7.13](v2.7.13.md) | Projects, second phase: commit graph, pull requests and issues | proposed | - | v2.7.4 |
| [v2.7.14](v2.7.14.md) | AI center: the chat opens from any page with the context to help with merges, diffs and code | approved | - | v2.7.0, v2.7.4 |
| [v2.7.15](v2.7.15.md) | Chat relay and quota failover: sessions hand work to each other, and a session moves to another provider when its quota runs out | approved | - | v2.7.0 |
| [v2.8.0](v2.8.0.md) | More domain plugins: DLNet as a general tool | approved | - | v2.5.0 |
| [v2.9.0](v2.9.0.md) | Dev, test and QA process hardening | approved | - | v2.5.0 |
| [v2.10.0](v2.10.0.md) | Module library expansion: the source of design breakthroughs | approved | - | v2.5.0 |
| [v2.11.0](v2.11.0.md) | Design studies: ablation, statistics and design insights | approved | - | v2.9.0 |
| [v2.12.0](v2.12.0.md) | Novelty check and design cartography | approved | - | v2.10.0 |
| [v2.13.0](v2.13.0.md) | Search at library scale | approved | - | v2.10.0 |
| [v2.14.0](v2.14.0.md) | Reproducible research pack | approved | - | v2.11.0 |
| [v2.15.0](v2.15.0.md) | Onboarding, doctor and a first successful run | approved | - | v2.9.0 |
| [v3.0.0](v3.0.0.md) | Verifier and diagnostics | proposed | - | v2.5.0 |
| [v3.1.0](v3.1.0.md) | Agent adapters, config and doctor | proposed | - | v3.0.0 |
| [v3.2.0](v3.2.0.md) | MAP-Elites archive and memory | proposed | - | v3.0.0 |
| [v3.3.0](v3.3.0.md) | Explore and evolve loop | proposed | - | v3.1.0, v3.2.0 |
| [v3.4.0](v3.4.0.md) | MCP tools and Podman GPU runner | proposed | - | v3.3.0 |
| [v3.5.0](v3.5.0.md) | Paper export bridge and dashboard lineage | proposed | - | v3.2.0 |

## Execution order and self-review (set 2026-12-15, approved by the integration agent under the owner's standing goal)

Goal: DLNet designs new networks for PhD research, and is genuinely usable.

1. Merge the four refactors and the QA matrix into `dev`; fix BUG-001 (HTTPS in the installed bundle) and BUG-002 (stdio EOF) with regression tests; patch release by the `main` agent.
2. v2.9.0 process hardening: branch-coverage baseline, then the gates, so every later version is built under them.
3. v2.10.0 library: catalog and composability gate first, then one track per domain.
4. v2.6.0 HSI-SR lines (the first deep use of the library), v2.8.0 more plugins.
5. v2.7.0 chat session and skills, then v2.7.1 exploration led by an agent, then v3.0.0 verifier, v3.1.0-v3.5.0 agents, archive, explore/evolve, MCP tools.

Self-review rule: after each merged version the integration agent re-reads this table against the product: install and update from the real release, the QA matrix, a real `design` run, and what a PhD user would still be unable to do. Anything missing becomes a new `upgrade/` file; a version that does not change what a user can do is dropped.

Known gap against "designs nobody has made": nothing yet measures novelty. The structural signature of a spec (SHA-1 in `zoo/space.py`) removes duplicates inside a run only. A novelty check against the library, the presets and earlier runs, then against the literature through `dlnet explore` (v3.3.0), must exist before DLNet claims a new design. Until then reports say "not seen in the library", never "new".
