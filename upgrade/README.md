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

## Status

| Version | Title | Status | Branch | Depends on |
|---|---|---|---|---|
| [v2.5.0](v2.5.0.md) | `dlnet update` and `dlnet uninstall` | done | feat-update-uninstall | none |
| [v2.6.0](v2.6.0.md) | HSI super-resolution lines: transformer, tensor, hybrid, fusion | proposed | - | v2.5.0 |
| [v2.7.0](v2.7.0.md) | Dataset exploration led by an AI agent (HSI-SR first) | proposed | - | v2.6.0 |
| [v2.8.0](v2.8.0.md) | More domain plugins: DLNet as a general tool | proposed | - | v2.5.0 |
| [v2.9.0](v2.9.0.md) | Dev, test and QA process hardening | proposed | - | v2.5.0 |
| [v2.10.0](v2.10.0.md) | Module library expansion: the source of design breakthroughs | proposed | - | v2.5.0 |
| [v3.0.0](v3.0.0.md) | Verifier and diagnostics | proposed | - | v2.5.0 |
| [v3.1.0](v3.1.0.md) | Agent adapters, config and doctor | proposed | - | v3.0.0 |
| [v3.2.0](v3.2.0.md) | MAP-Elites archive and memory | proposed | - | v3.0.0 |
| [v3.3.0](v3.3.0.md) | Explore and evolve loop | proposed | - | v3.1.0, v3.2.0 |
| [v3.4.0](v3.4.0.md) | MCP tools and Podman GPU runner | proposed | - | v3.3.0 |
| [v3.5.0](v3.5.0.md) | Paper export bridge and dashboard lineage | proposed | - | v3.2.0 |
