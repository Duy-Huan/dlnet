# QA summary - DLNet 2.10.1

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.10.1 (tag on main 9c471e8, PR #93). Assets: Windows x64 setup.exe, Linux x64 .rpm and .deb, SHA256SUMS, wheel, sdist, npm package; npm `@winxkin/dlnet@2.10.1` was checked on the registry.

**Verdict: usable on the CPU and on the owner's GPU, not labelled stable.** Nothing failed in the product. The 2 h design row (S8) did not run because of a bug in the row itself, and 2.11.0 was released on the same day, so S8 runs on 2.11.0 instead.

## Installed in the owner's Toolbx (`ai-agents`, Fedora 45, RTX 3060)

- `dlnet update --yes` from 2.10.0, `dlnet env setup` (3.5 min), `dlnet doctor`: all good.
- `dlnet design` on Indian Pines on the GPU (4 min budget): finished, the exported package passes its own test; verdict `beats_reference=False`.

## QA matrix on the installed product (clean Fedora 45 container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| fresh install ([matrix-2026-12-24-container.md](matrix-2026-12-24-container.md)) | 501 | 0 | 14 | 46 | 2 |
| 2.10.0 -> `dlnet update` -> 2.10.1 ([matrix-2026-12-24-upgrade-from-2.10.0.md](matrix-2026-12-24-upgrade-from-2.10.0.md)) | 5 | 0 | 0 | 0 | 0 |

The 14 skipped rows: 6 need the notebook extras (nbclient, nbformat), 3 need a VS Code server in the clean image, 5 are the upgrade rows of the second run. The 2 pending rows are the Chat dock, which has no message composer yet. The 77 failures of 2.10.0 are gone.

## Stress rows ([stress.md](stress.md))

| Row | Result |
|---|---|
| S1 8 designs + 8 trials in parallel | PASS (no lost job; this row had a harness bug on 2.10.0) |
| S2 dashboard with 3 polling tabs for 2 h | PASS |
| S3 200 concurrent MCP calls, some with a wrong token | PASS |
| S4 1M rows and a 512x512x200 cube under 8 GB | PASS |
| S5 20 random SIGKILLs of a trial, resumed each time | PASS |
| S6 full disk, read-only workspace | PASS |
| S7 update chain over three versions | PASS |
| S8 2 h design on HSI | NOT RUN: the row read `hsi_shape`, which `thresholds.yaml` had for S4 only. Fixed with a test; a 2 min trial of the row passes |

## Not verified

- S8 with its real budget; a real MLflow server, a real GitHub account, a real Windows machine; the human tier.
