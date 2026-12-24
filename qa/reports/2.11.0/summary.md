# QA summary - DLNet 2.11.0

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.11.0. Assets: Windows x64 setup.exe, Linux x64 .rpm and .deb, SHA256SUMS, wheel, sdist, npm package; npm `@winxkin/dlnet@2.11.0` was checked on the registry.

**Verdict: not stable. Use 2.12.0 or later.** The matrix and the upgrade are clean, but real use found four defects that the scripts had missed (fixed in 2.12.0), and two of the eight stress rows failed (fixed in 2.15.0).

## Installed in the owner's Toolbx (`ai-agents`, Fedora 45, RTX 3060)

- `dlnet update --yes` from 2.10.1, `dlnet env setup`, `dlnet doctor`: all good.
- `dlnet design` on Indian Pines on the GPU (5 min budget): finished, the exported package passes its own test; verdict "Inconclusive" (several splits share test pixels).

## QA matrix on the installed product (clean Fedora 45 container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| fresh install ([matrix-2026-12-24-container.md](matrix-2026-12-24-container.md)) | 506 | 0 | 14 | 46 | 2 |
| 2.10.1 -> `dlnet update` -> 2.11.0 ([matrix-2026-12-24-upgrade-from-2.10.1.md](matrix-2026-12-24-upgrade-from-2.10.1.md)) | 5 | 0 | 0 | 0 | 0 |

The skipped rows need the notebook extras or a VS Code server in the clean image, or belong to the upgrade run. The 2 pending rows are the Chat dock, which has no message composer yet.

## Stress rows ([stress.md](stress.md))

| Row | Result |
|---|---|
| S1 8 designs + 8 trials in parallel | PASS |
| S2 dashboard with 3 polling tabs for 2 h | PASS (p95 6.6 ms, memory did not grow) |
| S3 200 concurrent MCP calls, some with a wrong token | PASS |
| S4 1M rows and a 512x512x200 cube under 8 GB | PASS |
| S5 20 random SIGKILLs of a trial, resumed each time | FAIL: 5 trials never succeeded. Repeated with details: all such trials had been killed before their first epoch ended and `resume` refused them; no finished epoch was lost (BUG-051) |
| S6 full disk, read-only workspace | PASS |
| S7 update chain over three versions | PASS |
| S8 2 h design on HSI | FAIL: the design ends in 7140 s with a verdict and without memory growth, but its log said nothing for 46 minutes (BUG-049) |

## Known limitations, fixed later

- 2.12.0: training runs did not reach a real MLflow server (BUG-042, BUG-043, BUG-044); `dlnet exp train --seeds 1,2,3` did not start (BUG-047); `dlnet mlflow set ADDRESS` ended with a traceback (BUG-046).
- 2.15.0: BUG-049 and BUG-051 above.

## Not verified

- A real GitHub account, a real Windows machine; the human tier.
