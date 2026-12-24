# QA summary - DLNet 2.12.0

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.12.0. Assets: Windows x64 setup.exe, Linux x64 .rpm and .deb, SHA256SUMS, wheel, sdist, npm package; npm `@winxkin/dlnet@2.12.0` was checked on the registry.

**Verdict: usable, not stable. Use 2.15.0 or later.** Installation, the upgrade, the GPU run and the experiment cycle work, but two of the eight stress rows failed on defects that are fixed in 2.15.0 (BUG-049, BUG-051).

## Installed in the owner's Toolbx (`ai-agents`, Fedora 45, RTX 3060)

- `dlnet update --yes` from 2.11.0, `dlnet env setup`: ok. `dlnet doctor`: all good, with one false warning about LeafGit (BUG-050).
- `dlnet design` on Indian Pines on the GPU (5 min budget): finished; the leaderboard called a trained network "untrained" (BUG-052, a wrong sentence, the numbers are right).
- A trial killed after about 20 epochs was resumed to all 60 epochs.
- A real AI agent run of one experiment was done before the release on the same source, not with the installed package.

## QA matrix on the installed product (clean Fedora container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| fresh install ([matrix-2026-12-24-container.md](matrix-2026-12-24-container.md)) | 505 | 1 | 14 | 46 | 2 |
| 2.11.0 -> `dlnet update` -> 2.12.0 ([matrix-2026-12-24-upgrade-from-2.11.0.md](matrix-2026-12-24-upgrade-from-2.11.0.md)) | 5 | 0 | 0 | 0 | 0 |

The failed row is `LC-rpm-update`: 900 s time limit with no output at all, so it was still in the `dnf install` of its preparation and DLNet had not run. The same row alone passed in 60 s. It is counted as a FAIL of the run, not as a defect of DLNet. The 2 pending rows are the Chat dock, which has no message composer yet.

## Stress rows ([stress.md](stress.md))

The machine also ran the test gates of other branches during this run (load average up to 72 on 16 cores), so the times are not a performance measurement.

| Row | Result |
|---|---|
| S1 8 designs + 8 trials in parallel | PASS |
| S2 dashboard with 3 polling tabs for 2 h | PASS (p95 14.9 ms, memory did not grow) |
| S3 200 concurrent MCP calls, some with a wrong token | PASS |
| S4 1M rows and a 512x512x200 cube under 8 GB | PASS |
| S5 20 random SIGKILLs of a trial, resumed each time | FAIL: 2 trials that were killed before their first epoch ended could not be resumed (BUG-051). No trial with a finished epoch was lost (`lost_for_good` = 0). The row was run with the counters of 2.15.0, which tell the two cases apart |
| S6 full disk, read-only workspace | PASS |
| S7 update chain over three versions | PASS |
| S8 2 h design on HSI | FAIL: the design ends with exit 0, a verdict and without memory growth, but its log said nothing for 47 minutes (BUG-049) |

## Fixed in 2.15.0

BUG-048 (a design lost when no child of an evolution generation trains), BUG-049, BUG-050, BUG-051, BUG-052: see [../2.15.0/bugs](../2.15.0/bugs).

## Not verified

- A real GitHub account, a real Windows machine; the human tier.
