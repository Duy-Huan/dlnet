# QA summary - DLNet 2.15.0

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.15.0. Assets: Windows x64 setup.exe, Linux x64 .rpm and .deb, SHA256SUMS, wheel, sdist, npm package; npm `@winxkin/dlnet@2.15.0` was checked on the registry.

**Verdict: usable, not stable. Use 2.19.0 or later.** Installation, the upgrade, the GPU run, the design study and the experiment cycle with a real AI agent work. Four defects of the released version are the reason: a design can end without a result (BUG-057), a trial can stay `running` for ever in a container without an init (BUG-055), the MCP registration with Claude Code has no effect where `CLAUDE_CONFIG_DIR` is set (BUG-056, the owner's Toolbx is such a machine), and a long design can be silent for 26 minutes (BUG-058).

## Installed in the owner's Toolbx (`ai-agents`, Fedora 45, RTX 3060)

- `dlnet update --yes` from 2.12.0, `dlnet env setup`: ok; `dlnet doctor`: all good.
- `dlnet design` on Indian Pines on the GPU: finished. A killed trial was resumed to its last epoch. A design study (`dlnet study ablate`) ran to its table.
- A real AI agent did one experiment with the printed commands: validation accuracy 0.8096 -> 0.8484 (p = 0.035), merged by hand with `dlnet exp merge`.

## QA matrix on the installed product (clean Fedora container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| fresh install ([matrix-2026-12-24-container.md](matrix-2026-12-24-container.md)) | 499 | 3 | 19 | 46 | 2 |
| the rows that need the network, again ([matrix-2026-12-24-network-rows.md](matrix-2026-12-24-network-rows.md)) | 7 | 0 | 0 | 0 | 0 |
| 2.12.0 -> `dlnet update` -> 2.15.0 ([matrix-2026-12-24-upgrade-from-2.12.0.md](matrix-2026-12-24-upgrade-from-2.12.0.md)) | 5 | 0 | 0 | 0 | 0 |

- `J-J3-ui` is a defect of DLNet: BUG-055. It failed in 3 of 17 repetitions.
- `LC-rpm-update` and `LC-deb-update` failed because GitHub did not answer from this machine at that time; both passed in the second run. They led to BUG-054.
- The 2 pending rows are the Chat dock, which has no message composer yet.

## The release QA with one command, first run on the owner's Toolbx

`python qa/release_qa.py --level quick` (24 min): 86 rows PASS, 4 SKIPPED (three commands that 2.15.0 does not have, and the GPU stage), no row of DLNet failed. Its report said "not stable" because of the tool: it counted files that Firefox and the input method of the desktop changed during the run, and it asked the wrong Python for the GPU. Both are being fixed in the tool; the GPU run above was done by hand.

## Stress rows ([stress.md](stress.md))

The machine also ran the test gates of other branches during this run, so the times are not a performance measurement.

| Row | Result |
|---|---|
| S1 8 designs + 8 trials in parallel | PASS |
| S2 dashboard with 3 polling tabs for 2 h | PASS (p95 5.7 ms, memory did not grow, 21,549 requests) |
| S3 200 concurrent MCP calls, some with a wrong token | PASS |
| S4 1M rows and a 512x512x200 cube under 8 GB | PASS |
| S5 20 random SIGKILLs of a trial, resumed each time | PASS |
| S6 full disk, read-only workspace | FAIL, then PASS: the QA script itself stopped when its filler file met the full disk; with the corrected script the row passed ([stress-s6.md](stress-s6.md)) |
| S7 update chain over three versions | PASS |
| S8 2 h design on HSI | FAIL: exit 0, a verdict, no memory growth, but the log said nothing for 26 minutes (limit 15): BUG-058 |

## Found, all fixed in 2.19.0

BUG-053 (an agent without a shell cannot run the project check), BUG-054 (`dlnet update` needs GitHub's API), BUG-055, BUG-056, BUG-057, BUG-058: see [bugs](bugs). BUG-056 and BUG-057 were not found by the matrix: they came up while the release after this one was checked on the owner's machine. Both have a row or a test now that would have shown them.

## Not verified

- A real GitHub account, a real Windows machine; the human tier.
