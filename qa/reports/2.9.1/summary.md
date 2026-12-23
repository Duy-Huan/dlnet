# QA summary - DLNet 2.9.1

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.9.1 (tag on main e4b2799, PR #91). Assets: Windows x64 setup.exe, Linux x64 .rpm (Fedora) and .deb (Ubuntu), SHA256SUMS, wheel, sdist; npm `@winxkin/dlnet@2.9.1` published (`npm view @winxkin/dlnet version` = 2.9.1).

## Installed in the owner's Toolbx (`ai-agents`)

- `dlnet update --yes` on the installed 2.9.0 rpm: `dlnet --version` = 2.9.1.
- Smoke on the installed program (throwaway HOME): `dlnet doctor`, `dlnet quickstart` to a leaderboard. The quickstart log shows one handled build failure (`zoo_linear_act_norm_act (widen<-resmlp) could not be built: ValueError: an ensemble head needs (members, features)`): the candidate is skipped and the run finishes; it is tracked for the 2.12 library audit.
- The QA matrix was not run with `--target toolbox` (its cleanup removes the rpm).

## QA matrix on the installed product (clean Fedora 45 container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| 2.9.1 fresh install ([matrix-2026-12-23-container.md](matrix-2026-12-23-container.md)) | 339 | 3 | 1 | 43 | 2 |
| 2.9.0 -> `dlnet update` -> 2.9.1 ([upgrade report](matrix-2026-12-23-container-upgrade-from-2.9.0.md)) | 341 | 2 | 0 | 43 | 2 |
| RES2-digits, -hsi, -timeseries re-run alone, `--jobs 1` ([rerun](matrix-2026-12-23-container-rerun-res2.md)) | 1 | 2 | 0 | 0 | 0 |

All 16 failures of 2.9.0 are fixed (HSI split/reference, deb CA bundle, thread count in the Budget section, stale START/UI scenarios). RES2-timeseries failed in the first run only by an 800 s timeout while an integration gate shared the CPU; alone it passes in 319 s.

## Remaining failures (present in 2.9.0 already, not regressions of 2.9.1)

| Row | Check | Cause | Kind |
|---|---|---|---|
| RES2-digits | the verdict states win / no win in words | the single-seed verdict says "No win is declared"; the QA regex only knows "beats / does not / no significant / within" | stale check |
| RES2-digits | same seed, `-b 400ep`: the leaderboard repeats exactly | top1 val is identical (0.99249) but its test score differs (0.99547 vs 0.99366); with `--threads 1` both runs repeat exactly. The user guide promises a repeatable leaderboard for an epoch budget without naming `--threads 1` | reproducibility gap, under investigation |
| RES2-hsi | the verdict names the best reference and the noise; win / no win in words | the "Inconclusive: the test numbers are optimistic" verdict names neither the best reference nor the margins | product (report wording) |
| RES2-hsi | every warning tells the researcher what to do | the block-split warning and the "Optimistic test numbers" warning give no action | product (report wording) |

The verdict decisions themselves are correct (no win is claimed in any of these runs); only the wording and the test-score repeatability are affected. All four go into 2.10.0 (package `fix-292`).

## Verdict

2.9.1 is **usable for PhD work** (no crash, no wrong verdict, update path from 2.9.0 works) but **not yet marked stable**: the same-seed test-score difference must be explained or fixed and the report wording completed. 2.10.0 carries the fixes; it is installed with `dlnet update`, the matrix and the new stress tier are run on it before a version is marked stable.
