# QA summary - DLNet 2.9.0

Release: https://github.com/Duy-Huan/dlnet/releases/tag/v2.9.0 (tag on main dceab46). Assets: Windows x64 setup.exe, Linux x64 .rpm (Fedora) and .deb (Ubuntu), SHA256SUMS, wheel, sdist; npm `@winxkin/dlnet@2.9.0` published with provenance (`npm view @winxkin/dlnet version` = 2.9.0); image `ghcr.io/duy-huan/dlnet:2.9.0` = `latest`.

## Installed in the owner's Toolbx (`ai-agents`)

- `dlnet update --yes` on the installed 2.8.1 rpm: `sudo dnf upgrade` of `DLNet-2.9.0-linux-x64.rpm`, `dlnet --version` = 2.9.0, `rpm -q dlnet` = `dlnet-2.9.0-1`.
- Smoke on the installed program (throwaway HOME): `dlnet doctor` all good, `dlnet quickstart` to a leaderboard, `dlnet example list`, `dlnet mcp --stdio` answers `initialize` with version 2.9.0.
- The QA matrix was not run with `--target toolbox`: that target removes the rpm at the end, which would uninstall the owner's DLNet.

## QA matrix on the installed product (clean Fedora 45 container, release rpm)

| Run | PASS | FAIL | SKIPPED | NOT RUN (human tier) | PENDING |
|---|---|---|---|---|---|
| 2.9.0 fresh install ([matrix-2026-12-22-container.md](matrix-2026-12-22-container.md)) | 326 | 16 | 1 | 43 | 2 |
| 2.8.1 -> `dlnet update` -> 2.9.0 ([upgrade report](matrix-2026-12-22-container-upgrade-from-2.8.1.md)) | 327 | 16 | 0 | 43 | 2 |

The same 16 rows fail in both runs; `UPG-workspace` (a 2.8.1 workspace with design, trial and sweep opens in 2.9.0) passes.

## Failures

| Rows | Cause | Kind | Fix |
|---|---|---|---|
| DD-hsi, PW-017..PW-021 | `plan` / `design` on HSI: the SVM reference (`plugins/hsi.py:313`) is fitted on a train split with one class and raises a traceback | product bug | v2.9.1, package `fix-291` |
| LC-deb-update | the frozen program from the .deb on Ubuntu: `dlnet update --check` fails with SSL CERTIFICATE_VERIFY_FAILED (rpm on Fedora works) | product bug | v2.9.1, `fix-291` |
| RES2-breast-cancer, -diabetes, -digits, -hsi, -timeseries, -wine | the report's Budget section does not record the thread count the user guide promises | product bug (minor) | v2.9.1, `fix-291` |
| START-skills | expects 9 user skills; 2.9.0 ships 10 | stale scenario | v2.9.1, `qa-scenarios-291` |
| UI-drive-keyboard, UI-drive-mouse | the drives walk the old five-section dashboard; 2.9.0 has the new shell | stale scenario | v2.9.1, `qa-scenarios-291` |

## Verdict

2.9.0 is released but **not marked stable for PhD work**: three product bugs (one blocks `plan`/`design` on small HSI data, one blocks `dlnet update` on Ubuntu). Patch 2.9.1 fixes them; the matrix is re-run on the installed 2.9.1 and the toolbox is updated with `dlnet update` before 2.9.1 is called stable.
