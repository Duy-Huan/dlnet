# Matrix results on 2.5.0

## 2026-12-16: RPM built from dev (dlnet 9f0c093, version string 2.5.0)
Built with PyInstaller in the dev image plus `scripts/build_installer.py`'s rpm step (the host has no `dpkg-deb`); not a release artifact.

| Target | Scope | Result | Report |
|---|---|---|---|
| clean Fedora container | all groups, `--jobs 3` | 320 PASS; 3 FAIL (LC-deb-uninstall BUG-010, LC-deb-update and LC-tarball-update BUG-001), 1 SKIPPED (UPG-workspace, needs an older rpm) | [container](matrix-2026-12-16-container.md) |
| Toolbx `ai-agents` | all groups | 161 PASS; FAIL PW-071 (BUG-015), PW-116 (scenario bug, fixed and green on re-run), PW-122 (load flake: green alone); skips: LC-* (isolated installs run in the container target only), unreadable-file / read-only rows (the toolbox shell is root, which ignores permissions) | [toolbox](matrix-2026-12-16-toolbox.md) |

The browser tier (`UI-drive-mouse`, `UI-drive-keyboard`: Playwright over the system Chromium; Start, New design to a finished run, Results, Trials, Settings, offline banner and Reload; keyboard-only focus, skip link, dialogs) passes on both targets on the dev RPM. Screenshots: `ui-screenshots/`.

Real bugs found in this round and fixed on dev since: BUG-003..009, 011..014 (BUG-013 and 014 were found by the browser tier and the dev RPM before the fix reproduced them in a real browser; after the fix both scenarios pass). Open: BUG-001 (update TLS without a system CA store), BUG-010 (deb uninstall as root), BUG-015 (SIGTERM on the stdio server leaves the design job).

## 2026-12-15: released 2.5.0 RPM (first runs)
| Target | Result | Report |
|---|---|---|
| clean Fedora container | 240 PASS / 29 FAIL before triage; every FAIL a product bug (BUG-001, 003, 005..010, 011) or a scenario bug fixed and re-run green | [container](matrix-2026-12-15-container.md) |
| Toolbx `ai-agents` | 134 PASS / 15 FAIL, same split | [toolbox](matrix-2026-12-15-toolbox.md) |

## Not run
`--upgrade-from` (only 2.5.0 has an rpm asset on GitHub), the human-tier rows (`matrix.md` "Not automated": token expiry, macOS and Windows installers, npm, pip, pipx, uv, source and container channels), Orca's embedded browser (Playwright over Chromium was used instead).
