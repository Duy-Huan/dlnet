# Matrix results on the released 2.5.0 RPM (2026-12-15)

| Run | Target | Scope | Result | Report |
|---|---|---|---|---|
| 4 | clean Fedora container | PW, EO, DD, RES, OPS, NET, LC | 240 PASS / 29 FAIL before triage; every FAIL is a product bug (BUG-001, 003, 005..010, 011) or was a scenario bug fixed afterwards and re-run green (OPS-trials, PW-063, PW-117, PW-118) | [container](matrix-2026-12-15-container.md) |
| 6 | Toolbx `ai-agents` | all groups | 134 PASS / 15 FAIL: product bugs as above; CLIENT-*, OPS-env, NET-env-plan were scenario bugs (toolbox exports `CODEX_HOME`/`XDG_*`), fixed and re-run green | [toolbox](matrix-2026-12-15-toolbox.md) |

Not run: `--upgrade-from` (only 2.5.0 has an rpm asset on GitHub; 2.3.0 and older publish none, so there is no old rpm to upgrade from; the update path is covered by NET-update / LC-*-update, which reconfirm BUG-001), a locally built RPM of the integration branch, UI-keyboard and the human-tier rows (see matrix.md "Not automated").
Re-run logs after the fixes are not copied; the pass/fail tables above are the record.
