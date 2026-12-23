# QA matrix run - DLNet 2.10.0 on container

Date: 2026-12-23  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.10.0  

Totals: 426 PASS, 77 FAIL, 11 SKIPPED, 46 NOT RUN, 2 PENDING, 0 UNEXPECTED PASS

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CHAT-drive-keyboard | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CHAT-drive-mouse | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CLI-advise | CLI | automated | PASS | 11s |
| CLI-chat | CLI | automated | PASS | 17s |
| CLI-colab | CLI | automated | PASS | 15s |
| CLI-completion | CLI | automated | PASS | 4s |
| CLI-design | CLI | automated | PASS | 105s |
| CLI-dlnet | CLI | automated | PASS | 5s |
| CLI-doctor | CLI | automated | PASS | 7s |
| CLI-env | CLI | automated | PASS | 14s |
| CLI-example | CLI | automated | PASS | 29s |
| CLI-gan | CLI | automated | PASS | 25s |
| CLI-git | CLI | automated | PASS | 40s |
| CLI-github | CLI | automated | PASS | 25s |
| CLI-ide | CLI | automated | PASS | 10s |
| CLI-info | CLI | automated | PASS | 4s |
| CLI-latex | CLI | automated | PASS | 8s |
| CLI-mcp | CLI | automated | PASS | 39s |
| CLI-mlflow | CLI | automated | FAIL | exit 1, expected 0; output lacks 'CLI_mlflow DONE ok=11 bad=0' |
| CLI-notebook | CLI | automated | PASS | 14s |
| CLI-paper | CLI | automated | PASS | 25s |
| CLI-plan | CLI | automated | PASS | 124s |
| CLI-plot | CLI | automated | PASS | 14s |
| CLI-plugins | CLI | automated | PASS | 6s |
| CLI-project | CLI | automated | PASS | 30s |
| CLI-quickstart | CLI | automated | PASS | 5s |
| CLI-run-script | CLI | automated | PASS | 14s |
| CLI-selfcheck | CLI | automated | PASS | 4s |
| CLI-serve | CLI | automated | PASS | 36s |
| CLI-skills | CLI | automated | PASS | 12s |
| CLI-standalone | CLI | automated | PASS | 5s |
| CLI-start | CLI | automated | PASS | 16s |
| CLI-sweep | CLI | automated | PASS | 28s |
| CLI-toolbox | CLI | automated | PASS | 9s |
| CLI-trials | CLI | automated | PASS | 40s |
| CLI-ui | CLI | automated | PASS | 9s |
| CLI-unfold | CLI | automated | PASS | 22s |
| CLI-uninstall | CLI | automated | PASS | 12s |
| CLI-update | CLI | automated | PASS | 10s |
| CLI-vendor | CLI | automated | PASS | 11s |
| CLI-version | CLI | automated | PASS | 18s |
| CLI-worktree | CLI | automated | PASS | 17s |
| CLI-zoo | CLI | automated | PASS | 7s |
| CLIENT-antigravity | CLIENT | automated | PASS | 14s |
| CLIENT-claude | CLIENT | automated | PASS | 14s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 14s |
| CLIENT-codex | CLIENT | automated | PASS | 15s |
| CLIENT-cursor | CLIENT | automated | PASS | 15s |
| CLIENT-gemini | CLIENT | automated | PASS | 15s |
| CLIENT-vscode | CLIENT | automated | PASS | 17s |
| DD-gan | DD | automated | PASS | 7s |
| DD-graph | DD | automated | PASS | 11s |
| DD-hsi | DD | automated | PASS | 31s |
| DD-hsi-block-split | DD | automated | PASS | 27s |
| DD-hsi-sr | DD | automated | PASS | 20s |
| DD-image | DD | automated | PASS | 25s |
| DD-reconstruction | DD | automated | PASS | 9s |
| DD-recsys | DD | automated | PASS | 12s |
| DD-segmentation | DD | automated | PASS | 20s |
| DD-tab-binary | DD | automated | PASS | 10s |
| DD-tab-categorical | DD | automated | PASS | 10s |
| DD-tab-dup-columns | DD | automated | PASS | 10s |
| DD-tab-idcol | DD | automated | PASS | 10s |
| DD-tab-large | DD | automated | PASS | 14s |
| DD-tab-missing | DD | automated | PASS | 10s |
| DD-tab-multiclass | DD | automated | PASS | 10s |
| DD-tab-regression | DD | automated | PASS | 10s |
| DD-tab-tiny | DD | automated | PASS | 9s |
| DD-timeseries | DD | automated | PASS | 38s |
| EO-cli-design | EO | automated | PASS | 10s |
| EO-cli-example-check | EO | automated | PASS | 8s |
| EO-cli-example-open | EO | automated | PASS | 5s |
| EO-cli-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-cli-git-commit | EO | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-cli-ide-start | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| EO-cli-mlflow-set | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-cli-mlflow-status | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-cli-notebook | EO | automated | PASS | 19s |
| EO-cli-paper-check | EO | automated | PASS | 7s |
| EO-cli-plan | EO | automated | PASS | 12s |
| EO-cli-plot | EO | automated | PASS | 7s |
| EO-cli-project-check | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-cli-project-new | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-cli-report | EO | automated | PASS | 26s |
| EO-cli-standalone | EO | automated | PASS | 20s |
| EO-cli-sweep | EO | automated | PASS | 20s |
| EO-cli-toolbox-doc | EO | automated | PASS | 6s |
| EO-cli-trial | EO | automated | PASS | 24s |
| EO-cli-vendor-add | EO | automated | PASS | 6s |
| EO-cli-vendor-check | EO | automated | PASS | 10s |
| EO-cli-worktree-add | EO | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-mcp-http-check-spec | EO | automated | PASS | 6s |
| EO-mcp-http-design | EO | automated | PASS | 13s |
| EO-mcp-http-example-check | EO | automated | PASS | 7s |
| EO-mcp-http-example-open | EO | automated | PASS | 6s |
| EO-mcp-http-example-run | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-mcp-http-explain | EO | automated | PASS | 26s |
| EO-mcp-http-export | EO | automated | PASS | 24s |
| EO-mcp-http-mlflow-status | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-mcp-http-paper-check | EO | automated | PASS | 6s |
| EO-mcp-http-plan | EO | automated | PASS | 9s |
| EO-mcp-http-report | EO | automated | PASS | 18s |
| EO-mcp-http-sweep | EO | automated | PASS | 15s |
| EO-mcp-http-toolbox-doc | EO | automated | PASS | 5s |
| EO-mcp-http-trial | EO | automated | PASS | 19s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 4s |
| EO-mcp-stdio-design | EO | automated | PASS | 11s |
| EO-mcp-stdio-example-check | EO | automated | PASS | 5s |
| EO-mcp-stdio-example-open | EO | automated | PASS | 4s |
| EO-mcp-stdio-example-run | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-mcp-stdio-explain | EO | automated | PASS | 29s |
| EO-mcp-stdio-export | EO | automated | PASS | 25s |
| EO-mcp-stdio-mlflow-status | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 8s |
| EO-mcp-stdio-plan | EO | automated | PASS | 10s |
| EO-mcp-stdio-report | EO | automated | PASS | 22s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 19s |
| EO-mcp-stdio-toolbox-doc | EO | automated | PASS | 6s |
| EO-mcp-stdio-trial | EO | automated | PASS | 26s |
| EO-ui-check-spec | EO | automated | PASS | 5s |
| EO-ui-design | EO | automated | PASS | 15s |
| EO-ui-example-check | EO | automated | PASS | 13s |
| EO-ui-example-open | EO | automated | PASS | 11s |
| EO-ui-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-ui-explain | EO | automated | PASS | 42s |
| EO-ui-export | EO | automated | PASS | 26s |
| EO-ui-git-commit | EO | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-ui-ide-start | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| EO-ui-mlflow-set | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-ui-mlflow-status | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-ui-paper-check | EO | automated | PASS | 10s |
| EO-ui-plan | EO | automated | PASS | 14s |
| EO-ui-plot | EO | automated | PASS | 9s |
| EO-ui-project-check | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-ui-project-new | EO | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| EO-ui-report | EO | automated | PASS | 18s |
| EO-ui-sweep | EO | automated | PASS | 16s |
| EO-ui-toolbox-doc | EO | automated | PASS | 6s |
| EO-ui-trial | EO | automated | PASS | 19s |
| EO-ui-vendor-add | EO | automated | PASS | 6s |
| EO-ui-vendor-check | EO | automated | PASS | 8s |
| EO-ui-worktree-add | EO | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| J-J1-cli | J | automated | PASS | 25s |
| J-J1-mcp-http | J | automated | PASS | 27s |
| J-J1-mcp-stdio | J | automated | PASS | 24s |
| J-J1-ui | J | automated | PASS | 26s |
| J-J2-cli | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J2_CLI DONE ok=\d+ bad=0/ |
| J-J2-ui | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J2_UI DONE ok=\d+ bad=0/ |
| J-J3-cli | J | automated | PASS | 29s |
| J-J3-mcp-http | J | automated | PASS | 29s |
| J-J3-mcp-stdio | J | automated | PASS | 29s |
| J-J3-ui | J | automated | PASS | 34s |
| J-J4-cli | J | automated | PASS | 42s |
| J-J4-ui | J | automated | PASS | 44s |
| J-J5-mcp-http | J | agent | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| J-J5-mcp-stdio | J | agent | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| J-J6-cli | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-mcp-http | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-mcp-stdio | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-ui | J | automated | SKIPPED | run with --upgrade-from X |
| J-J7-cli | J | automated | FAIL | exit 127, expected 0; output does not match /JOURNEY_J7_CLI DONE ok=\d+ bad=0/ |
| J-J7-mcp-http | J | automated | FAIL | exit 127, expected 0; output does not match /JOURNEY_J7_MCP_HTTP DONE ok=\d+ bad=0/ |
| J-J7-mcp-stdio | J | automated | FAIL | exit 127, expected 0; output does not match /JOURNEY_J7_MCP_STDIO DONE ok=\d+ bad=0/ |
| J-J7-ui | J | automated | FAIL | exit 127, expected 0; output does not match /JOURNEY_J7_UI DONE ok=\d+ bad=0/ |
| J-J8-cli | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J8_CLI DONE ok=\d+ bad=0/ |
| J-J8-github | J | human | NOT RUN | human tier: needs a signed-in `gh` and creates and deletes a repository on the owner's account |
| J-J8-ui | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J8_UI DONE ok=\d+ bad=0/ |
| J-J9-cli | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J9_CLI DONE ok=\d+ bad=0/ |
| J-J9-mcp-http | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J9_MCP_HTTP DONE ok=\d+ bad=0/ |
| J-J9-mcp-stdio | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J9_MCP_STDIO DONE ok=\d+ bad=0/ |
| J-J9-ui | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J9_UI DONE ok=\d+ bad=0/ |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 35s |
| LC-deb-install | LC | automated | PASS | 11s |
| LC-deb-reinstall | LC | automated | PASS | 33s |
| LC-deb-uninstall | LC | automated | PASS | 32s |
| LC-deb-update | LC | automated | PASS | 36s |
| LC-deb-upgrade-workspace | LC | automated | PASS | 72s |
| LC-npm-first-run | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-npm-install | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-npm-reinstall | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-npm-uninstall | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-npm-update | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-npm-upgrade-workspace | LC | human | NOT RUN | human tier: npm cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-first-run | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-install | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-reinstall | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-uninstall | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-update | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-pipx-upgrade-workspace | LC | human | NOT RUN | human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-rpm-first-run | LC | automated | PASS | 102s |
| LC-rpm-install | LC | automated | PASS | 34s |
| LC-rpm-reinstall | LC | automated | PASS | 60s |
| LC-rpm-uninstall | LC | automated | PASS | 57s |
| LC-rpm-update | LC | automated | PASS | 36s |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 44s |
| LC-source-first-run | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-install | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-reinstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-uninstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-update | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-upgrade-workspace | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-first-run | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-install | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-reinstall | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-uninstall | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-update | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-uv-upgrade-workspace | LC | human | NOT RUN | human tier: uv cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-first-run | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-install | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-reinstall | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-uninstall | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-update | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-wheel-upgrade-workspace | LC | human | NOT RUN | human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-first-run | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-install | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-reinstall | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-uninstall | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-update | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-setup-upgrade-workspace | LC | human | NOT RUN | human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain) |
| MCP-http-open | MCP | automated | PASS | 12s |
| MCP-http-token | MCP | automated | PASS | 7s |
| MCP-stdio | MCP | automated | PASS | 25s |
| NET-advisor | NET | automated | PASS | 11s |
| NET-env-plan | NET | automated | PASS | 4s |
| NET-fetch | NET | automated | PASS | 5s |
| NET-paper-import | NET | automated | PASS | 4s |
| NET-update | NET | automated | PASS | 6s |
| OPS-advisor | OPS | automated | PASS | 34s |
| OPS-basics | OPS | automated | PASS | 69s |
| OPS-chat | OPS | automated | PASS | 11s |
| OPS-colab | OPS | automated | PASS | 10s |
| OPS-env | OPS | automated | PASS | 19s |
| OPS-paper | OPS | automated | PASS | 23s |
| OPS-sweep | OPS | automated | PASS | 42s |
| OPS-trials | OPS | automated | PASS | 369s |
| OPS-unfold | OPS | automated | PASS | 7s |
| OPS-uninstall | OPS | automated | PASS | 9s |
| PW-001 | PW | automated | PASS | 3s |
| PW-003 | PW | automated | PASS | 4s |
| PW-004 | PW | automated | PASS | 4s |
| PW-005 | PW | automated | PASS | 5s |
| PW-006 | PW | automated | PASS | 18s |
| PW-007 | PW | automated | PASS | 23s |
| PW-009 | PW | automated | PASS | 16s |
| PW-013 | PW | automated | PASS | 26s |
| PW-015 | PW | automated | PASS | 15s |
| PW-017 | PW | automated | PASS | 55s |
| PW-018 | PW | automated | PASS | 51s |
| PW-019 | PW | automated | PASS | 66s |
| PW-020 | PW | automated | PASS | 58s |
| PW-021 | PW | automated | PASS | 52s |
| PW-022 | PW | automated | PASS | 5s |
| PW-024 | PW | automated | PASS | 39s |
| PW-025 | PW | automated | PASS | 37s |
| PW-026 | PW | automated | PASS | 38s |
| PW-027 | PW | automated | PASS | 41s |
| PW-028 | PW | automated | PASS | 42s |
| PW-029 | PW | automated | PASS | 9s |
| PW-031 | PW | automated | PASS | 33s |
| PW-032 | PW | automated | PASS | 33s |
| PW-033 | PW | automated | PASS | 20s |
| PW-034 | PW | automated | PASS | 18s |
| PW-035 | PW | automated | PASS | 17s |
| PW-036 | PW | automated | PASS | 16s |
| PW-037 | PW | automated | PASS | 21s |
| PW-039 | PW | automated | PASS | 28s |
| PW-040 | PW | automated | PASS | 23s |
| PW-041 | PW | automated | PASS | 5s |
| PW-042 | PW | automated | PASS | 18s |
| PW-043 | PW | automated | PASS | 38s |
| PW-044 | PW | automated | PASS | 39s |
| PW-045 | PW | automated | PASS | 38s |
| PW-046 | PW | automated | PASS | 5s |
| PW-048 | PW | automated | PASS | 13s |
| PW-049 | PW | automated | PASS | 14s |
| PW-050 | PW | automated | PASS | 10s |
| PW-051 | PW | automated | PASS | 9s |
| PW-052 | PW | automated | PASS | 9s |
| PW-053 | PW | automated | PASS | 4s |
| PW-055 | PW | automated | PASS | 16s |
| PW-056 | PW | automated | PASS | 15s |
| PW-057 | PW | automated | PASS | 12s |
| PW-058 | PW | automated | PASS | 16s |
| PW-059 | PW | automated | PASS | 17s |
| PW-060 | PW | automated | PASS | 6s |
| PW-062 | PW | automated | PASS | 35s |
| PW-063 | PW | automated | PASS | 36s |
| PW-064 | PW | automated | PASS | 32s |
| PW-065 | PW | automated | PASS | 27s |
| PW-066 | PW | automated | PASS | 24s |
| PW-068 | PW | automated | PASS | 28s |
| PW-070 | PW | automated | PASS | 18s |
| PW-071 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-072 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-073 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-074 | PW | automated | PASS | 5s |
| PW-075 | PW | automated | PASS | 7s |
| PW-076 | PW | automated | PASS | 10s |
| PW-077 | PW | automated | PASS | 4s |
| PW-080 | PW | automated | PASS | 4s |
| PW-081 | PW | automated | PASS | 9s |
| PW-082 | PW | automated | PASS | 16s |
| PW-086 | PW | automated | PASS | 28s |
| PW-088 | PW | automated | PASS | 7s |
| PW-089 | PW | automated | PASS | 3s |
| PW-091 | PW | automated | PASS | 3s |
| PW-092 | PW | automated | PASS | 10s |
| PW-093 | PW | automated | PASS | 10s |
| PW-095 | PW | automated | PASS | 3s |
| PW-096 | PW | automated | PASS | 3s |
| PW-097 | PW | automated | PASS | 3s |
| PW-099 | PW | automated | PASS | 10s |
| PW-100 | PW | automated | PASS | 10s |
| PW-101 | PW | automated | PASS | 9s |
| PW-102 | PW | automated | PASS | 9s |
| PW-103 | PW | automated | PASS | 10s |
| PW-104 | PW | automated | PASS | 3s |
| PW-106 | PW | automated | PASS | 12s |
| PW-107 | PW | automated | PASS | 14s |
| PW-108 | PW | automated | PASS | 10s |
| PW-109 | PW | automated | PASS | 11s |
| PW-110 | PW | automated | PASS | 12s |
| PW-111 | PW | automated | PASS | 4s |
| PW-113 | PW | automated | PASS | 19s |
| PW-114 | PW | automated | PASS | 19s |
| PW-115 | PW | automated | PASS | 16s |
| PW-116 | PW | automated | PASS | 15s |
| PW-117 | PW | automated | PASS | 15s |
| PW-118 | PW | automated | PASS | 4s |
| PW-120 | PW | automated | PASS | 11s |
| PW-121 | PW | automated | PASS | 11s |
| PW-122 | PW | automated | PASS | 9s |
| PW-123 | PW | automated | PASS | 11s |
| PW-124 | PW | automated | PASS | 10s |
| PW-125 | PW | automated | PASS | 6s |
| PW-127 | PW | automated | PASS | 24s |
| PW-128 | PW | automated | PASS | 23s |
| PW-129 | PW | automated | PASS | 4s |
| PW-131 | PW | automated | PASS | 43s |
| PW-132 | PW | automated | PASS | 31s |
| PW-134 | PW | automated | PASS | 22s |
| PW-135 | PW | automated | PASS | 13s |
| PW-137 | PW | automated | PASS | 7s |
| PW-139 | PW | automated | PASS | 5s |
| PW-140 | PW | automated | PASS | 13s |
| PW-141 | PW | automated | PASS | 14s |
| PW-142 | PW | automated | PASS | 18s |
| PW-143 | PW | automated | PASS | 11s |
| PW-146 | PW | automated | PASS | 35s |
| PW-147 | PW | automated | PASS | 21s |
| PW-150 | PW | automated | PASS | 6s |
| PW-151 | PW | automated | PASS | 4s |
| PW-153 | PW | automated | PASS | 11s |
| PW-154 | PW | automated | PASS | 10s |
| PW-155 | PW | automated | PASS | 13s |
| PW-156 | PW | automated | PASS | 14s |
| PW-157 | PW | automated | PASS | 15s |
| PW-158 | PW | automated | PASS | 6s |
| PW-160 | PW | automated | PASS | 60s |
| PW-161 | PW | automated | PASS | 63s |
| PW-162 | PW | automated | PASS | 55s |
| PW-163 | PW | automated | PASS | 57s |
| PW-164 | PW | automated | PASS | 45s |
| PW-165 | PW | automated | PASS | 11s |
| PW-166 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-167 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-168 | PW | automated | PASS | 7s |
| PW-169 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-170 | PW | automated | PASS | 9s |
| PW-171 | PW | automated | PASS | 8s |
| PW-172 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-173 | PW | automated | PASS | 5s |
| PW-175 | PW | automated | PASS | 6s |
| PW-177 | PW | automated | PASS | 6s |
| PW-180 | PW | automated | PASS | 21s |
| PW-184 | PW | automated | PASS | 6s |
| PW-185 | PW | automated | PASS | 5s |
| PW-186 | PW | automated | PASS | 5s |
| PW-187 | PW | automated | PASS | 16s |
| PW-188 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-190 | PW | automated | PASS | 21s |
| PW-191 | PW | automated | PASS | 5s |
| PW-192 | PW | automated | PASS | 6s |
| PW-197 | PW | automated | PASS | 10s |
| PW-198 | PW | automated | PASS | 14s |
| PW-199 | PW | automated | PASS | 13s |
| PW-203 | PW | automated | PASS | 10s |
| PW-206 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-209 | PW | automated | PASS | 19s |
| PW-210 | PW | automated | PASS | 9s |
| PW-212 | PW | automated | PASS | 18s |
| PW-214 | PW | automated | PASS | 3s |
| PW-215 | PW | automated | PASS | 4s |
| PW-216 | PW | automated | PASS | 16s |
| PW-217 | PW | automated | PASS | 11s |
| PW-218 | PW | automated | PASS | 11s |
| PW-219 | PW | automated | PASS | 11s |
| PW-220 | PW | automated | PASS | 11s |
| PW-221 | PW | automated | PASS | 10s |
| PW-222 | PW | automated | PASS | 10s |
| PW-223 | PW | automated | PASS | 10s |
| PW-224 | PW | automated | PASS | 10s |
| PW-225 | PW | automated | PASS | 3s |
| PW-226 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-227 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-228 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-229 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-230 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-231 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-232 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-233 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-234 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-235 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-236 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-237 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-238 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-239 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-240 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-241 | PW | automated | PASS | 5s |
| PW-242 | PW | automated | PASS | 5s |
| PW-243 | PW | automated | PASS | 5s |
| PW-244 | PW | automated | PASS | 5s |
| PW-245 | PW | automated | PASS | 5s |
| PW-246 | PW | automated | PASS | 6s |
| PW-247 | PW | automated | PASS | 7s |
| PW-248 | PW | automated | PASS | 7s |
| PW-249 | PW | automated | PASS | 10s |
| PW-250 | PW | automated | PASS | 9s |
| PW-251 | PW | automated | PASS | 10s |
| PW-252 | PW | automated | PASS | 10s |
| PW-253 | PW | automated | PASS | 10s |
| PW-254 | PW | automated | PASS | 10s |
| PW-255 | PW | automated | PASS | 10s |
| PW-256 | PW | automated | PASS | 13s |
| PW-257 | PW | automated | PASS | 12s |
| PW-258 | PW | automated | PASS | 6s |
| PW-259 | PW | automated | PASS | 5s |
| PW-263 | PW | automated | PASS | 19s |
| PW-264 | PW | automated | PASS | 19s |
| PW-265 | PW | automated | PASS | 19s |
| PW-266 | PW | automated | PASS | 18s |
| PW-267 | PW | automated | PASS | 19s |
| PW-268 | PW | automated | PASS | 18s |
| PW-269 | PW | automated | PASS | 29s |
| PW-270 | PW | automated | PASS | 27s |
| PW-271 | PW | automated | PASS | 26s |
| PW-272 | PW | automated | PASS | 27s |
| PW-273 | PW | automated | PASS | 27s |
| PW-277 | PW | automated | PASS | 6s |
| PW-278 | PW | automated | PASS | 8s |
| PW-279 | PW | automated | PASS | 9s |
| PW-280 | PW | automated | PASS | 7s |
| PW-281 | PW | automated | PASS | 7s |
| PW-282 | PW | automated | PASS | 4s |
| PW-283 | PW | automated | PASS | 4s |
| PW-284 | PW | automated | PASS | 4s |
| PW-285 | PW | automated | PASS | 4s |
| PW-286 | PW | automated | PASS | 4s |
| PW-287 | PW | automated | PASS | 6s |
| PW-288 | PW | automated | PASS | 6s |
| PW-289 | PW | automated | PASS | 7s |
| PW-290 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| PW-291 | PW | automated | PASS | 24s |
| PW-292 | PW | automated | PASS | 34s |
| PW-293 | PW | automated | PASS | 20s |
| PW-294 | PW | automated | PASS | 18s |
| PW-295 | PW | automated | PASS | 36s |
| PW-296 | PW | automated | PASS | 23s |
| PW-297 | PW | automated | PASS | 22s |
| PW-298 | PW | automated | PASS | 21s |
| PW-299 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-300 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| PW-301 | PW | automated | PASS | 7s |
| PW-302 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-303 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-304 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-305 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-306 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-307 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-308 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-309 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-310 | PW | automated | PASS | 18s |
| PW-311 | PW | automated | PASS | 18s |
| PW-312 | PW | automated | PASS | 4s |
| PW-313 | PW | automated | PASS | 6s |
| PW-314 | PW | automated | PASS | 5s |
| PW-315 | PW | automated | PASS | 4s |
| PW-316 | PW | automated | PASS | 4s |
| PW-317 | PW | automated | PASS | 4s |
| PW-318 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-319 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-320 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-321 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-322 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-323 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-324 | PW | automated | PASS | 23s |
| PW-325 | PW | automated | PASS | 23s |
| PW-326 | PW | automated | PASS | 28s |
| PW-327 | PW | automated | PASS | 17s |
| PW-328 | PW | automated | PASS | 17s |
| PW-329 | PW | automated | PASS | 17s |
| PW-330 | PW | automated | PASS | 5s |
| PW-331 | PW | automated | PASS | 5s |
| PW-332 | PW | automated | PASS | 5s |
| PW-333 | PW | automated | PASS | 24s |
| PW-334 | PW | automated | PASS | 5s |
| PW-335 | PW | automated | PASS | 6s |
| PW-336 | PW | automated | PASS | 5s |
| PW-337 | PW | automated | PASS | 7s |
| PW-338 | PW | automated | PASS | 7s |
| PW-339 | PW | automated | PASS | 12s |
| PW-340 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-341 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-342 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-343 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-344 | PW | automated | FAIL | exit 2, expected 0; output does not match /ROW (PASS/SKIP)/ |
| RES-consistency | RES | automated | PASS | 19s |
| RES-leakage | RES | automated | PASS | 20s |
| RES-package | RES | automated | PASS | 22s |
| RES-reproducible | RES | automated | PASS | 23s |
| RES-seed | RES | automated | PASS | 27s |
| RES-verdict | RES | automated | PASS | 67s |
| RES2-breast-cancer | RES2 | automated | PASS | 98s |
| RES2-diabetes | RES2 | automated | PASS | 81s |
| RES2-digits | RES2 | automated | PASS | 936s |
| RES2-hsi | RES2 | automated | PASS | 642s |
| RES2-timeseries | RES2 | automated | PASS | 541s |
| RES2-wine | RES2 | automated | PASS | 97s |
| START-anomaly | START | automated | PASS | 31s |
| START-audio | START | automated | PASS | 29s |
| START-doctor | START | automated | PASS | 6s |
| START-forecasting | START | automated | PASS | 32s |
| START-graph | START | automated | PASS | 18s |
| START-hsi | START | automated | PASS | 33s |
| START-hsi_sr | START | automated | PASS | 21s |
| START-image_classification | START | automated | PASS | 31s |
| START-image_reconstruction | START | automated | PASS | 29s |
| START-image_segmentation | START | automated | PASS | 30s |
| START-own-data | START | automated | PASS | 27s |
| START-pointset | START | automated | PASS | 21s |
| START-recsys | START | automated | PASS | 20s |
| START-skills | START | automated | PASS | 8s |
| START-tabular | START | automated | PASS | 11s |
| START-text | START | automated | PASS | 29s |
| START-timeseries | START | automated | PASS | 30s |
| START-video | START | automated | PASS | 29s |
| START-volume | START | automated | PASS | 29s |
| UI-browser | UI | automated | PASS | 137s |
| UI-drive-keyboard | UI | automated | PASS | 110s |
| UI-drive-mouse | UI | automated | PASS | 124s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | FAIL | exit 1, expected 0; output does not match /UI_HTTP DONE ok=\d+ bad=0/ |
| UPG-workspace | UPG | automated | SKIPPED | run with --upgrade-from X |
| J-J11-cli | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J11_CLI DONE ok=\d+ bad=0/ |
| J-J11-mcp-http | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J11_MCP_HTTP DONE ok=\d+ bad=0/ |
| J-J11-ui | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J11_UI DONE ok=\d+ bad=0/ |

## Not automated (human tier or not run)

- J-J5-mcp-http: journey J5 via mcp-http: an AI agent drives DLNet over MCP (needs a signed-in AI CLI) (agent tier: pass --agent (needs logged-in CLIs))
- J-J5-mcp-stdio: journey J5 via mcp-stdio: an AI agent drives DLNet over MCP (needs a signed-in AI CLI) (agent tier: pass --agent (needs logged-in CLIs))
- J-J8-github: journey J8 on a real GitHub account: project new --github create, push, branch protection, delete (human tier: needs a signed-in `gh` and creates and deletes a repository on the owner's account)
  - steps: `gh auth login`; `dlnet project new qa-gh --dest /tmp --git --github create --visibility private`; `dlnet git commit --repo /tmp/qa-gh -m x --all` then `dlnet git push --repo /tmp/qa-gh`; `dlnet project check --repo /tmp/qa-gh`; delete the repository with `dlnet github repo --op delete --confirm-delete` and check it is gone.
- LC-container-first-run: container: first-run (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-container-install: container: install (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` install the package the way the channel documents it, then `dlnet --version` prints X
- LC-container-reinstall: container: reinstall (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-container-uninstall: container: uninstall (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-container-update: container: update (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-container-upgrade-workspace: container: upgrade-workspace (human tier: container cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: podman needs a nested engine; run on a host: `podman build -t dlnet -f Containerfile .`, `podman run --rm dlnet --version`, `podman run --rm -v ./work:/workspace:Z dlnet quickstart` a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-npm-first-run: npm: first-run (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-npm-install: npm: install (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it install the package the way the channel documents it, then `dlnet --version` prints X
- LC-npm-reinstall: npm: reinstall (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-npm-uninstall: npm: uninstall (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-npm-update: npm: update (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-npm-upgrade-workspace: npm: upgrade-workspace (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g winxkin-dlnet-X.tgz`; with DLNet on PATH `@winxkin/dlnet` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g @winxkin/dlnet` removes it a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-pipx-first-run: pipx: first-run (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-pipx-install: pipx: install (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version install the package the way the channel documents it, then `dlnet --version` prints X
- LC-pipx-reinstall: pipx: reinstall (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-pipx-uninstall: pipx: uninstall (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-pipx-update: pipx: update (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-pipx-upgrade-workspace: pipx: upgrade-workspace (human tier: pipx cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: pipx install dlnet-X-py3-none-any.whl && dlnet --version a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-source-first-run: source: first-run (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-source-install: source: install (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version install the package the way the channel documents it, then `dlnet --version` prints X
- LC-source-reinstall: source: reinstall (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-source-uninstall: source: uninstall (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-source-update: source: update (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-source-upgrade-workspace: source: upgrade-workspace (human tier: source cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: git clone the repo, python3.12 -m venv .venv, pip install -e '.[dev]', dlnet --version a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-uv-first-run: uv: first-run (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-uv-install: uv: install (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version install the package the way the channel documents it, then `dlnet --version` prints X
- LC-uv-reinstall: uv: reinstall (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-uv-uninstall: uv: uninstall (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-uv-update: uv: update (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-uv-upgrade-workspace: uv: upgrade-workspace (human tier: uv cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: uv tool install dlnet-X-py3-none-any.whl && dlnet --version a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-wheel-first-run: wheel: first-run (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-wheel-install: wheel: install (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version install the package the way the channel documents it, then `dlnet --version` prints X
- LC-wheel-reinstall: wheel: reinstall (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-wheel-uninstall: wheel: uninstall (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-wheel-update: wheel: update (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-wheel-upgrade-workspace: wheel: upgrade-workspace (human tier: wheel cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: python3.12 -m venv v && v/bin/pip install dlnet-X-py3-none-any.whl && v/bin/dlnet --version a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-windows-setup-first-run: windows-setup: first-run (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-windows-setup-install: windows-setup: install (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. install the package the way the channel documents it, then `dlnet --version` prints X
- LC-windows-setup-reinstall: windows-setup: reinstall (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-windows-setup-uninstall: windows-setup: uninstall (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-windows-setup-update: windows-setup: update (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-windows-setup-upgrade-workspace: windows-setup: upgrade-workspace (human tier: windows-setup cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and check %LOCALAPPDATA%\dlnet and the PATH entry are gone. a workspace written by the previous release (runs, trials, sweeps) opens in this release
- UI-expiry: the page token expires while the page is open (human tier: needs the page token to age out (hours) or a hand-edited server)
  - steps: `dlnet ui`; leave the page open until the token expires (or restart the server with a new token) and check the 'expired' message offers a reload that works.

## Pending features

These scenarios exist for features not built yet. PENDING is expected; UNEXPECTED PASS means the feature is there and the mark must go.

- PENDING CHAT-drive-keyboard: v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package)
- PENDING CHAT-drive-mouse: v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package)

## FAIL CLI-mlflow: `dlnet mlflow`: help, every subcommand and option is accepted

Reason: exit 1, expected 0; output lacks 'CLI_mlflow DONE ok=11 bad=0'

```
OK cli:mlflow
OK cli:mlflow:--experiment
OK cli:mlflow:--json
BAD cli:mlflow:--no-model: rc=2 "ASSWORD]\n                    [--model | --no-model]\n                    {set,status,off,sync} [ids ...]\ndlnet mlflow: error: argument action: invalid choice: '1,2' (choose from set, status, off, sync)"
OK cli:mlflow:--password
OK cli:mlflow:--token
OK cli:mlflow:--uri
OK cli:mlflow:--username
OK cli:mlflow:--workspace
OK cli:mlflow:action
OK cli:mlflow:ids
CLI_mlflow DONE ok=10 bad=1
```

## FAIL EO-cli-git-commit: cli runs git-commit on a clean install

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-cli-mlflow-set: cli runs mlflow-set on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-17829:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-cli-mlflow-status: cli runs mlflow-status on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-17959:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-cli-project-check: cli runs project-check on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-cli-project-new: cli runs project-new on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=2
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

ROW FAIL Fail: cli project-new [none]: failed: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-cli-worktree-add: cli runs worktree-add on a clean install

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-mcp-http-example-run: mcp-http runs example-run on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
132229-2c4b85", "kind": "example", "title": "example run ex1", "status": "failed", "out": "my/ex1", "queued_seconds": 0.0, "run_seconds": 2.3, "returncode": 2, "error": "exit code 2; see the log", "log": "jobs/job-1223132229-2c4b85.log", "log_tail": ["usage: dlnet [-h] [--version] <command> ...", "dlnet: error: argument <command>: invalid choice: 'dlnet' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)"], "ok": false}
ROW FAIL Fail: mcp-http example-run [none]: failed: g": "jobs/job-1223132229-2c4b85.log", "log_tail": ["usage: dlnet [-h] [--version] <command> ...", "dlnet: error: argument <command>: invalid choice: 'dlnet' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)"], "ok": false}
```

## FAIL EO-mcp-http-mlflow-status: mcp-http runs mlflow-status on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-21104:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-mcp-stdio-example-run: mcp-stdio runs example-run on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
132325-c59079", "kind": "example", "title": "example run ex1", "status": "failed", "out": "my/ex1", "queued_seconds": 0.0, "run_seconds": 1.9, "returncode": 2, "error": "exit code 2; see the log", "log": "jobs/job-1223132325-c59079.log", "log_tail": ["usage: dlnet [-h] [--version] <command> ...", "dlnet: error: argument <command>: invalid choice: 'dlnet' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)"], "ok": false}
ROW FAIL Fail: mcp-stdio example-run [none]: failed: g": "jobs/job-1223132325-c59079.log", "log_tail": ["usage: dlnet [-h] [--version] <command> ...", "dlnet: error: argument <command>: invalid choice: 'dlnet' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)"], "ok": false}
```

## FAIL EO-mcp-stdio-mlflow-status: mcp-stdio runs mlflow-status on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-23314:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-ui-git-commit: ui runs git-commit on a clean install

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-ui-mlflow-set: ui runs mlflow-set on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-25804:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-ui-mlflow-status: ui runs mlflow-status on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-25945:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL EO-ui-project-check: ui runs project-check on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-ui-project-new: ui runs project-new on a clean install

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

ROW FAIL Fail: ui project-new [none]: failed: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL EO-ui-worktree-add: ui runs worktree-add on a clean install

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL J-J2-cli: journey J2 via cli: HSI PhD lab: example open, data, design, multi-seed compare, figure, vendor add, git init, clone, run with python -I without DLNet

Reason: exit 1, expected 0; output does not match /JOURNEY_J2_CLI DONE ok=\d+ bad=0/

```
JOURNEY_J2_CLI HSI PhD lab: example -> data -> design -> multi-seed -> figure -> vendor -> git -> clone -> python -I
1. example open [setup (same for every entry)]
  [ok] example list answers
  [ok] example list names at least one example
  note: this release has no built-in hsi/ example; opening the first example instead
  [ok] example open tabular/sample_classification
  [ok] the project is in the workspace
2. HSI scene [setup (same for every entry)]
  [ok] an HSI scene is in the workspace
3. design seed 1 [dlnet design]
  [ok] design seed 1
4. design seed 2 (multi-seed) [dlnet design]
  [ok] design seed 2 (multi-seed)
5. compare the seeds [custom step through cli]
  [ok] runs/h1 has a Top-K
  [ok] runs/h2 has a Top-K
  seeds 1 and 2 designed on the same scene; both leaderboards exist and are compared by `dlnet latex`/plot
6. figure [custom step through cli]
  [ok] a plot that reads a run exists
  [ok] plot show ranking_bars
7. vendor add [dlnet vendor]
  [ok] vendor add
8. git init [setup (same for every entry)]
  [FAIL] git init: command not found: git
JOURNEY_J2_CLI DONE ok=12 bad=1
```

## FAIL J-J2-ui: journey J2 via ui: HSI PhD lab: example open, data, design, multi-seed compare, figure, vendor add, git init, clone, run with python -I without DLNet

Reason: exit 1, expected 0; output does not match /JOURNEY_J2_UI DONE ok=\d+ bad=0/

```
JOURNEY_J2_UI HSI PhD lab: example -> data -> design -> multi-seed -> figure -> vendor -> git -> clone -> python -I
1. example open [setup (same for every entry)]
  [ok] example list answers
  [ok] example list names at least one example
  note: this release has no built-in hsi/ example; opening the first example instead
  [ok] example open tabular/sample_classification
  [ok] the project is in the workspace
2. HSI scene [setup (same for every entry)]
  [ok] an HSI scene is in the workspace
3. design seed 1 [dashboard /api/command design]
  [ok] design seed 1
4. design seed 2 (multi-seed) [dashboard /api/command design]
  [ok] design seed 2 (multi-seed)
5. compare the seeds [custom step through ui]
  [ok] runs/h1 has a Top-K
  [ok] runs/h2 has a Top-K
  seeds 1 and 2 designed on the same scene; both leaderboards exist and are compared by `dlnet latex`/plot
6. figure [custom step through ui]
  [ok] a plot that reads a run exists
  [ok] plot show ranking_bars
7. vendor add [dashboard /api/command vendor]
  [ok] vendor add
8. git init [setup (same for every entry)]
  [FAIL] git init: command not found: git
JOURNEY_J2_UI DONE ok=12 bad=1
```

## FAIL J-J7-cli: journey J7 via cli: uninstall, reinstall, the workspace stays intact

Reason: exit 127, expected 0; output does not match /JOURNEY_J7_CLI DONE ok=\d+ bad=0/

```
bash: line 12: dlnet: command not found
```

## FAIL J-J7-mcp-http: journey J7 via mcp-http: uninstall, reinstall, the workspace stays intact

Reason: exit 127, expected 0; output does not match /JOURNEY_J7_MCP_HTTP DONE ok=\d+ bad=0/

```
bash: line 12: dlnet: command not found
```

## FAIL J-J7-mcp-stdio: journey J7 via mcp-stdio: uninstall, reinstall, the workspace stays intact

Reason: exit 127, expected 0; output does not match /JOURNEY_J7_MCP_STDIO DONE ok=\d+ bad=0/

```
bash: line 12: dlnet: command not found
```

## FAIL J-J7-ui: journey J7 via ui: uninstall, reinstall, the workspace stays intact

Reason: exit 127, expected 0; output does not match /JOURNEY_J7_UI DONE ok=\d+ bad=0/

```
bash: line 12: dlnet: command not found
```

## FAIL J-J8-cli: journey J8 via cli: project and git: project new, commit, experiment worktree, project check

Reason: exit 1, expected 0; output does not match /JOURNEY_J8_CLI DONE ok=\d+ bad=0/

```
JOURNEY_J8_CLI project/git: project new -> commit -> experiment worktree -> project check
1. project new [dlnet project]
  [FAIL] project new: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

JOURNEY_J8_CLI DONE ok=0 bad=1
```

## FAIL J-J8-ui: journey J8 via ui: project and git: project new, commit, experiment worktree, project check

Reason: exit 1, expected 0; output does not match /JOURNEY_J8_UI DONE ok=\d+ bad=0/

```
JOURNEY_J8_UI project/git: project new -> commit -> experiment worktree -> project check
1. project new [dashboard /api/command project]
  [FAIL] project new: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

JOURNEY_J8_UI DONE ok=0 bad=1
```

## FAIL J-J9-cli: journey J9 via cli: MLflow: mlflow set, trials record epochs, params and artifacts; server lost mid-run, mlflow sync completes it

Reason: exit 1, expected 0; output does not match /JOURNEY_J9_CLI DONE ok=\d+ bad=0/

```
JOURNEY_J9_CLI MLflow: set -> trials record -> server lost mid-run -> sync completes
1. scripted MLflow server, a design, dlnet mlflow set [setup (same for every entry)]
  [FAIL] the scripted MLflow server is up: 
JOURNEY_J9_CLI DONE ok=0 bad=1
```

## FAIL J-J9-mcp-http: journey J9 via mcp-http: MLflow: mlflow set, trials record epochs, params and artifacts; server lost mid-run, mlflow sync completes it

Reason: exit 1, expected 0; output does not match /JOURNEY_J9_MCP_HTTP DONE ok=\d+ bad=0/

```
JOURNEY_J9_MCP_HTTP MLflow: set -> trials record -> server lost mid-run -> sync completes
1. scripted MLflow server, a design, dlnet mlflow set [setup (same for every entry)]
  [FAIL] the scripted MLflow server is up: 
JOURNEY_J9_MCP_HTTP DONE ok=0 bad=1
```

## FAIL J-J9-mcp-stdio: journey J9 via mcp-stdio: MLflow: mlflow set, trials record epochs, params and artifacts; server lost mid-run, mlflow sync completes it

Reason: exit 1, expected 0; output does not match /JOURNEY_J9_MCP_STDIO DONE ok=\d+ bad=0/

```
JOURNEY_J9_MCP_STDIO MLflow: set -> trials record -> server lost mid-run -> sync completes
1. scripted MLflow server, a design, dlnet mlflow set [setup (same for every entry)]
  [FAIL] the scripted MLflow server is up: 
JOURNEY_J9_MCP_STDIO DONE ok=0 bad=1
```

## FAIL J-J9-ui: journey J9 via ui: MLflow: mlflow set, trials record epochs, params and artifacts; server lost mid-run, mlflow sync completes it

Reason: exit 1, expected 0; output does not match /JOURNEY_J9_UI DONE ok=\d+ bad=0/

```
JOURNEY_J9_UI MLflow: set -> trials record -> server lost mid-run -> sync completes
1. scripted MLflow server, a design, dlnet mlflow set [setup (same for every entry)]
  [FAIL] the scripted MLflow server is up: 
JOURNEY_J9_UI DONE ok=0 bad=1
```

## FAIL PW-071: cli example-open on tab-binary, failure gh-missing, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-072: cli project-new on tab-binary, failure gh-not-signed-in, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-073: cli git-commit on tab-binary, failure git-conflict, path xdg-config

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-166: cli mlflow-set on tab-binary, failure none, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-55690:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-167: cli mlflow-status on tab-binary, failure none, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-55820:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-169: cli project-check on tab-binary, failure none, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-172: cli worktree-add on tab-binary, failure none, path absolute

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-188: mcp-stdio mlflow-status on tab-binary, failure none, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-57812:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-206: ui mlflow-status on tab-binary, failure none, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-59147:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-226: cli example-open on tab-binary, failure gh-missing, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-227: cli example-open on tab-binary, failure gh-missing, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-228: cli project-new on tab-binary, failure gh-missing, path relative

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-229: cli project-new on tab-binary, failure gh-missing, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-230: cli example-open on tab-binary, failure gh-missing, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('not installed'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-231: cli example-open on tab-binary, failure gh-not-signed-in, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-232: cli project-new on tab-binary, failure gh-not-signed-in, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-233: cli project-new on tab-binary, failure gh-not-signed-in, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-234: cli example-open on tab-binary, failure gh-not-signed-in, path relative

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-235: cli project-new on tab-binary, failure gh-not-signed-in, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL Fail: the refusal does not say what is wrong with gh ('log'): dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-236: cli git-commit on tab-binary, failure git-conflict, path absolute

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-237: cli git-commit on tab-binary, failure git-conflict, path home-unset

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-238: cli git-commit on tab-binary, failure git-conflict, path non-ascii

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-239: cli git-commit on tab-binary, failure git-conflict, path other-cwd

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-240: cli git-commit on tab-binary, failure git-conflict, path spaces

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-299: cli git-commit on tab-binary, failure none, path relative

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-302: cli mlflow-set on tab-binary, failure none, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-73725:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-303: cli mlflow-set on tab-binary, failure none, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-73874:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-304: cli mlflow-set on tab-binary, failure none, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-73972:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-305: cli mlflow-set on tab-binary, failure none, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-74174:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-306: cli mlflow-set on tab-binary, failure none, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-74272:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-307: cli mlflow-status on tab-binary, failure none, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-74503:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-308: cli mlflow-status on tab-binary, failure none, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-74567:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-309: cli mlflow-status on tab-binary, failure none, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/fake_mlflow.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 508, in main
  File "dlnet/cli.py", line 591, in _main
  File "dlnet/cli.py", line 47, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/row.py", line 779, in <module>
    sys.exit(main())
             ^^^^^^
  File "/tmp/dlnet-qa-support/row.py", line 737, in main
    row_extra.prepare(ctx)
  File "/tmp/dlnet-qa-support/row_extra.py", line 189, in prepare
    ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
                                         ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^
IndexError: list index out of range
[PYI-74666:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-318: cli project-check on tab-binary, failure none, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-319: cli project-check on tab-binary, failure none, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-320: cli project-check on tab-binary, failure none, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-321: cli project-check on tab-binary, failure none, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-322: cli project-check on tab-binary, failure none, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not create the project to check: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-323: cli project-new on tab-binary, failure none, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=2
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

ROW FAIL Fail: cli project-new [none]: failed: dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-340: cli worktree-add on tab-binary, failure none, path home-unset

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-341: cli worktree-add on tab-binary, failure none, path non-ascii

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-342: cli worktree-add on tab-binary, failure none, path other-cwd

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-343: cli worktree-add on tab-binary, failure none, path spaces

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL PW-344: cli worktree-add on tab-binary, failure none, path xdg-config

Reason: exit 2, expected 0; output does not match /ROW (PASS|SKIP)/

```
dlnet: error: file not found: git
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]
```

## FAIL UI-http: dashboard over HTTP: pages, assets, every endpoint, every form, tokens and Host checks

Reason: exit 1, expected 0; output does not match /UI_HTTP DONE ok=\d+ bad=0/

```
OK a foreign Origin is refused
OK path traversal is refused
OK path traversal on /files is refused
OK en.json is English only
OK ui:state:chat.empty
OK ui:state:common.loading
OK ui:state:error.expired
OK ui:state:error.offline
OK ui:state:error.retry
OK ui:state:error.server
OK ui:state:error.title
OK ui:state:files.empty
OK ui:state:jobs.empty
OK ui:state:lab.empty
OK ui:state:models.empty
OK ui:state:notfound.home
OK ui:state:notfound.lead
OK ui:state:notfound.results
OK ui:state:notfound.title
OK ui:state:notfound.toolbox
OK ui:state:runs.empty
OK ui:state:status.empty
OK ui:state:sweep.empty
OK no traceback in the server log
UI_HTTP DONE ok=187 bad=23
```

## FAIL J-J11-cli: journey J11 via cli: next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, doctor clean, a busy port names its holder

Reason: exit 1, expected 0; output does not match /JOURNEY_J11_CLI DONE ok=\d+ bad=0/

```
JOURNEY_J11_CLI next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, a busy port is named
1. a stand-in for LeafGit listens on 8765 [setup (same for every entry)]
  [FAIL] a stand-in for LeafGit holds 8765: 
JOURNEY_J11_CLI DONE ok=0 bad=1
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/port_holder.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
```

## FAIL J-J11-mcp-http: journey J11 via mcp-http: next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, doctor clean, a busy port names its holder

Reason: exit 1, expected 0; output does not match /JOURNEY_J11_MCP_HTTP DONE ok=\d+ bad=0/

```
JOURNEY_J11_MCP_HTTP next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, a busy port is named
1. a stand-in for LeafGit listens on 8765 [setup (same for every entry)]
  [FAIL] a stand-in for LeafGit holds 8765: 
JOURNEY_J11_MCP_HTTP DONE ok=0 bad=1
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/port_holder.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
```

## FAIL J-J11-ui: journey J11 via ui: next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, doctor clean, a busy port names its holder

Reason: exit 1, expected 0; output does not match /JOURNEY_J11_UI DONE ok=\d+ bad=0/

```
JOURNEY_J11_UI next to LeafGit: something on 8765, dlnet ui on 8780, dlnet serve on 8781, a busy port is named
1. a stand-in for LeafGit listens on 8765 [setup (same for every entry)]
  [FAIL] a stand-in for LeafGit holds 8765: 
JOURNEY_J11_UI DONE ok=0 bad=1
usage: dlnet [-h] [--version] <command> ...
dlnet: error: argument <command>: invalid choice: '/tmp/dlnet-qa-support/port_holder.py' (choose from quickstart, doctor, info, completion, selfcheck, unfold, gan, serve, mcp, chat, toolbox, vendor, project, git, worktree, github, version, plot, mlflow, trials, sweep, env, update, uninstall, start, colab, plugins, skills, example, advise, ide, ui, zoo, run-script, notebook, paper, standalone, design, plan, latex)
```
