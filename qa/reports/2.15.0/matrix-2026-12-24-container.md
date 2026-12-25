# QA matrix run - DLNet 2.15.0 on container

Date: 2026-12-24  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.15.0  

Totals: 499 PASS, 3 FAIL, 19 SKIPPED, 46 NOT RUN, 2 PENDING, 0 UNEXPECTED PASS

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CHAT-drive-keyboard | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CHAT-drive-mouse | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CLI-advise | CLI | automated | PASS | 14s |
| CLI-chat | CLI | automated | PASS | 27s |
| CLI-colab | CLI | automated | PASS | 20s |
| CLI-completion | CLI | automated | PASS | 5s |
| CLI-design | CLI | automated | PASS | 133s |
| CLI-dlnet | CLI | automated | PASS | 6s |
| CLI-doctor | CLI | automated | PASS | 8s |
| CLI-env | CLI | automated | PASS | 14s |
| CLI-example | CLI | automated | PASS | 26s |
| CLI-exp | CLI | automated | PASS | 48s |
| CLI-gan | CLI | automated | PASS | 27s |
| CLI-git | CLI | automated | PASS | 43s |
| CLI-github | CLI | automated | PASS | 30s |
| CLI-ide | CLI | automated | PASS | 12s |
| CLI-info | CLI | automated | PASS | 6s |
| CLI-latex | CLI | automated | PASS | 11s |
| CLI-mcp | CLI | automated | PASS | 41s |
| CLI-mlflow | CLI | automated | PASS | 18s |
| CLI-notebook | CLI | automated | PASS | 15s |
| CLI-paper | CLI | automated | PASS | 23s |
| CLI-plan | CLI | automated | PASS | 123s |
| CLI-plot | CLI | automated | PASS | 10s |
| CLI-plugins | CLI | automated | PASS | 4s |
| CLI-project | CLI | automated | PASS | 25s |
| CLI-quickstart | CLI | automated | PASS | 4s |
| CLI-run-script | CLI | automated | PASS | 6s |
| CLI-selfcheck | CLI | automated | PASS | 3s |
| CLI-serve | CLI | automated | PASS | 31s |
| CLI-skills | CLI | automated | PASS | 10s |
| CLI-standalone | CLI | automated | PASS | 5s |
| CLI-start | CLI | automated | PASS | 13s |
| CLI-study | CLI | automated | PASS | 45s |
| CLI-sweep | CLI | automated | PASS | 31s |
| CLI-toolbox | CLI | automated | PASS | 14s |
| CLI-trials | CLI | automated | PASS | 59s |
| CLI-ui | CLI | automated | PASS | 15s |
| CLI-unfold | CLI | automated | PASS | 32s |
| CLI-uninstall | CLI | automated | PASS | 18s |
| CLI-update | CLI | automated | PASS | 11s |
| CLI-vendor | CLI | automated | PASS | 13s |
| CLI-version | CLI | automated | PASS | 15s |
| CLI-worktree | CLI | automated | PASS | 13s |
| CLI-zoo | CLI | automated | PASS | 4s |
| CLIENT-antigravity | CLIENT | automated | PASS | 14s |
| CLIENT-claude | CLIENT | automated | PASS | 14s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 14s |
| CLIENT-codex | CLIENT | automated | PASS | 13s |
| CLIENT-cursor | CLIENT | automated | PASS | 13s |
| CLIENT-gemini | CLIENT | automated | PASS | 14s |
| CLIENT-vscode | CLIENT | automated | PASS | 13s |
| DD-gan | DD | automated | PASS | 4s |
| DD-graph | DD | automated | PASS | 9s |
| DD-hsi | DD | automated | PASS | 33s |
| DD-hsi-block-split | DD | automated | PASS | 29s |
| DD-hsi-sr | DD | automated | PASS | 17s |
| DD-image | DD | automated | PASS | 23s |
| DD-reconstruction | DD | automated | PASS | 10s |
| DD-recsys | DD | automated | PASS | 12s |
| DD-segmentation | DD | automated | PASS | 21s |
| DD-tab-binary | DD | automated | PASS | 10s |
| DD-tab-categorical | DD | automated | PASS | 10s |
| DD-tab-dup-columns | DD | automated | PASS | 10s |
| DD-tab-idcol | DD | automated | PASS | 10s |
| DD-tab-large | DD | automated | PASS | 12s |
| DD-tab-missing | DD | automated | PASS | 10s |
| DD-tab-multiclass | DD | automated | PASS | 9s |
| DD-tab-regression | DD | automated | PASS | 10s |
| DD-tab-tiny | DD | automated | PASS | 9s |
| DD-timeseries | DD | automated | PASS | 31s |
| EO-cli-design | EO | automated | PASS | 9s |
| EO-cli-example-check | EO | automated | PASS | 7s |
| EO-cli-example-open | EO | automated | PASS | 5s |
| EO-cli-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-cli-git-commit | EO | automated | PASS | 5s |
| EO-cli-git-missing | EO | automated | PASS | 26s |
| EO-cli-ide-start | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| EO-cli-mlflow-set | EO | automated | PASS | 8s |
| EO-cli-mlflow-status | EO | automated | PASS | 9s |
| EO-cli-notebook | EO | automated | PASS | 19s |
| EO-cli-paper-check | EO | automated | PASS | 5s |
| EO-cli-plan | EO | automated | PASS | 12s |
| EO-cli-plot | EO | automated | PASS | 7s |
| EO-cli-project-check | EO | automated | PASS | 9s |
| EO-cli-project-new | EO | automated | PASS | 7s |
| EO-cli-report | EO | automated | PASS | 30s |
| EO-cli-standalone | EO | automated | PASS | 19s |
| EO-cli-sweep | EO | automated | PASS | 18s |
| EO-cli-toolbox-doc | EO | automated | PASS | 9s |
| EO-cli-trial | EO | automated | PASS | 26s |
| EO-cli-vendor-add | EO | automated | PASS | 9s |
| EO-cli-vendor-check | EO | automated | PASS | 12s |
| EO-cli-worktree-add | EO | automated | PASS | 8s |
| EO-mcp-http-check-spec | EO | automated | PASS | 7s |
| EO-mcp-http-design | EO | automated | PASS | 13s |
| EO-mcp-http-example-check | EO | automated | PASS | 6s |
| EO-mcp-http-example-open | EO | automated | PASS | 5s |
| EO-mcp-http-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-mcp-http-explain | EO | automated | PASS | 24s |
| EO-mcp-http-export | EO | automated | PASS | 21s |
| EO-mcp-http-mlflow-status | EO | automated | PASS | 8s |
| EO-mcp-http-paper-check | EO | automated | PASS | 6s |
| EO-mcp-http-plan | EO | automated | PASS | 10s |
| EO-mcp-http-report | EO | automated | PASS | 22s |
| EO-mcp-http-sweep | EO | automated | PASS | 17s |
| EO-mcp-http-toolbox-doc | EO | automated | PASS | 6s |
| EO-mcp-http-trial | EO | automated | PASS | 22s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 7s |
| EO-mcp-stdio-design | EO | automated | PASS | 14s |
| EO-mcp-stdio-example-check | EO | automated | PASS | 6s |
| EO-mcp-stdio-example-open | EO | automated | PASS | 5s |
| EO-mcp-stdio-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-mcp-stdio-explain | EO | automated | PASS | 23s |
| EO-mcp-stdio-export | EO | automated | PASS | 21s |
| EO-mcp-stdio-mlflow-status | EO | automated | PASS | 8s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 5s |
| EO-mcp-stdio-plan | EO | automated | PASS | 10s |
| EO-mcp-stdio-report | EO | automated | PASS | 20s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 17s |
| EO-mcp-stdio-toolbox-doc | EO | automated | PASS | 6s |
| EO-mcp-stdio-trial | EO | automated | PASS | 20s |
| EO-ui-check-spec | EO | automated | PASS | 6s |
| EO-ui-design | EO | automated | PASS | 11s |
| EO-ui-example-check | EO | automated | PASS | 8s |
| EO-ui-example-open | EO | automated | PASS | 7s |
| EO-ui-example-run | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| EO-ui-explain | EO | automated | PASS | 25s |
| EO-ui-export | EO | automated | PASS | 24s |
| EO-ui-git-commit | EO | automated | PASS | 7s |
| EO-ui-ide-start | EO | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| EO-ui-mlflow-set | EO | automated | PASS | 13s |
| EO-ui-mlflow-status | EO | automated | PASS | 13s |
| EO-ui-paper-check | EO | automated | PASS | 6s |
| EO-ui-plan | EO | automated | PASS | 10s |
| EO-ui-plot | EO | automated | PASS | 7s |
| EO-ui-project-check | EO | automated | PASS | 8s |
| EO-ui-project-new | EO | automated | PASS | 7s |
| EO-ui-report | EO | automated | PASS | 22s |
| EO-ui-sweep | EO | automated | PASS | 18s |
| EO-ui-toolbox-doc | EO | automated | PASS | 8s |
| EO-ui-trial | EO | automated | PASS | 22s |
| EO-ui-vendor-add | EO | automated | PASS | 9s |
| EO-ui-vendor-check | EO | automated | PASS | 11s |
| EO-ui-worktree-add | EO | automated | PASS | 9s |
| J-J1-cli | J | automated | PASS | 28s |
| J-J1-mcp-http | J | automated | PASS | 30s |
| J-J1-mcp-stdio | J | automated | PASS | 30s |
| J-J1-ui | J | automated | PASS | 34s |
| J-J10-cli | J | automated | PASS | 26s |
| J-J10-mcp-http | J | automated | PASS | 16s |
| J-J10-mcp-stdio | J | automated | PASS | 15s |
| J-J10-ui | J | automated | PASS | 14s |
| J-J2-cli | J | automated | PASS | 82s |
| J-J2-ui | J | automated | PASS | 83s |
| J-J3-cli | J | automated | PASS | 30s |
| J-J3-mcp-http | J | automated | PASS | 29s |
| J-J3-mcp-stdio | J | automated | PASS | 34s |
| J-J3-ui | J | automated | FAIL | exit 1, expected 0; output does not match /JOURNEY_J3_UI DONE ok=\d+ bad=0/ |
| J-J4-cli | J | automated | PASS | 74s |
| J-J4-ui | J | automated | PASS | 69s |
| J-J5-mcp-http | J | agent | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| J-J5-mcp-stdio | J | agent | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| J-J6-cli | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-mcp-http | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-mcp-stdio | J | automated | SKIPPED | run with --upgrade-from X |
| J-J6-ui | J | automated | SKIPPED | run with --upgrade-from X |
| J-J7-cli | J | automated | PASS | 91s |
| J-J7-mcp-http | J | automated | PASS | 82s |
| J-J7-mcp-stdio | J | automated | PASS | 112s |
| J-J7-ui | J | automated | PASS | 65s |
| J-J8-cli | J | automated | PASS | 7s |
| J-J8-github | J | human | NOT RUN | human tier: needs a signed-in `gh` and creates and deletes a repository on the owner's account |
| J-J8-ui | J | automated | PASS | 11s |
| J-J9-cli | J | automated | PASS | 29s |
| J-J9-mcp-http | J | automated | PASS | 32s |
| J-J9-mcp-stdio | J | automated | PASS | 32s |
| J-J9-ui | J | automated | PASS | 39s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 53s |
| LC-deb-install | LC | automated | PASS | 19s |
| LC-deb-reinstall | LC | automated | PASS | 35s |
| LC-deb-uninstall | LC | automated | PASS | 24s |
| LC-deb-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-deb-upgrade-workspace | LC | automated | PASS | 36s |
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
| LC-rpm-first-run | LC | automated | PASS | 60s |
| LC-rpm-install | LC | automated | PASS | 38s |
| LC-rpm-reinstall | LC | automated | PASS | 103s |
| LC-rpm-uninstall | LC | automated | PASS | 37s |
| LC-rpm-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 71s |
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
| MCP-http-open | MCP | automated | PASS | 6s |
| MCP-http-token | MCP | automated | PASS | 5s |
| MCP-stdio | MCP | automated | PASS | 41s |
| NET-advisor | NET | automated | SKIPPED | no network from the target (github.com:443) |
| NET-env-plan | NET | automated | SKIPPED | no network from the target (github.com:443) |
| NET-fetch | NET | automated | SKIPPED | no network from the target (github.com:443) |
| NET-paper-import | NET | automated | SKIPPED | no network from the target (github.com:443) |
| NET-update | NET | automated | SKIPPED | no network from the target (github.com:443) |
| OPS-advisor | OPS | automated | PASS | 34s |
| OPS-basics | OPS | automated | PASS | 95s |
| OPS-chat | OPS | automated | PASS | 10s |
| OPS-colab | OPS | automated | PASS | 9s |
| OPS-env | OPS | automated | PASS | 14s |
| OPS-paper | OPS | automated | PASS | 18s |
| OPS-sweep | OPS | automated | PASS | 52s |
| OPS-trials | OPS | automated | PASS | 376s |
| OPS-unfold | OPS | automated | PASS | 7s |
| OPS-uninstall | OPS | automated | PASS | 31s |
| PW-001 | PW | automated | PASS | 6s |
| PW-003 | PW | automated | PASS | 17s |
| PW-004 | PW | automated | PASS | 31s |
| PW-005 | PW | automated | PASS | 32s |
| PW-006 | PW | automated | PASS | 30s |
| PW-007 | PW | automated | PASS | 30s |
| PW-009 | PW | automated | PASS | 15s |
| PW-013 | PW | automated | PASS | 15s |
| PW-015 | PW | automated | PASS | 6s |
| PW-017 | PW | automated | PASS | 59s |
| PW-018 | PW | automated | PASS | 56s |
| PW-019 | PW | automated | PASS | 57s |
| PW-020 | PW | automated | PASS | 48s |
| PW-021 | PW | automated | PASS | 43s |
| PW-022 | PW | automated | PASS | 4s |
| PW-024 | PW | automated | PASS | 38s |
| PW-025 | PW | automated | PASS | 39s |
| PW-026 | PW | automated | PASS | 42s |
| PW-027 | PW | automated | PASS | 37s |
| PW-028 | PW | automated | PASS | 34s |
| PW-029 | PW | automated | PASS | 3s |
| PW-031 | PW | automated | PASS | 22s |
| PW-032 | PW | automated | PASS | 21s |
| PW-033 | PW | automated | PASS | 23s |
| PW-034 | PW | automated | PASS | 20s |
| PW-035 | PW | automated | PASS | 44s |
| PW-036 | PW | automated | PASS | 40s |
| PW-037 | PW | automated | PASS | 64s |
| PW-039 | PW | automated | PASS | 76s |
| PW-040 | PW | automated | PASS | 76s |
| PW-041 | PW | automated | PASS | 13s |
| PW-042 | PW | automated | PASS | 62s |
| PW-043 | PW | automated | PASS | 53s |
| PW-044 | PW | automated | PASS | 48s |
| PW-045 | PW | automated | PASS | 36s |
| PW-046 | PW | automated | PASS | 3s |
| PW-048 | PW | automated | PASS | 10s |
| PW-049 | PW | automated | PASS | 10s |
| PW-050 | PW | automated | PASS | 8s |
| PW-051 | PW | automated | PASS | 9s |
| PW-052 | PW | automated | PASS | 8s |
| PW-053 | PW | automated | PASS | 3s |
| PW-055 | PW | automated | PASS | 11s |
| PW-056 | PW | automated | PASS | 11s |
| PW-057 | PW | automated | PASS | 10s |
| PW-058 | PW | automated | PASS | 10s |
| PW-059 | PW | automated | PASS | 10s |
| PW-060 | PW | automated | PASS | 4s |
| PW-062 | PW | automated | PASS | 18s |
| PW-063 | PW | automated | PASS | 18s |
| PW-064 | PW | automated | PASS | 17s |
| PW-065 | PW | automated | PASS | 17s |
| PW-066 | PW | automated | PASS | 17s |
| PW-068 | PW | automated | PASS | 25s |
| PW-070 | PW | automated | PASS | 17s |
| PW-071 | PW | automated | PASS | 5s |
| PW-072 | PW | automated | PASS | 5s |
| PW-073 | PW | automated | PASS | 5s |
| PW-074 | PW | automated | PASS | 5s |
| PW-075 | PW | automated | PASS | 7s |
| PW-076 | PW | automated | PASS | 10s |
| PW-077 | PW | automated | PASS | 3s |
| PW-080 | PW | automated | PASS | 6s |
| PW-081 | PW | automated | PASS | 11s |
| PW-082 | PW | automated | PASS | 21s |
| PW-086 | PW | automated | PASS | 30s |
| PW-088 | PW | automated | PASS | 10s |
| PW-089 | PW | automated | PASS | 5s |
| PW-091 | PW | automated | PASS | 5s |
| PW-092 | PW | automated | PASS | 14s |
| PW-093 | PW | automated | PASS | 12s |
| PW-095 | PW | automated | PASS | 4s |
| PW-096 | PW | automated | PASS | 3s |
| PW-097 | PW | automated | PASS | 3s |
| PW-099 | PW | automated | PASS | 11s |
| PW-100 | PW | automated | PASS | 11s |
| PW-101 | PW | automated | PASS | 10s |
| PW-102 | PW | automated | PASS | 10s |
| PW-103 | PW | automated | PASS | 10s |
| PW-104 | PW | automated | PASS | 4s |
| PW-106 | PW | automated | PASS | 12s |
| PW-107 | PW | automated | PASS | 12s |
| PW-108 | PW | automated | PASS | 10s |
| PW-109 | PW | automated | PASS | 10s |
| PW-110 | PW | automated | PASS | 10s |
| PW-111 | PW | automated | PASS | 4s |
| PW-113 | PW | automated | PASS | 18s |
| PW-114 | PW | automated | PASS | 17s |
| PW-115 | PW | automated | PASS | 17s |
| PW-116 | PW | automated | PASS | 13s |
| PW-117 | PW | automated | PASS | 14s |
| PW-118 | PW | automated | PASS | 4s |
| PW-120 | PW | automated | PASS | 12s |
| PW-121 | PW | automated | PASS | 14s |
| PW-122 | PW | automated | PASS | 12s |
| PW-123 | PW | automated | PASS | 13s |
| PW-124 | PW | automated | PASS | 15s |
| PW-125 | PW | automated | PASS | 7s |
| PW-127 | PW | automated | PASS | 33s |
| PW-128 | PW | automated | PASS | 33s |
| PW-129 | PW | automated | PASS | 7s |
| PW-131 | PW | automated | PASS | 49s |
| PW-132 | PW | automated | PASS | 28s |
| PW-134 | PW | automated | PASS | 19s |
| PW-135 | PW | automated | PASS | 12s |
| PW-137 | PW | automated | PASS | 5s |
| PW-139 | PW | automated | PASS | 4s |
| PW-140 | PW | automated | PASS | 10s |
| PW-141 | PW | automated | PASS | 14s |
| PW-142 | PW | automated | PASS | 16s |
| PW-143 | PW | automated | PASS | 13s |
| PW-146 | PW | automated | PASS | 44s |
| PW-147 | PW | automated | PASS | 22s |
| PW-150 | PW | automated | PASS | 6s |
| PW-151 | PW | automated | PASS | 4s |
| PW-153 | PW | automated | PASS | 13s |
| PW-154 | PW | automated | PASS | 12s |
| PW-155 | PW | automated | PASS | 16s |
| PW-156 | PW | automated | PASS | 15s |
| PW-157 | PW | automated | PASS | 13s |
| PW-158 | PW | automated | PASS | 5s |
| PW-160 | PW | automated | PASS | 58s |
| PW-161 | PW | automated | PASS | 53s |
| PW-162 | PW | automated | PASS | 47s |
| PW-163 | PW | automated | PASS | 37s |
| PW-164 | PW | automated | PASS | 36s |
| PW-165 | PW | automated | PASS | 8s |
| PW-166 | PW | automated | PASS | 10s |
| PW-167 | PW | automated | PASS | 11s |
| PW-168 | PW | automated | PASS | 6s |
| PW-169 | PW | automated | PASS | 8s |
| PW-170 | PW | automated | PASS | 6s |
| PW-171 | PW | automated | PASS | 7s |
| PW-172 | PW | automated | PASS | 6s |
| PW-173 | PW | automated | PASS | 6s |
| PW-175 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| PW-177 | PW | automated | PASS | 7s |
| PW-180 | PW | automated | PASS | 22s |
| PW-184 | PW | automated | PASS | 8s |
| PW-185 | PW | automated | PASS | 6s |
| PW-186 | PW | automated | PASS | 6s |
| PW-187 | PW | automated | PASS | 21s |
| PW-188 | PW | automated | PASS | 13s |
| PW-190 | PW | automated | PASS | 29s |
| PW-191 | PW | automated | PASS | 8s |
| PW-192 | PW | automated | PASS | 10s |
| PW-197 | PW | automated | PASS | 17s |
| PW-198 | PW | automated | PASS | 21s |
| PW-199 | PW | automated | PASS | 27s |
| PW-203 | PW | automated | PASS | 18s |
| PW-206 | PW | automated | PASS | 25s |
| PW-209 | PW | automated | PASS | 28s |
| PW-210 | PW | automated | PASS | 15s |
| PW-212 | PW | automated | PASS | 19s |
| PW-214 | PW | automated | PASS | 4s |
| PW-215 | PW | automated | PASS | 4s |
| PW-216 | PW | automated | PASS | 18s |
| PW-217 | PW | automated | PASS | 13s |
| PW-218 | PW | automated | PASS | 13s |
| PW-219 | PW | automated | PASS | 13s |
| PW-220 | PW | automated | PASS | 12s |
| PW-221 | PW | automated | PASS | 13s |
| PW-222 | PW | automated | PASS | 12s |
| PW-223 | PW | automated | PASS | 13s |
| PW-224 | PW | automated | PASS | 13s |
| PW-225 | PW | automated | PASS | 9s |
| PW-226 | PW | automated | PASS | 11s |
| PW-227 | PW | automated | PASS | 8s |
| PW-228 | PW | automated | PASS | 7s |
| PW-229 | PW | automated | PASS | 6s |
| PW-230 | PW | automated | PASS | 7s |
| PW-231 | PW | automated | PASS | 7s |
| PW-232 | PW | automated | PASS | 6s |
| PW-233 | PW | automated | PASS | 7s |
| PW-234 | PW | automated | PASS | 6s |
| PW-235 | PW | automated | PASS | 7s |
| PW-236 | PW | automated | PASS | 9s |
| PW-237 | PW | automated | PASS | 9s |
| PW-238 | PW | automated | PASS | 9s |
| PW-239 | PW | automated | PASS | 7s |
| PW-240 | PW | automated | PASS | 6s |
| PW-241 | PW | automated | PASS | 6s |
| PW-242 | PW | automated | PASS | 7s |
| PW-243 | PW | automated | PASS | 7s |
| PW-244 | PW | automated | PASS | 6s |
| PW-245 | PW | automated | PASS | 7s |
| PW-246 | PW | automated | PASS | 9s |
| PW-247 | PW | automated | PASS | 9s |
| PW-248 | PW | automated | PASS | 9s |
| PW-249 | PW | automated | PASS | 11s |
| PW-250 | PW | automated | PASS | 11s |
| PW-251 | PW | automated | PASS | 11s |
| PW-252 | PW | automated | PASS | 11s |
| PW-253 | PW | automated | PASS | 11s |
| PW-254 | PW | automated | PASS | 10s |
| PW-255 | PW | automated | PASS | 11s |
| PW-256 | PW | automated | PASS | 18s |
| PW-257 | PW | automated | PASS | 17s |
| PW-258 | PW | automated | PASS | 11s |
| PW-259 | PW | automated | PASS | 10s |
| PW-263 | PW | automated | PASS | 23s |
| PW-264 | PW | automated | PASS | 23s |
| PW-265 | PW | automated | PASS | 23s |
| PW-266 | PW | automated | PASS | 22s |
| PW-267 | PW | automated | PASS | 21s |
| PW-268 | PW | automated | PASS | 22s |
| PW-269 | PW | automated | PASS | 34s |
| PW-270 | PW | automated | PASS | 31s |
| PW-271 | PW | automated | PASS | 36s |
| PW-272 | PW | automated | PASS | 54s |
| PW-273 | PW | automated | PASS | 60s |
| PW-277 | PW | automated | PASS | 23s |
| PW-278 | PW | automated | PASS | 21s |
| PW-279 | PW | automated | PASS | 22s |
| PW-280 | PW | automated | PASS | 22s |
| PW-281 | PW | automated | PASS | 21s |
| PW-282 | PW | automated | PASS | 12s |
| PW-283 | PW | automated | PASS | 10s |
| PW-284 | PW | automated | PASS | 9s |
| PW-285 | PW | automated | PASS | 10s |
| PW-286 | PW | automated | PASS | 11s |
| PW-287 | PW | automated | PASS | 18s |
| PW-288 | PW | automated | PASS | 17s |
| PW-289 | PW | automated | PASS | 21s |
| PW-290 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP the notebook extras (nbclient, nbformat) are not installed in the target |
| PW-291 | PW | automated | PASS | 56s |
| PW-292 | PW | automated | PASS | 70s |
| PW-293 | PW | automated | PASS | 28s |
| PW-294 | PW | automated | PASS | 25s |
| PW-295 | PW | automated | PASS | 43s |
| PW-296 | PW | automated | PASS | 27s |
| PW-297 | PW | automated | PASS | 25s |
| PW-298 | PW | automated | PASS | 25s |
| PW-299 | PW | automated | PASS | 7s |
| PW-300 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP no openvscode-server / code-server in the target: nothing to start |
| PW-301 | PW | automated | PASS | 9s |
| PW-302 | PW | automated | PASS | 11s |
| PW-303 | PW | automated | PASS | 11s |
| PW-304 | PW | automated | PASS | 12s |
| PW-305 | PW | automated | PASS | 13s |
| PW-306 | PW | automated | PASS | 15s |
| PW-307 | PW | automated | PASS | 16s |
| PW-308 | PW | automated | PASS | 13s |
| PW-309 | PW | automated | PASS | 16s |
| PW-310 | PW | automated | PASS | 23s |
| PW-311 | PW | automated | PASS | 22s |
| PW-312 | PW | automated | PASS | 9s |
| PW-313 | PW | automated | PASS | 11s |
| PW-314 | PW | automated | PASS | 11s |
| PW-315 | PW | automated | PASS | 10s |
| PW-316 | PW | automated | PASS | 7s |
| PW-317 | PW | automated | PASS | 7s |
| PW-318 | PW | automated | PASS | 9s |
| PW-319 | PW | automated | PASS | 8s |
| PW-320 | PW | automated | PASS | 8s |
| PW-321 | PW | automated | PASS | 7s |
| PW-322 | PW | automated | PASS | 7s |
| PW-323 | PW | automated | PASS | 6s |
| PW-324 | PW | automated | PASS | 24s |
| PW-325 | PW | automated | PASS | 23s |
| PW-326 | PW | automated | PASS | 33s |
| PW-327 | PW | automated | PASS | 18s |
| PW-328 | PW | automated | PASS | 18s |
| PW-329 | PW | automated | PASS | 19s |
| PW-330 | PW | automated | PASS | 6s |
| PW-331 | PW | automated | PASS | 6s |
| PW-332 | PW | automated | PASS | 7s |
| PW-333 | PW | automated | PASS | 24s |
| PW-334 | PW | automated | PASS | 6s |
| PW-335 | PW | automated | PASS | 6s |
| PW-336 | PW | automated | PASS | 7s |
| PW-337 | PW | automated | PASS | 6s |
| PW-338 | PW | automated | PASS | 7s |
| PW-339 | PW | automated | PASS | 9s |
| PW-340 | PW | automated | PASS | 6s |
| PW-341 | PW | automated | PASS | 7s |
| PW-342 | PW | automated | PASS | 7s |
| PW-343 | PW | automated | PASS | 5s |
| PW-344 | PW | automated | PASS | 6s |
| RES-consistency | RES | automated | PASS | 23s |
| RES-leakage | RES | automated | PASS | 23s |
| RES-package | RES | automated | PASS | 25s |
| RES-reproducible | RES | automated | PASS | 31s |
| RES-seed | RES | automated | PASS | 32s |
| RES-verdict | RES | automated | PASS | 71s |
| RES2-breast-cancer | RES2 | automated | PASS | 117s |
| RES2-diabetes | RES2 | automated | PASS | 112s |
| RES2-digits | RES2 | automated | PASS | 1303s |
| RES2-hsi | RES2 | automated | PASS | 922s |
| RES2-timeseries | RES2 | automated | PASS | 633s |
| RES2-wine | RES2 | automated | PASS | 174s |
| START-anomaly | START | automated | PASS | 38s |
| START-audio | START | automated | PASS | 51s |
| START-doctor | START | automated | PASS | 11s |
| START-forecasting | START | automated | PASS | 34s |
| START-graph | START | automated | PASS | 29s |
| START-hsi | START | automated | PASS | 35s |
| START-hsi_sr | START | automated | PASS | 35s |
| START-image_classification | START | automated | PASS | 33s |
| START-image_reconstruction | START | automated | PASS | 35s |
| START-image_segmentation | START | automated | PASS | 32s |
| START-own-data | START | automated | PASS | 32s |
| START-pointset | START | automated | PASS | 20s |
| START-recsys | START | automated | PASS | 18s |
| START-skills | START | automated | PASS | 12s |
| START-tabular | START | automated | PASS | 21s |
| START-text | START | automated | PASS | 32s |
| START-timeseries | START | automated | PASS | 31s |
| START-video | START | automated | PASS | 30s |
| START-volume | START | automated | PASS | 29s |
| UI-browser | UI | automated | PASS | 156s |
| UI-drive-keyboard | UI | automated | PASS | 110s |
| UI-drive-mouse | UI | automated | PASS | 120s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | PASS | 25s |
| UPG-workspace | UPG | automated | SKIPPED | run with --upgrade-from X |
| J-J11-cli | J | automated | PASS | 12s |
| J-J11-mcp-http | J | automated | PASS | 9s |
| J-J11-ui | J | automated | PASS | 37s |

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

## FAIL J-J3-ui: journey J3 via ui: long train and resume: trial, SIGKILL, resume, results match

Reason: exit 1, expected 0; output does not match /JOURNEY_J3_UI DONE ok=\d+ bad=0/

```
JOURNEY_J3_UI long train and resume: trial -> SIGKILL -> resume -> results match
1. a design to train [setup (same for every entry)]
  [ok] a design to train
2. train, kill, resume [custom step through ui]
  [ok] runs/j3 holds an exported package
  [ok] the reference trial finishes
  [ok] the trial trains at least 2 epochs before the kill
  SIGKILL after 2 epoch(s)
  [ok] a checkpoint (last.pt) survived the kill
  [FAIL] resume is accepted: dlnet trials: trial tr-261224-115932-7e47 is running: stop it before resuming

JOURNEY_J3_UI DONE ok=5 bad=1
```

## FAIL LC-deb-update: deb: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK deb installs
OK dlnet is on PATH
OK dlnet --version is 2.15.0
BAD update --check reaches the release feed (exit 2): dlnet update: <urlopen error timed out>
OK no TLS error or traceback
OK update without --yes prints a plan
OK the plan changed nothing
OK the plan names the channel
LIFECYCLE DONE ok=7 bad=1
```

## FAIL LC-rpm-update: rpm: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK rpm installs
OK dlnet is on PATH
OK dlnet --version is 2.15.0
OK update --check reaches the release feed (exit 0)
OK no TLS error or traceback
BAD update without --yes prints a plan: dlnet update: <urlopen error timed out>
OK the plan changed nothing
BAD the plan names the channel: dlnet update: <urlopen error timed out>
LIFECYCLE DONE ok=6 bad=2
```
