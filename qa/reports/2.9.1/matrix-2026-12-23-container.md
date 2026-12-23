# QA matrix run - DLNet 2.9.1 on container

Date: 2026-12-23  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.9.1  

Totals: 339 PASS, 3 FAIL, 1 SKIPPED, 43 NOT RUN, 2 PENDING, 0 UNEXPECTED PASS

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CHAT-drive-keyboard | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CHAT-drive-mouse | CHAT | automated | PENDING | v2.7.0 Chat (upgrade/v2.7.0.md) is not built yet: the Chat dock of 2.9.0 is a placeholder: the Chat dock opens but has no message composer (a placeholder until the chat package) |
| CLI-advise | CLI | automated | PASS | 7s |
| CLI-chat | CLI | automated | PASS | 14s |
| CLI-colab | CLI | automated | PASS | 15s |
| CLI-completion | CLI | automated | PASS | 4s |
| CLI-design | CLI | automated | PASS | 94s |
| CLI-dlnet | CLI | automated | PASS | 4s |
| CLI-doctor | CLI | automated | PASS | 6s |
| CLI-env | CLI | automated | PASS | 11s |
| CLI-example | CLI | automated | PASS | 16s |
| CLI-gan | CLI | automated | PASS | 18s |
| CLI-git | CLI | automated | PASS | 31s |
| CLI-github | CLI | automated | PASS | 21s |
| CLI-ide | CLI | automated | PASS | 9s |
| CLI-info | CLI | automated | PASS | 4s |
| CLI-latex | CLI | automated | PASS | 5s |
| CLI-mcp | CLI | automated | PASS | 32s |
| CLI-notebook | CLI | automated | PASS | 12s |
| CLI-paper | CLI | automated | PASS | 20s |
| CLI-plan | CLI | automated | PASS | 95s |
| CLI-plot | CLI | automated | PASS | 9s |
| CLI-plugins | CLI | automated | PASS | 4s |
| CLI-project | CLI | automated | PASS | 14s |
| CLI-quickstart | CLI | automated | PASS | 4s |
| CLI-run-script | CLI | automated | PASS | 5s |
| CLI-selfcheck | CLI | automated | PASS | 3s |
| CLI-serve | CLI | automated | PASS | 26s |
| CLI-skills | CLI | automated | PASS | 9s |
| CLI-standalone | CLI | automated | PASS | 4s |
| CLI-start | CLI | automated | PASS | 11s |
| CLI-sweep | CLI | automated | PASS | 24s |
| CLI-toolbox | CLI | automated | PASS | 7s |
| CLI-trials | CLI | automated | PASS | 34s |
| CLI-ui | CLI | automated | PASS | 8s |
| CLI-unfold | CLI | automated | PASS | 18s |
| CLI-uninstall | CLI | automated | PASS | 10s |
| CLI-update | CLI | automated | PASS | 7s |
| CLI-version | CLI | automated | PASS | 13s |
| CLI-worktree | CLI | automated | PASS | 11s |
| CLI-zoo | CLI | automated | PASS | 4s |
| CLIENT-antigravity | CLIENT | automated | PASS | 11s |
| CLIENT-claude | CLIENT | automated | PASS | 11s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 11s |
| CLIENT-codex | CLIENT | automated | PASS | 11s |
| CLIENT-cursor | CLIENT | automated | PASS | 11s |
| CLIENT-gemini | CLIENT | automated | PASS | 11s |
| CLIENT-vscode | CLIENT | automated | PASS | 11s |
| DD-gan | DD | automated | PASS | 4s |
| DD-graph | DD | automated | PASS | 8s |
| DD-hsi | DD | automated | PASS | 28s |
| DD-hsi-sr | DD | automated | PASS | 15s |
| DD-image | DD | automated | PASS | 18s |
| DD-reconstruction | DD | automated | PASS | 7s |
| DD-recsys | DD | automated | PASS | 9s |
| DD-segmentation | DD | automated | PASS | 15s |
| DD-tab-binary | DD | automated | PASS | 9s |
| DD-tab-categorical | DD | automated | PASS | 9s |
| DD-tab-dup-columns | DD | automated | PASS | 9s |
| DD-tab-idcol | DD | automated | PASS | 9s |
| DD-tab-large | DD | automated | PASS | 11s |
| DD-tab-missing | DD | automated | PASS | 8s |
| DD-tab-multiclass | DD | automated | PASS | 9s |
| DD-tab-regression | DD | automated | PASS | 8s |
| DD-tab-tiny | DD | automated | PASS | 8s |
| DD-timeseries | DD | automated | PASS | 25s |
| EO-cli-design | EO | automated | PASS | 9s |
| EO-cli-notebook | EO | automated | PASS | 16s |
| EO-cli-paper-check | EO | automated | PASS | 4s |
| EO-cli-plan | EO | automated | PASS | 8s |
| EO-cli-report | EO | automated | PASS | 23s |
| EO-cli-standalone | EO | automated | PASS | 17s |
| EO-cli-sweep | EO | automated | PASS | 14s |
| EO-cli-trial | EO | automated | PASS | 17s |
| EO-mcp-http-check-spec | EO | automated | PASS | 4s |
| EO-mcp-http-design | EO | automated | PASS | 10s |
| EO-mcp-http-explain | EO | automated | PASS | 21s |
| EO-mcp-http-export | EO | automated | PASS | 19s |
| EO-mcp-http-paper-check | EO | automated | PASS | 5s |
| EO-mcp-http-plan | EO | automated | PASS | 10s |
| EO-mcp-http-report | EO | automated | PASS | 20s |
| EO-mcp-http-sweep | EO | automated | PASS | 16s |
| EO-mcp-http-trial | EO | automated | PASS | 18s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 4s |
| EO-mcp-stdio-design | EO | automated | PASS | 9s |
| EO-mcp-stdio-explain | EO | automated | PASS | 21s |
| EO-mcp-stdio-export | EO | automated | PASS | 18s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 6s |
| EO-mcp-stdio-plan | EO | automated | PASS | 8s |
| EO-mcp-stdio-report | EO | automated | PASS | 18s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 15s |
| EO-mcp-stdio-trial | EO | automated | PASS | 18s |
| EO-ui-check-spec | EO | automated | PASS | 4s |
| EO-ui-design | EO | automated | PASS | 10s |
| EO-ui-explain | EO | automated | PASS | 21s |
| EO-ui-export | EO | automated | PASS | 17s |
| EO-ui-paper-check | EO | automated | PASS | 6s |
| EO-ui-plan | EO | automated | PASS | 9s |
| EO-ui-report | EO | automated | PASS | 22s |
| EO-ui-sweep | EO | automated | PASS | 17s |
| EO-ui-trial | EO | automated | PASS | 18s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 34s |
| LC-deb-install | LC | automated | PASS | 11s |
| LC-deb-reinstall | LC | automated | PASS | 27s |
| LC-deb-uninstall | LC | automated | PASS | 13s |
| LC-deb-update | LC | automated | PASS | 11s |
| LC-deb-upgrade-workspace | LC | automated | PASS | 26s |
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
| LC-rpm-first-run | LC | automated | PASS | 49s |
| LC-rpm-install | LC | automated | PASS | 17s |
| LC-rpm-reinstall | LC | automated | PASS | 31s |
| LC-rpm-uninstall | LC | automated | PASS | 19s |
| LC-rpm-update | LC | automated | PASS | 18s |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 35s |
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
| MCP-http-open | MCP | automated | PASS | 4s |
| MCP-http-token | MCP | automated | PASS | 4s |
| MCP-stdio | MCP | automated | PASS | 26s |
| NET-advisor | NET | automated | PASS | 10s |
| NET-env-plan | NET | automated | PASS | 4s |
| NET-fetch | NET | automated | PASS | 6s |
| NET-paper-import | NET | automated | PASS | 4s |
| NET-update | NET | automated | PASS | 4s |
| OPS-advisor | OPS | automated | PASS | 32s |
| OPS-basics | OPS | automated | PASS | 63s |
| OPS-chat | OPS | automated | PASS | 10s |
| OPS-colab | OPS | automated | PASS | 10s |
| OPS-env | OPS | automated | PASS | 12s |
| OPS-paper | OPS | automated | PASS | 15s |
| OPS-sweep | OPS | automated | PASS | 42s |
| OPS-trials | OPS | automated | PASS | 360s |
| OPS-unfold | OPS | automated | PASS | 5s |
| OPS-uninstall | OPS | automated | PASS | 8s |
| PW-001 | PW | automated | PASS | 3s |
| PW-003 | PW | automated | PASS | 4s |
| PW-004 | PW | automated | PASS | 4s |
| PW-005 | PW | automated | PASS | 16s |
| PW-006 | PW | automated | PASS | 18s |
| PW-007 | PW | automated | PASS | 4s |
| PW-009 | PW | automated | PASS | 10s |
| PW-013 | PW | automated | PASS | 14s |
| PW-015 | PW | automated | PASS | 4s |
| PW-017 | PW | automated | PASS | 33s |
| PW-018 | PW | automated | PASS | 31s |
| PW-019 | PW | automated | PASS | 30s |
| PW-020 | PW | automated | PASS | 31s |
| PW-021 | PW | automated | PASS | 31s |
| PW-022 | PW | automated | PASS | 3s |
| PW-024 | PW | automated | PASS | 18s |
| PW-025 | PW | automated | PASS | 19s |
| PW-026 | PW | automated | PASS | 18s |
| PW-027 | PW | automated | PASS | 19s |
| PW-028 | PW | automated | PASS | 19s |
| PW-029 | PW | automated | PASS | 22s |
| PW-031 | PW | automated | PASS | 29s |
| PW-032 | PW | automated | PASS | 22s |
| PW-033 | PW | automated | PASS | 4s |
| PW-034 | PW | automated | PASS | 17s |
| PW-035 | PW | automated | PASS | 26s |
| PW-036 | PW | automated | PASS | 30s |
| PW-037 | PW | automated | PASS | 29s |
| PW-038 | PW | automated | PASS | 3s |
| PW-040 | PW | automated | PASS | 10s |
| PW-041 | PW | automated | PASS | 10s |
| PW-042 | PW | automated | PASS | 10s |
| PW-043 | PW | automated | PASS | 8s |
| PW-044 | PW | automated | PASS | 8s |
| PW-045 | PW | automated | PASS | 3s |
| PW-047 | PW | automated | PASS | 10s |
| PW-048 | PW | automated | PASS | 10s |
| PW-049 | PW | automated | PASS | 8s |
| PW-050 | PW | automated | PASS | 8s |
| PW-051 | PW | automated | PASS | 9s |
| PW-052 | PW | automated | PASS | 3s |
| PW-054 | PW | automated | PASS | 18s |
| PW-055 | PW | automated | PASS | 17s |
| PW-056 | PW | automated | PASS | 15s |
| PW-057 | PW | automated | PASS | 14s |
| PW-058 | PW | automated | PASS | 15s |
| PW-060 | PW | automated | PASS | 24s |
| PW-062 | PW | automated | PASS | 16s |
| PW-063 | PW | automated | PASS | 3s |
| PW-066 | PW | automated | PASS | 5s |
| PW-067 | PW | automated | PASS | 9s |
| PW-068 | PW | automated | PASS | 17s |
| PW-072 | PW | automated | PASS | 27s |
| PW-074 | PW | automated | PASS | 3s |
| PW-076 | PW | automated | PASS | 4s |
| PW-077 | PW | automated | PASS | 10s |
| PW-078 | PW | automated | PASS | 11s |
| PW-080 | PW | automated | PASS | 3s |
| PW-081 | PW | automated | PASS | 4s |
| PW-082 | PW | automated | PASS | 3s |
| PW-083 | PW | automated | PASS | 3s |
| PW-085 | PW | automated | PASS | 10s |
| PW-086 | PW | automated | PASS | 10s |
| PW-087 | PW | automated | PASS | 8s |
| PW-088 | PW | automated | PASS | 9s |
| PW-089 | PW | automated | PASS | 8s |
| PW-090 | PW | automated | PASS | 3s |
| PW-092 | PW | automated | PASS | 10s |
| PW-093 | PW | automated | PASS | 11s |
| PW-094 | PW | automated | PASS | 8s |
| PW-095 | PW | automated | PASS | 9s |
| PW-096 | PW | automated | PASS | 9s |
| PW-097 | PW | automated | PASS | 3s |
| PW-099 | PW | automated | PASS | 19s |
| PW-100 | PW | automated | PASS | 21s |
| PW-101 | PW | automated | PASS | 16s |
| PW-102 | PW | automated | PASS | 11s |
| PW-103 | PW | automated | PASS | 10s |
| PW-104 | PW | automated | PASS | 3s |
| PW-106 | PW | automated | PASS | 10s |
| PW-107 | PW | automated | PASS | 11s |
| PW-108 | PW | automated | PASS | 9s |
| PW-109 | PW | automated | PASS | 8s |
| PW-110 | PW | automated | PASS | 8s |
| PW-111 | PW | automated | PASS | 4s |
| PW-113 | PW | automated | PASS | 18s |
| PW-114 | PW | automated | PASS | 19s |
| PW-115 | PW | automated | PASS | 4s |
| PW-117 | PW | automated | PASS | 39s |
| PW-118 | PW | automated | PASS | 26s |
| PW-120 | PW | automated | PASS | 19s |
| PW-121 | PW | automated | PASS | 12s |
| PW-123 | PW | automated | PASS | 5s |
| PW-124 | PW | automated | PASS | 3s |
| PW-125 | PW | automated | PASS | 9s |
| PW-126 | PW | automated | PASS | 11s |
| PW-127 | PW | automated | PASS | 16s |
| PW-128 | PW | automated | PASS | 11s |
| PW-131 | PW | automated | PASS | 33s |
| PW-132 | PW | automated | PASS | 19s |
| PW-135 | PW | automated | PASS | 4s |
| PW-136 | PW | automated | PASS | 3s |
| PW-138 | PW | automated | PASS | 9s |
| PW-139 | PW | automated | PASS | 10s |
| PW-140 | PW | automated | PASS | 8s |
| PW-141 | PW | automated | PASS | 8s |
| PW-142 | PW | automated | PASS | 8s |
| PW-143 | PW | automated | PASS | 3s |
| PW-145 | PW | automated | PASS | 35s |
| PW-146 | PW | automated | PASS | 34s |
| PW-147 | PW | automated | PASS | 31s |
| PW-148 | PW | automated | PASS | 33s |
| PW-149 | PW | automated | PASS | 28s |
| PW-150 | PW | automated | PASS | 4s |
| PW-152 | PW | automated | PASS | 5s |
| PW-153 | PW | automated | PASS | 21s |
| PW-155 | PW | automated | PASS | 16s |
| PW-157 | PW | automated | PASS | 19s |
| PW-158 | PW | automated | PASS | 5s |
| PW-159 | PW | automated | PASS | 11s |
| PW-162 | PW | automated | PASS | 19s |
| PW-163 | PW | automated | PASS | 16s |
| PW-165 | PW | automated | PASS | 3s |
| PW-166 | PW | automated | PASS | 15s |
| PW-167 | PW | automated | PASS | 15s |
| PW-168 | PW | automated | PASS | 11s |
| PW-169 | PW | automated | PASS | 11s |
| PW-170 | PW | automated | PASS | 11s |
| PW-171 | PW | automated | PASS | 11s |
| PW-172 | PW | automated | PASS | 10s |
| PW-173 | PW | automated | PASS | 10s |
| PW-174 | PW | automated | PASS | 10s |
| PW-175 | PW | automated | PASS | 10s |
| PW-176 | PW | automated | PASS | 4s |
| PW-177 | PW | automated | PASS | 8s |
| PW-178 | PW | automated | PASS | 9s |
| PW-179 | PW | automated | PASS | 9s |
| PW-180 | PW | automated | PASS | 8s |
| PW-181 | PW | automated | PASS | 11s |
| PW-182 | PW | automated | PASS | 10s |
| PW-183 | PW | automated | PASS | 13s |
| PW-184 | PW | automated | PASS | 5s |
| PW-188 | PW | automated | PASS | 18s |
| PW-189 | PW | automated | PASS | 17s |
| PW-190 | PW | automated | PASS | 18s |
| PW-191 | PW | automated | PASS | 18s |
| PW-192 | PW | automated | PASS | 18s |
| PW-193 | PW | automated | PASS | 18s |
| PW-194 | PW | automated | PASS | 27s |
| PW-195 | PW | automated | PASS | 27s |
| PW-196 | PW | automated | PASS | 28s |
| PW-197 | PW | automated | PASS | 27s |
| PW-198 | PW | automated | PASS | 28s |
| PW-202 | PW | automated | PASS | 3s |
| PW-203 | PW | automated | PASS | 3s |
| PW-204 | PW | automated | PASS | 4s |
| PW-205 | PW | automated | PASS | 4s |
| PW-206 | PW | automated | PASS | 4s |
| PW-207 | PW | automated | PASS | 4s |
| PW-208 | PW | automated | PASS | 20s |
| PW-209 | PW | automated | PASS | 27s |
| PW-210 | PW | automated | PASS | 14s |
| PW-211 | PW | automated | PASS | 16s |
| PW-212 | PW | automated | PASS | 34s |
| PW-213 | PW | automated | PASS | 24s |
| PW-214 | PW | automated | PASS | 20s |
| PW-215 | PW | automated | PASS | 20s |
| PW-216 | PW | automated | PASS | 17s |
| PW-217 | PW | automated | PASS | 17s |
| PW-218 | PW | automated | PASS | 4s |
| PW-219 | PW | automated | PASS | 4s |
| PW-220 | PW | automated | PASS | 19s |
| PW-221 | PW | automated | PASS | 20s |
| PW-222 | PW | automated | PASS | 21s |
| PW-223 | PW | automated | PASS | 17s |
| PW-224 | PW | automated | PASS | 17s |
| PW-225 | PW | automated | PASS | 16s |
| PW-226 | PW | automated | PASS | 17s |
| RES-consistency | RES | automated | PASS | 15s |
| RES-leakage | RES | automated | PASS | 16s |
| RES-package | RES | automated | PASS | 20s |
| RES-reproducible | RES | automated | PASS | 19s |
| RES-seed | RES | automated | PASS | 23s |
| RES-verdict | RES | automated | PASS | 59s |
| RES2-breast-cancer | RES2 | automated | PASS | 94s |
| RES2-diabetes | RES2 | automated | PASS | 85s |
| RES2-digits | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/ |
| RES2-hsi | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/ |
| RES2-timeseries | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_TIMESERIES DONE ok=\d+ bad=0/ |
| RES2-wine | RES2 | automated | PASS | 99s |
| START-anomaly | START | automated | PASS | 30s |
| START-audio | START | automated | PASS | 31s |
| START-doctor | START | automated | PASS | 6s |
| START-forecasting | START | automated | PASS | 32s |
| START-graph | START | automated | PASS | 11s |
| START-hsi | START | automated | PASS | 31s |
| START-hsi_sr | START | automated | PASS | 15s |
| START-image_classification | START | automated | PASS | 31s |
| START-image_reconstruction | START | automated | PASS | 32s |
| START-image_segmentation | START | automated | PASS | 32s |
| START-own-data | START | automated | PASS | 32s |
| START-pointset | START | automated | PASS | 27s |
| START-recsys | START | automated | PASS | 16s |
| START-skills | START | automated | PASS | 11s |
| START-tabular | START | automated | PASS | 12s |
| START-text | START | automated | PASS | 31s |
| START-timeseries | START | automated | PASS | 31s |
| START-video | START | automated | PASS | 26s |
| START-volume | START | automated | PASS | 26s |
| UI-browser | UI | automated | PASS | 102s |
| UI-drive-keyboard | UI | automated | PASS | 98s |
| UI-drive-mouse | UI | automated | PASS | 110s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | PASS | 7s |
| UPG-workspace | UPG | automated | SKIPPED | run with --upgrade-from X |

## Not automated (human tier or not run)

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

## FAIL RES2-digits: researcher journey on scikit-learn digits as 8x8 images (1797), image plugin: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/

```
NOTE wall clock 152s for a 150s budget
OK the leaderboard lists the requested Top-3
OK classical reference baselines are listed
OK the leaderboard has a Verdict section
OK the verdict names the best reference and the noise
BAD the verdict states win / no win in words: 

**Indicative, single seed.** top1 has one run, so its +/- is only the sampling error of the validation set and the seed-to-seed spread is unknown (it can be several times larger). Val margin 0.01972 vs noise 0.0056; test margin 0.01087 vs noise 0.00519: the margins exceed the noise (a possible win
NOTE verdict: does not clearly beat random_forest (val margin 0.01972, noise 0.0056, test margin 0.01087)
NOTE top1 top1_focalnet: val 0.98873 +/- 0.0056, test {'accuracy': 0.99185, 'balanced_accuracy': 0.99167, 'kappa': 0.99094, 'score': 0.99185}, params 304483
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
NOTE warning: Only 14 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
OK the Budget section records the thread count of the run (the user guide says it does; the result depends on it)
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 62s
OK predict.py writes predictions
OK the two epoch-budget designs finish
OK same seed, -b 400ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (400ep): top1 top1_zoo_se 0.9925 vs top1_vgg 0.9930 (noise 0.00528)
RES2_DIGITS DONE ok=17 bad=1
```

## FAIL RES2-hsi: researcher journey on a seeded synthetic HSI scene (48x48, 30 bands, 6 land-cover regions): design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/

```
top1 was ranked at 30 epochs, not
NOTE verdict: does not clearly beat svm_rbf_spectral (val margin -0.01042, noise 0.22869, test margin -0.04561)
NOTE top1 top1_zoo_ghost_bottleneck: val 0.82292 +/- 0.22869, test {'accuracy': 0.80902, 'balanced_accuracy': 0.73839, 'kappa': 0.75785, 'score': 0.80902}, params 13774
BAD every warning tells the researcher what to do (budget, flag or action): ['With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.', 'Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).']
NOTE warning: With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.
NOTE warning: Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).
OK the Budget section records the thread count of the run (the user guide says it does; the result depends on it)
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 6s
OK predict.py writes predictions
BAD the two epoch-budget designs finish: /44ep, runs 0.5s/60ep, hparams 0.0s/0ep, export 0.0s/0ep
[notebook] /tmp/dlnet-qa.MXXH2v/research2/hsi/rep_a/baselines.ipynb and architecture.svg in 2 package(s)
[latex] /tmp/dlnet-qa.MXXH2v/research2/hsi/rep_a/results.tex
[done] 192 epochs, 97s  -> /tmp/dlnet-qa.MXXH2v/research2/hsi/rep_a/leaderboard.md
[verdict] beats_reference=False val_margin=-0.03175 test_margin=-0.01027

[timeout after 800s]
BAD same seed, -b 200ep: the leaderboard repeats exactly: top-1 differs: top1_cnn1d val 0.80159 test {'accuracy': 0.84436, 'balanced_accuracy': 0.81739, 'kappa': 0.80295, 'score': 0.84436} vs None val None test None
OK same seed with --threads 1: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_cnn1d 0.8016 vs top1_zoo_dw_sep 1.0000 (noise 0.21677)
RES2_HSI DONE ok=14 bad=5
```

## FAIL RES2-timeseries: researcher journey on a seeded 3-class multichannel time series (600 x 64 x 3): design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_TIMESERIES DONE ok=\d+ bad=0/

```
OK the verdict states win / no win in words
OK a claimed win is larger than the noise on validation and positive on test
NOTE verdict: beats random_forest (val margin 0.38655, noise 0.00912, test margin 0.40984)
NOTE top1 top1_itransformer: val 1.0 +/- 0.00912, test {'accuracy': 1.0, 'balanced_accuracy': 1.0, 'kappa': 1.0, 'score': 1.0}, params 10787
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Only 14 of 132 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
OK the Budget section records the thread count of the run (the user guide says it does; the result depends on it)
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 6s
OK predict.py writes predictions
BAD the two epoch-budget designs finish: 0ep, hparams 0.0s/0ep, export 0.0s/0ep
[notebook] /tmp/dlnet-qa.exYDwZ/research2/timeseries/rep_a/baselines.ipynb and architecture.svg in 2 package(s)
[latex] /tmp/dlnet-qa.exYDwZ/research2/timeseries/rep_a/results.tex
[done] 192 epochs, 80s  -> /tmp/dlnet-qa.exYDwZ/research2/timeseries/rep_a/leaderboard.md
[verdict] beats_reference=True val_margin=0.38655 test_margin=0.40984

[timeout after 800s]
BAD same seed, -b 200ep: the leaderboard repeats exactly: top-1 differs: top1_itransformer val 1.0 test {'accuracy': 1.0, 'balanced_accuracy': 1.0, 'kappa': 1.0, 'score': 1.0} vs None val None test None
OK same seed with --threads 1: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_itransformer 1.0000 vs top1_itransformer 1.0000 (noise 0.00912)
RES2_TIMESERIES DONE ok=18 bad=2
```
