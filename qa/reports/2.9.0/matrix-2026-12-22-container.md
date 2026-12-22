# QA matrix run - DLNet 2.9.0 on container

Date: 2026-12-22  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.9.0  

Totals: 326 PASS, 16 FAIL, 1 SKIPPED, 43 NOT RUN, 2 PENDING, 0 UNEXPECTED PASS

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CHAT-drive-keyboard | CHAT | automated | PENDING | v2.7.0 Chat page (upgrade/v2.7.0.md) is not built yet: no Chat section in the navigation |
| CHAT-drive-mouse | CHAT | automated | PENDING | v2.7.0 Chat page (upgrade/v2.7.0.md) is not built yet: no Chat section in the navigation |
| CLI-advise | CLI | automated | PASS | 11s |
| CLI-chat | CLI | automated | PASS | 16s |
| CLI-colab | CLI | automated | PASS | 15s |
| CLI-completion | CLI | automated | PASS | 4s |
| CLI-design | CLI | automated | PASS | 101s |
| CLI-dlnet | CLI | automated | PASS | 4s |
| CLI-doctor | CLI | automated | PASS | 7s |
| CLI-env | CLI | automated | PASS | 13s |
| CLI-example | CLI | automated | PASS | 18s |
| CLI-gan | CLI | automated | PASS | 20s |
| CLI-git | CLI | automated | PASS | 33s |
| CLI-github | CLI | automated | PASS | 22s |
| CLI-ide | CLI | automated | PASS | 9s |
| CLI-info | CLI | automated | PASS | 4s |
| CLI-latex | CLI | automated | PASS | 5s |
| CLI-mcp | CLI | automated | PASS | 34s |
| CLI-notebook | CLI | automated | PASS | 13s |
| CLI-paper | CLI | automated | PASS | 21s |
| CLI-plan | CLI | automated | PASS | 102s |
| CLI-plot | CLI | automated | PASS | 9s |
| CLI-plugins | CLI | automated | PASS | 4s |
| CLI-project | CLI | automated | PASS | 15s |
| CLI-quickstart | CLI | automated | PASS | 4s |
| CLI-run-script | CLI | automated | PASS | 5s |
| CLI-selfcheck | CLI | automated | PASS | 3s |
| CLI-serve | CLI | automated | PASS | 28s |
| CLI-skills | CLI | automated | PASS | 9s |
| CLI-standalone | CLI | automated | PASS | 4s |
| CLI-start | CLI | automated | PASS | 12s |
| CLI-sweep | CLI | automated | PASS | 25s |
| CLI-toolbox | CLI | automated | PASS | 8s |
| CLI-trials | CLI | automated | PASS | 36s |
| CLI-ui | CLI | automated | PASS | 8s |
| CLI-unfold | CLI | automated | PASS | 19s |
| CLI-uninstall | CLI | automated | PASS | 11s |
| CLI-update | CLI | automated | PASS | 8s |
| CLI-version | CLI | automated | PASS | 13s |
| CLI-worktree | CLI | automated | PASS | 12s |
| CLI-zoo | CLI | automated | PASS | 4s |
| CLIENT-antigravity | CLIENT | automated | PASS | 12s |
| CLIENT-claude | CLIENT | automated | PASS | 12s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 12s |
| CLIENT-codex | CLIENT | automated | PASS | 12s |
| CLIENT-cursor | CLIENT | automated | PASS | 12s |
| CLIENT-gemini | CLIENT | automated | PASS | 12s |
| CLIENT-vscode | CLIENT | automated | PASS | 12s |
| DD-gan | DD | automated | PASS | 4s |
| DD-graph | DD | automated | PASS | 9s |
| DD-hsi | DD | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| DD-hsi-sr | DD | automated | PASS | 16s |
| DD-image | DD | automated | PASS | 20s |
| DD-reconstruction | DD | automated | PASS | 8s |
| DD-recsys | DD | automated | PASS | 9s |
| DD-segmentation | DD | automated | PASS | 16s |
| DD-tab-binary | DD | automated | PASS | 9s |
| DD-tab-categorical | DD | automated | PASS | 9s |
| DD-tab-dup-columns | DD | automated | PASS | 9s |
| DD-tab-idcol | DD | automated | PASS | 9s |
| DD-tab-large | DD | automated | PASS | 12s |
| DD-tab-missing | DD | automated | PASS | 9s |
| DD-tab-multiclass | DD | automated | PASS | 10s |
| DD-tab-regression | DD | automated | PASS | 9s |
| DD-tab-tiny | DD | automated | PASS | 9s |
| DD-timeseries | DD | automated | PASS | 29s |
| EO-cli-design | EO | automated | PASS | 9s |
| EO-cli-notebook | EO | automated | PASS | 18s |
| EO-cli-paper-check | EO | automated | PASS | 5s |
| EO-cli-plan | EO | automated | PASS | 9s |
| EO-cli-report | EO | automated | PASS | 20s |
| EO-cli-standalone | EO | automated | PASS | 13s |
| EO-cli-sweep | EO | automated | PASS | 17s |
| EO-cli-trial | EO | automated | PASS | 19s |
| EO-mcp-http-check-spec | EO | automated | PASS | 4s |
| EO-mcp-http-design | EO | automated | PASS | 11s |
| EO-mcp-http-explain | EO | automated | PASS | 23s |
| EO-mcp-http-export | EO | automated | PASS | 20s |
| EO-mcp-http-paper-check | EO | automated | PASS | 5s |
| EO-mcp-http-plan | EO | automated | PASS | 11s |
| EO-mcp-http-report | EO | automated | PASS | 20s |
| EO-mcp-http-sweep | EO | automated | PASS | 17s |
| EO-mcp-http-trial | EO | automated | PASS | 18s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 4s |
| EO-mcp-stdio-design | EO | automated | PASS | 10s |
| EO-mcp-stdio-explain | EO | automated | PASS | 24s |
| EO-mcp-stdio-export | EO | automated | PASS | 20s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 6s |
| EO-mcp-stdio-plan | EO | automated | PASS | 9s |
| EO-mcp-stdio-report | EO | automated | PASS | 19s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 13s |
| EO-mcp-stdio-trial | EO | automated | PASS | 19s |
| EO-ui-check-spec | EO | automated | PASS | 4s |
| EO-ui-design | EO | automated | PASS | 10s |
| EO-ui-explain | EO | automated | PASS | 22s |
| EO-ui-export | EO | automated | PASS | 18s |
| EO-ui-paper-check | EO | automated | PASS | 7s |
| EO-ui-plan | EO | automated | PASS | 9s |
| EO-ui-report | EO | automated | PASS | 20s |
| EO-ui-sweep | EO | automated | PASS | 17s |
| EO-ui-trial | EO | automated | PASS | 20s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 34s |
| LC-deb-install | LC | automated | PASS | 9s |
| LC-deb-reinstall | LC | automated | PASS | 24s |
| LC-deb-uninstall | LC | automated | PASS | 12s |
| LC-deb-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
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
| LC-rpm-install | LC | automated | PASS | 553s |
| LC-rpm-reinstall | LC | automated | PASS | 29s |
| LC-rpm-uninstall | LC | automated | PASS | 26s |
| LC-rpm-update | LC | automated | PASS | 17s |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 36s |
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
| MCP-stdio | MCP | automated | PASS | 25s |
| NET-advisor | NET | automated | PASS | 11s |
| NET-env-plan | NET | automated | PASS | 4s |
| NET-fetch | NET | automated | PASS | 5s |
| NET-paper-import | NET | automated | PASS | 4s |
| NET-update | NET | automated | PASS | 4s |
| OPS-advisor | OPS | automated | PASS | 33s |
| OPS-basics | OPS | automated | PASS | 59s |
| OPS-chat | OPS | automated | PASS | 9s |
| OPS-colab | OPS | automated | PASS | 10s |
| OPS-env | OPS | automated | PASS | 13s |
| OPS-paper | OPS | automated | PASS | 13s |
| OPS-sweep | OPS | automated | PASS | 37s |
| OPS-trials | OPS | automated | PASS | 355s |
| OPS-unfold | OPS | automated | PASS | 5s |
| OPS-uninstall | OPS | automated | PASS | 10s |
| PW-001 | PW | automated | PASS | 4s |
| PW-003 | PW | automated | PASS | 5s |
| PW-004 | PW | automated | PASS | 7s |
| PW-005 | PW | automated | PASS | 7s |
| PW-006 | PW | automated | PASS | 7s |
| PW-007 | PW | automated | PASS | 8s |
| PW-009 | PW | automated | PASS | 10s |
| PW-013 | PW | automated | PASS | 10s |
| PW-015 | PW | automated | PASS | 3s |
| PW-017 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-018 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-019 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-020 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-021 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-022 | PW | automated | PASS | 3s |
| PW-024 | PW | automated | PASS | 19s |
| PW-025 | PW | automated | PASS | 18s |
| PW-026 | PW | automated | PASS | 18s |
| PW-027 | PW | automated | PASS | 18s |
| PW-028 | PW | automated | PASS | 18s |
| PW-029 | PW | automated | PASS | 22s |
| PW-031 | PW | automated | PASS | 30s |
| PW-032 | PW | automated | PASS | 21s |
| PW-033 | PW | automated | PASS | 4s |
| PW-034 | PW | automated | PASS | 18s |
| PW-035 | PW | automated | PASS | 27s |
| PW-036 | PW | automated | PASS | 29s |
| PW-037 | PW | automated | PASS | 29s |
| PW-038 | PW | automated | PASS | 3s |
| PW-040 | PW | automated | PASS | 10s |
| PW-041 | PW | automated | PASS | 9s |
| PW-042 | PW | automated | PASS | 10s |
| PW-043 | PW | automated | PASS | 8s |
| PW-044 | PW | automated | PASS | 8s |
| PW-045 | PW | automated | PASS | 3s |
| PW-047 | PW | automated | PASS | 10s |
| PW-048 | PW | automated | PASS | 10s |
| PW-049 | PW | automated | PASS | 9s |
| PW-050 | PW | automated | PASS | 9s |
| PW-051 | PW | automated | PASS | 9s |
| PW-052 | PW | automated | PASS | 3s |
| PW-054 | PW | automated | PASS | 17s |
| PW-055 | PW | automated | PASS | 18s |
| PW-056 | PW | automated | PASS | 16s |
| PW-057 | PW | automated | PASS | 16s |
| PW-058 | PW | automated | PASS | 16s |
| PW-060 | PW | automated | PASS | 24s |
| PW-062 | PW | automated | PASS | 15s |
| PW-063 | PW | automated | PASS | 3s |
| PW-066 | PW | automated | PASS | 4s |
| PW-067 | PW | automated | PASS | 9s |
| PW-068 | PW | automated | PASS | 18s |
| PW-072 | PW | automated | PASS | 27s |
| PW-074 | PW | automated | PASS | 4s |
| PW-076 | PW | automated | PASS | 4s |
| PW-077 | PW | automated | PASS | 11s |
| PW-078 | PW | automated | PASS | 10s |
| PW-080 | PW | automated | PASS | 3s |
| PW-081 | PW | automated | PASS | 3s |
| PW-082 | PW | automated | PASS | 3s |
| PW-083 | PW | automated | PASS | 3s |
| PW-085 | PW | automated | PASS | 10s |
| PW-086 | PW | automated | PASS | 10s |
| PW-087 | PW | automated | PASS | 9s |
| PW-088 | PW | automated | PASS | 9s |
| PW-089 | PW | automated | PASS | 9s |
| PW-090 | PW | automated | PASS | 3s |
| PW-092 | PW | automated | PASS | 10s |
| PW-093 | PW | automated | PASS | 10s |
| PW-094 | PW | automated | PASS | 8s |
| PW-095 | PW | automated | PASS | 8s |
| PW-096 | PW | automated | PASS | 8s |
| PW-097 | PW | automated | PASS | 3s |
| PW-099 | PW | automated | PASS | 19s |
| PW-100 | PW | automated | PASS | 22s |
| PW-101 | PW | automated | PASS | 18s |
| PW-102 | PW | automated | PASS | 13s |
| PW-103 | PW | automated | PASS | 10s |
| PW-104 | PW | automated | PASS | 3s |
| PW-106 | PW | automated | PASS | 10s |
| PW-107 | PW | automated | PASS | 11s |
| PW-108 | PW | automated | PASS | 9s |
| PW-109 | PW | automated | PASS | 8s |
| PW-110 | PW | automated | PASS | 8s |
| PW-111 | PW | automated | PASS | 4s |
| PW-113 | PW | automated | PASS | 19s |
| PW-114 | PW | automated | PASS | 17s |
| PW-115 | PW | automated | PASS | 4s |
| PW-117 | PW | automated | PASS | 41s |
| PW-118 | PW | automated | PASS | 26s |
| PW-120 | PW | automated | PASS | 18s |
| PW-121 | PW | automated | PASS | 12s |
| PW-123 | PW | automated | PASS | 4s |
| PW-124 | PW | automated | PASS | 3s |
| PW-125 | PW | automated | PASS | 8s |
| PW-126 | PW | automated | PASS | 10s |
| PW-127 | PW | automated | PASS | 15s |
| PW-128 | PW | automated | PASS | 10s |
| PW-131 | PW | automated | PASS | 35s |
| PW-132 | PW | automated | PASS | 20s |
| PW-135 | PW | automated | PASS | 5s |
| PW-136 | PW | automated | PASS | 3s |
| PW-138 | PW | automated | PASS | 10s |
| PW-139 | PW | automated | PASS | 10s |
| PW-140 | PW | automated | PASS | 9s |
| PW-141 | PW | automated | PASS | 8s |
| PW-142 | PW | automated | PASS | 8s |
| PW-143 | PW | automated | PASS | 3s |
| PW-145 | PW | automated | PASS | 31s |
| PW-146 | PW | automated | PASS | 30s |
| PW-147 | PW | automated | PASS | 27s |
| PW-148 | PW | automated | PASS | 32s |
| PW-149 | PW | automated | PASS | 27s |
| PW-150 | PW | automated | PASS | 4s |
| PW-152 | PW | automated | PASS | 5s |
| PW-153 | PW | automated | PASS | 20s |
| PW-155 | PW | automated | PASS | 15s |
| PW-157 | PW | automated | PASS | 18s |
| PW-158 | PW | automated | PASS | 4s |
| PW-159 | PW | automated | PASS | 11s |
| PW-162 | PW | automated | PASS | 19s |
| PW-163 | PW | automated | PASS | 16s |
| PW-165 | PW | automated | PASS | 3s |
| PW-166 | PW | automated | PASS | 17s |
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
| PW-177 | PW | automated | PASS | 9s |
| PW-178 | PW | automated | PASS | 8s |
| PW-179 | PW | automated | PASS | 9s |
| PW-180 | PW | automated | PASS | 9s |
| PW-181 | PW | automated | PASS | 12s |
| PW-182 | PW | automated | PASS | 10s |
| PW-183 | PW | automated | PASS | 12s |
| PW-184 | PW | automated | PASS | 5s |
| PW-188 | PW | automated | PASS | 18s |
| PW-189 | PW | automated | PASS | 18s |
| PW-190 | PW | automated | PASS | 18s |
| PW-191 | PW | automated | PASS | 19s |
| PW-192 | PW | automated | PASS | 19s |
| PW-193 | PW | automated | PASS | 18s |
| PW-194 | PW | automated | PASS | 27s |
| PW-195 | PW | automated | PASS | 27s |
| PW-196 | PW | automated | PASS | 30s |
| PW-197 | PW | automated | PASS | 28s |
| PW-198 | PW | automated | PASS | 32s |
| PW-202 | PW | automated | PASS | 3s |
| PW-203 | PW | automated | PASS | 4s |
| PW-204 | PW | automated | PASS | 3s |
| PW-205 | PW | automated | PASS | 4s |
| PW-206 | PW | automated | PASS | 5s |
| PW-207 | PW | automated | PASS | 5s |
| PW-208 | PW | automated | PASS | 21s |
| PW-209 | PW | automated | PASS | 28s |
| PW-210 | PW | automated | PASS | 15s |
| PW-211 | PW | automated | PASS | 16s |
| PW-212 | PW | automated | PASS | 33s |
| PW-213 | PW | automated | PASS | 25s |
| PW-214 | PW | automated | PASS | 24s |
| PW-215 | PW | automated | PASS | 22s |
| PW-216 | PW | automated | PASS | 17s |
| PW-217 | PW | automated | PASS | 17s |
| PW-218 | PW | automated | PASS | 4s |
| PW-219 | PW | automated | PASS | 4s |
| PW-220 | PW | automated | PASS | 19s |
| PW-221 | PW | automated | PASS | 19s |
| PW-222 | PW | automated | PASS | 22s |
| PW-223 | PW | automated | PASS | 16s |
| PW-224 | PW | automated | PASS | 16s |
| PW-225 | PW | automated | PASS | 17s |
| PW-226 | PW | automated | PASS | 19s |
| RES-consistency | RES | automated | PASS | 19s |
| RES-leakage | RES | automated | PASS | 19s |
| RES-package | RES | automated | PASS | 21s |
| RES-reproducible | RES | automated | PASS | 23s |
| RES-seed | RES | automated | PASS | 27s |
| RES-verdict | RES | automated | PASS | 68s |
| RES2-breast-cancer | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_BREAST_CANCER DONE ok=\d+ bad=0/ |
| RES2-diabetes | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_DIABETES DONE ok=\d+ bad=0/ |
| RES2-digits | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/ |
| RES2-hsi | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/ |
| RES2-timeseries | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_TIMESERIES DONE ok=\d+ bad=0/ |
| RES2-wine | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_WINE DONE ok=\d+ bad=0/ |
| START-anomaly | START | automated | PASS | 32s |
| START-audio | START | automated | PASS | 32s |
| START-doctor | START | automated | PASS | 7s |
| START-forecasting | START | automated | PASS | 33s |
| START-graph | START | automated | PASS | 19s |
| START-hsi | START | automated | PASS | 33s |
| START-hsi_sr | START | automated | PASS | 15s |
| START-image_classification | START | automated | PASS | 31s |
| START-image_reconstruction | START | automated | PASS | 30s |
| START-image_segmentation | START | automated | PASS | 28s |
| START-own-data | START | automated | PASS | 31s |
| START-pointset | START | automated | PASS | 16s |
| START-recsys | START | automated | PASS | 13s |
| START-skills | START | automated | FAIL | output lacks 'installed 9 skills'; output lacks 'removed 9 skills' |
| START-tabular | START | automated | PASS | 11s |
| START-text | START | automated | PASS | 31s |
| START-timeseries | START | automated | PASS | 29s |
| START-video | START | automated | PASS | 22s |
| START-volume | START | automated | PASS | 26s |
| UI-browser | UI | automated | PASS | 98s |
| UI-drive-keyboard | UI | automated | FAIL | exit 1, expected 0; output does not match /UI_DRIVE_KEYBOARD DONE ok=\d+ bad=0/ |
| UI-drive-mouse | UI | automated | FAIL | exit 1, expected 0; output does not match /UI_DRIVE_MOUSE DONE ok=\d+ bad=0/ |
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

- PENDING CHAT-drive-keyboard: v2.7.0 Chat page (upgrade/v2.7.0.md) is not built yet: no Chat section in the navigation
- PENDING CHAT-drive-mouse: v2.7.0 Chat page (upgrade/v2.7.0.md) is not built yet: no Chat section in the navigation

## FAIL DD-hsi: design on hsi data (plugin hsi)

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/design_run.py", line 320, in _reference
  File "dlnet/plugins/hsi.py", line 313, in reference
  File "sklearn/base.py", line 1403, in wrapper
  File "sklearn/svm/_base.py", line 221, in fit
  File "sklearn/svm/_base.py", line 786, in _validate_targets
ValueError: The number of classes has to be greater than one; got 1 class
[PYI-13903:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [none]: a traceback reached the user:
rs are optimistic
[reference] classical baselines on the same split(s)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 500, in main
  File "dlnet/cli.py", line 572, in _main
  File "dlnet/cli.py", line 668, in _dispatch_rest
  File "dlnet/design_run.py", line 191, in design
  File "dlnet/design_run.py", line 824, in _design
  File "dlnet/design_run.py", line 320, in _reference
  File "dlnet/plugins/hsi.py", line 313, in reference
  File "sklearn/base.py", line 1403, in wrapper
  File "sklearn/svm/_base.py", line 221, in fit
  File "sklearn/svm/_base.py", line 786, in _validate_targets
ValueError: The number of classes has to be greater than one; got 1 class
[PYI-13903:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL LC-deb-update: deb: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK deb installs
OK dlnet is on PATH
OK dlnet --version is 2.9.0
BAD update --check reaches the release feed (exit 2): dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD no TLS error or traceback: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD update without --yes prints a plan: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
OK the plan changed nothing
BAD the plan names the channel: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
LIFECYCLE DONE ok=4 bad=4
```

## FAIL PW-017: mcp-stdio plan on hsi, failure none, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
argin with that in mind.", "Traceback (most recent call last):", "  File \"entry.py\", line 10, in <module>", "  File \"dlnet/cli.py\", line 500, in main", "  File \"dlnet/cli.py\", line 541, in _main", "  File \"dlnet/plan.py\", line 286, in run", "  File \"dlnet/plan.py\", line 135, in make", "  File \"dlnet/plugins/hsi.py\", line 313, in reference", "  File \"sklearn/base.py\", line 1403, in wrapper", "  File \"sklearn/svm/_base.py\", line 221, in fit", "  File \"sklearn/svm/_base.py\", line 786, in _validate_targets", "ValueError: The number of classes has to be greater than one; got 1 class", "[PYI-39219:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
ROW FAIL Fail: mcp-stdio plan [none]: a traceback reached the user:
king may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "Traceback (most recent call last):", "  File \"entry.py\", line 10, in <module>", "  File \"dlnet/cli.py\", line 500, in main", "  File \"dlnet/cli.py\", line 541, in _main", "  File \"dlnet/plan.py\", line 286, in run", "  File \"dlnet/plan.py\", line 135, in make", "  File \"dlnet/plugins/hsi.py\", line 313, in reference", "  File \"sklearn/base.py\", line 1403, in wrapper", "  File \"sklearn/svm/_base.py\", line 221, in fit", "  File \"sklearn/svm/_base.py\", line 786, in _validate_targets", "ValueError: The number of classes has to be greater than one; got 1 class", "[PYI-39219:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
```

## FAIL PW-018: mcp-stdio plan on hsi, failure none, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
argin with that in mind.", "Traceback (most recent call last):", "  File \"entry.py\", line 10, in <module>", "  File \"dlnet/cli.py\", line 500, in main", "  File \"dlnet/cli.py\", line 541, in _main", "  File \"dlnet/plan.py\", line 286, in run", "  File \"dlnet/plan.py\", line 135, in make", "  File \"dlnet/plugins/hsi.py\", line 313, in reference", "  File \"sklearn/base.py\", line 1403, in wrapper", "  File \"sklearn/svm/_base.py\", line 221, in fit", "  File \"sklearn/svm/_base.py\", line 786, in _validate_targets", "ValueError: The number of classes has to be greater than one; got 1 class", "[PYI-39378:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
ROW FAIL Fail: mcp-stdio plan [none]: a traceback reached the user:
king may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "Traceback (most recent call last):", "  File \"entry.py\", line 10, in <module>", "  File \"dlnet/cli.py\", line 500, in main", "  File \"dlnet/cli.py\", line 541, in _main", "  File \"dlnet/plan.py\", line 286, in run", "  File \"dlnet/plan.py\", line 135, in make", "  File \"dlnet/plugins/hsi.py\", line 313, in reference", "  File \"sklearn/base.py\", line 1403, in wrapper", "  File \"sklearn/svm/_base.py\", line 221, in fit", "  File \"sklearn/svm/_base.py\", line 786, in _validate_targets", "ValueError: The number of classes has to be greater than one; got 1 class", "[PYI-39378:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
```

## FAIL PW-019: mcp-http design on hsi, failure none, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
 validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
ROW FAIL Fail: mcp-http design [none]: a traceback reached the user:
o execute script 'entry' due to unhandled exception!", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
```

## FAIL PW-020: mcp-http design on hsi, failure none, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
 validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
ROW FAIL Fail: mcp-http design [none]: a traceback reached the user:
o execute script 'entry' due to unhandled exception!", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
```

## FAIL PW-021: mcp-http design on hsi, failure none, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
 validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
ROW FAIL Fail: mcp-http design [none]: a traceback reached the user:
o execute script 'entry' due to unhandled exception!", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.", "[warning] With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind."], "ok": false}
```

## FAIL RES2-breast-cancer: researcher journey on scikit-learn breast-cancer table (569 rows, binary), tabular: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_BREAST_CANCER DONE ok=\d+ bad=0/

```
NOTE top1 top1_zoo_tt_linear: val 0.9764 +/- 0.01428, test {'accuracy': 0.98261, 'balanced_accuracy': 0.98143, 'kappa': 0.96286, 'score': 0.98261}, params 19202
OK every warning tells the researcher what to do (budget, flag or action)
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 60s (seconds)

Wall clock 59.3 s, 2457.3 epochs trained, overrun -1.2%.

| stage | seconds | epochs |
|---|---|---|
| load | 0.72 | 0 |
| reference | 0.53 | 0 |
| generate | 3.49 | 0 |
| proxies | 1
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 3s
OK predict.py writes predictions
OK predictions are better than the trivial guess
NOTE predictions: accuracy 0.981 vs the majority class 0.627
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_tide_mlp 0.9705 vs top1_tide_mlp 0.9381 (noise 0.01592)
RES2_BREAST_CANCER DONE ok=18 bad=1
```

## FAIL RES2-diabetes: researcher journey on scikit-learn diabetes table (442 rows, regression: an error metric), tabular: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_DIABETES DONE ok=\d+ bad=0/

```
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: the target holds 214 distinct whole numbers and was read as regression; if it is a classification target, run again with --task classification
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 60s (seconds)

Wall clock 33.8 s, 3337.1 epochs trained, overrun -43.6%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.03 | 0 |
| reference | 0.61 | 0 |
| generate | 3.14 | 0 |
| proxies | 
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 5s
OK predict.py writes predictions
OK predictions are better than the trivial guess
NOTE predictions: rmse 57.28 vs the constant guess 77.01
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_lowrank_mlp -56.8689 vs top1_tt_resmlp -52.0491 (noise 4.28666)
RES2_DIABETES DONE ok=18 bad=1
```

## FAIL RES2-digits: researcher journey on scikit-learn digits as 8x8 images (1797), image plugin: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/

```
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
NOTE warning: Only 16 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 150s (seconds)

Wall clock 147.0 s, 326.0 epochs trained, overrun -2.0%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.07 | 0 |
| reference | 1.45 | 0 |
| generate | 9.97 | 0 |
| proxies | 
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 9s
OK predict.py writes predictions
OK the two epoch-budget designs finish
BAD same seed, -b 400ep: the leaderboard repeats exactly: top-1 differs: top1_zoo_se val 0.99249 test {'accuracy': 0.99728, 'balanced_accuracy': 0.99722, 'kappa': 0.99698, 'score': 0.99728} vs top1_zoo_se val 0.99531 test {'accuracy': 0.99366, 'balanced_accuracy': 0.99354, 'kappa': 0.99295, 'score': 0.99366}
OK same seed with --threads 1: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (400ep): top1 top1_zoo_se 0.9925 vs top1_lenet 0.9916 (noise 0.00528)
RES2_DIGITS DONE ok=16 bad=3
```

## FAIL RES2-hsi: researcher journey on a seeded synthetic HSI scene (48x48, 30 bands, 6 land-cover regions): design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/

```
BAD every warning tells the researcher what to do (budget, flag or action): ['With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.', 'Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).', 'Only 29 of 160 candidates could be trained within the budget; raise -
NOTE warning: With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.
NOTE warning: Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).
NOTE warning: Only 29 of 160 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 180s (seconds)

Wall clock 180.3 s, 2136.0 epochs trained, overrun 0.2%.

| stage | seconds | epochs |
|---|---|---|
| load | 0.92 | 0 |
| reference | 3.03 | 0 |
| generate | 22.63 | 0 |
| proxies |
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 3s
OK predict.py writes predictions
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_cnn1d 0.3333 vs top1_cnn3d 1.0000 (noise 0.4714)
RES2_HSI DONE ok=14 bad=4
```

## FAIL RES2-timeseries: researcher journey on a seeded 3-class multichannel time series (600 x 64 x 3): design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_TIMESERIES DONE ok=\d+ bad=0/

```
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
NOTE warning: The Top-K models have different numbers of runs ([1, 3]): compare their means with care.
NOTE warning: Only 13 of 132 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 120s (seconds)

Wall clock 120.1 s, 516.0 epochs trained, overrun 0.1%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.02 | 0 |
| reference | 1.38 | 0 |
| generate | 31.8 | 0 |
| proxies | 1
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 3s
OK predict.py writes predictions
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_itransformer 1.0000 vs top1_itransformer 1.0000 (noise 0.00912)
RES2_TIMESERIES DONE ok=18 bad=1
```

## FAIL RES2-wine: researcher journey on scikit-learn wine table (178 rows, 3 classes), tabular: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_WINE DONE ok=\d+ bad=0/

```
NOTE top1 top1_tr_resmlp: val 0.98039 +/- 0.02378, test {'accuracy': 0.96581, 'balanced_accuracy': 0.97037, 'kappa': 0.94857, 'score': 0.96581}, params 5507
OK every warning tells the researcher what to do (budget, flag or action)
BAD the Budget section records the thread count of the run (the user guide says it does; the result depends on it): : 60s (seconds)

Wall clock 34.2 s, 4362.0 epochs trained, overrun -43.0%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.08 | 0 |
| reference | 0.75 | 0 |
| generate | 3.76 | 0 |
| proxies | 
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 5s
OK predict.py writes predictions
OK predictions are better than the trivial guess
NOTE predictions: accuracy 0.888 vs the majority class 0.399
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_resmlp 0.9804 vs top1_mlp 0.9902 (noise 0.02378)
RES2_WINE DONE ok=18 bad=1
```

## FAIL START-skills: `dlnet skills` lists, shows, installs into a client folder and uninstalls without touching others

Reason: output lacks 'installed 9 skills'; output lacks 'removed 9 skills'

```
dlnet-hsi-super-resolution       Hyperspectral image super-resolution with the hsi_sr plugin - data layout, scale and degradation options, the four architecture lines (CNN, transformer, tensor and hybrid, fusion) and the honest caveats, including that fusion data is not built yet.
dlnet-pick-data-and-plugin       Which data plugin reads which file, what arrays and columns each one needs, how it splits (so no leakage), and the options that go with it.
dlnet-quickstart                 First contact with DLNet - what it does, the commands to run first, and the shortest path from a dataset to a ranked Top-K of PyTorch baselines.
dlnet-read-results-honestly      How to read a DLNet leaderboard without overclaiming - verdict, noise, indistinguishable groups, test versus validation, leakage warnings and the 2.6.0 known limitations (UX-003 hyperspectral pixel split, UX-005 single-run noise).
dlnet-research-study             Run a reproducible comparison study with DLNet - epoch budgets, fixed seeds, repeated splits, paper cards as baselines under one protocol, and what to record and report.
dlnet-toolbox                    Find and use the classical NumPy/SciPy domain functions of DLNet (hyperspectral detectors, unmixing, band selection, denoising, pansharpening, superpixels) with their paper citations, before or next to a neural design.
dlnet-train-export-predict       After a design run - train a chosen baseline in full, track it as a trial, sweep hyperparameters, predict on new data and export to ONNX, TorchScript or torch.export.
dlnet-troubleshoot               When something fails - run dlnet doctor, read the error id (E-...) and its next step, and fix the usual causes - data, target, budget, device, packages, jobs, paths, server, Colab.
---
name: dlnet-quickstart
description: First contact with DLNet - what it does, the commands to run first, and the shortest path from a dataset to a ranked Top-K of PyTorch baselines.
installed 10 skills into /tmp/dlnet-qa.OUZWiE/sk
dlnet-compose-architecture
dlnet-design-workflow
dlnet-hsi-super-resolution
dlnet-pick-data-and-plugin
dlnet-quickstart
dlnet-read-results-honestly
dlnet-research-study
dlnet-toolbox
dlnet-train-export-predict
dlnet-troubleshoot
mine
removed 10 skills from /tmp/dlnet-qa.OUZWiE/sk
mine
```

## FAIL UI-drive-keyboard: dashboard by keyboard only: skip link, focus ring and name on every Tab stop, no trap, sections by Enter, dialog Esc and focus return, a design started and read with the keyboard

Reason: exit 1, expected 0; output does not match /UI_DRIVE_KEYBOARD DONE ok=\d+ bad=0/

```
OK Tab reaches the Examples link
OK Enter on the Examples link opens it
OK Tab reaches the Results link
OK Enter on the Results link opens it
BAD Enter on 'Choose another folder…' opens a dialog: 2
BAD Tab stays inside the dialog: 
BAD Esc closes the dialog: 
OK the focus goes back to the button that opened it
OK [keyboard] Tab reaches the Input selector
OK [keyboard] Tab reaches Target column
OK [keyboard] Tab reaches Output
OK [keyboard] Tab reaches Other budget
OK [keyboard] a budget typed on the keyboard is accepted whole
OK [keyboard] Tab reaches the Run button
OK [keyboard] right after Run the page is not an error view
OK [keyboard] the design started in the browser finishes
OK [keyboard] the Jobs page shows it as finished
OK [keyboard] Results lists the new run once the job is over
OK [keyboard] Tab reaches the run link
OK [keyboard] the run page shows a leaderboard
OK [keyboard] Trials page opens after a design
OK [keyboard] Settings / System shows the installation checks
OK [keyboard] no console / network error in the journey
BAD no traceback in the server log: 
UI_DRIVE_KEYBOARD DONE ok=91 bad=7
```

## FAIL UI-drive-mouse: dashboard driven by mouse in a real browser: five sections, every page, New design to a finished run, Results, Trials, Settings, theme, offline banner and Retry; screenshots

Reason: exit 1, expected 0; output does not match /UI_DRIVE_MOUSE DONE ok=\d+ bad=0/

```
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/page.py", line 1611, in wait_for_function
    return await self._main_frame.wait_for_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        expression=expression, arg=arg, timeout=timeout, polling=polling
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/frame.py", line 1197, in wait_for_function
    result = await self._channel.waitForFunction(
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<8 lines>...
    )
    ^
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/channel_owner.py", line 410, in _mapped
    return mapper(await awaitable)
                  ^^^^^^^^^^^^^^^
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/channel_owner.py", line 394, in finish
    raise e from None
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/channel_owner.py", line 353, in finish
    result = await zone.run_async(lambda: awaitable)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/qa-pw/lib/python3.15/site-packages/playwright/_impl/utils/zones.py", line 58, in run_async
    return await func()
           ^^^^^^^^^^^^
playwright._impl._errors.TimeoutError: Page.wait_for_function: Timeout 15000ms exceeded.
```
