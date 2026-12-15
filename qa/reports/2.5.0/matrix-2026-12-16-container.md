# QA matrix run - DLNet 2.5.0 on container

Date: 2026-12-16  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.5.0  

Totals: 320 PASS, 3 FAIL, 1 SKIPPED, 55 NOT RUN

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CLI-colab | CLI | automated | PASS | 22s |
| CLI-completion | CLI | automated | PASS | 5s |
| CLI-design | CLI | automated | PASS | 118s |
| CLI-dlnet | CLI | automated | PASS | 6s |
| CLI-doctor | CLI | automated | PASS | 11s |
| CLI-env | CLI | automated | PASS | 13s |
| CLI-gan | CLI | automated | PASS | 20s |
| CLI-info | CLI | automated | PASS | 4s |
| CLI-latex | CLI | automated | PASS | 7s |
| CLI-mcp | CLI | automated | PASS | 50s |
| CLI-notebook | CLI | automated | PASS | 19s |
| CLI-paper | CLI | automated | PASS | 28s |
| CLI-plan | CLI | automated | PASS | 103s |
| CLI-plugins | CLI | automated | PASS | 5s |
| CLI-quickstart | CLI | automated | PASS | 4s |
| CLI-run-script | CLI | automated | PASS | 6s |
| CLI-selfcheck | CLI | automated | PASS | 3s |
| CLI-serve | CLI | automated | PASS | 29s |
| CLI-standalone | CLI | automated | PASS | 4s |
| CLI-start | CLI | automated | PASS | 12s |
| CLI-sweep | CLI | automated | PASS | 26s |
| CLI-trials | CLI | automated | PASS | 38s |
| CLI-ui | CLI | automated | PASS | 8s |
| CLI-unfold | CLI | automated | PASS | 22s |
| CLI-uninstall | CLI | automated | PASS | 13s |
| CLI-update | CLI | automated | PASS | 18s |
| CLI-zoo | CLI | automated | PASS | 7s |
| CLIENT-antigravity | CLIENT | automated | PASS | 25s |
| CLIENT-claude | CLIENT | automated | PASS | 30s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 29s |
| CLIENT-codex | CLIENT | automated | PASS | 32s |
| CLIENT-cursor | CLIENT | automated | PASS | 31s |
| CLIENT-gemini | CLIENT | automated | PASS | 29s |
| CLIENT-vscode | CLIENT | automated | PASS | 29s |
| DD-gan | DD | automated | PASS | 26s |
| DD-graph | DD | automated | PASS | 22s |
| DD-hsi | DD | automated | PASS | 44s |
| DD-hsi-sr | DD | automated | PASS | 26s |
| DD-image | DD | automated | PASS | 31s |
| DD-reconstruction | DD | automated | PASS | 12s |
| DD-recsys | DD | automated | PASS | 12s |
| DD-segmentation | DD | automated | PASS | 18s |
| DD-tab-binary | DD | automated | PASS | 10s |
| DD-tab-categorical | DD | automated | PASS | 9s |
| DD-tab-dup-columns | DD | automated | PASS | 9s |
| DD-tab-idcol | DD | automated | PASS | 9s |
| DD-tab-large | DD | automated | PASS | 13s |
| DD-tab-missing | DD | automated | PASS | 9s |
| DD-tab-multiclass | DD | automated | PASS | 9s |
| DD-tab-regression | DD | automated | PASS | 9s |
| DD-tab-tiny | DD | automated | PASS | 9s |
| DD-timeseries | DD | automated | PASS | 26s |
| EO-cli-design | EO | automated | PASS | 9s |
| EO-cli-notebook | EO | automated | PASS | 11s |
| EO-cli-paper-check | EO | automated | PASS | 4s |
| EO-cli-plan | EO | automated | PASS | 7s |
| EO-cli-report | EO | automated | PASS | 15s |
| EO-cli-standalone | EO | automated | PASS | 10s |
| EO-cli-sweep | EO | automated | PASS | 10s |
| EO-cli-trial | EO | automated | PASS | 13s |
| EO-mcp-http-check-spec | EO | automated | PASS | 4s |
| EO-mcp-http-design | EO | automated | PASS | 11s |
| EO-mcp-http-explain | EO | automated | PASS | 23s |
| EO-mcp-http-export | EO | automated | PASS | 15s |
| EO-mcp-http-paper-check | EO | automated | PASS | 6s |
| EO-mcp-http-plan | EO | automated | PASS | 9s |
| EO-mcp-http-report | EO | automated | PASS | 14s |
| EO-mcp-http-sweep | EO | automated | PASS | 12s |
| EO-mcp-http-trial | EO | automated | PASS | 16s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 4s |
| EO-mcp-stdio-design | EO | automated | PASS | 12s |
| EO-mcp-stdio-explain | EO | automated | PASS | 31s |
| EO-mcp-stdio-export | EO | automated | PASS | 20s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 6s |
| EO-mcp-stdio-plan | EO | automated | PASS | 13s |
| EO-mcp-stdio-report | EO | automated | PASS | 15s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 12s |
| EO-mcp-stdio-trial | EO | automated | PASS | 15s |
| EO-ui-check-spec | EO | automated | PASS | 5s |
| EO-ui-design | EO | automated | PASS | 11s |
| EO-ui-explain | EO | automated | PASS | 24s |
| EO-ui-export | EO | automated | PASS | 13s |
| EO-ui-paper-check | EO | automated | PASS | 6s |
| EO-ui-plan | EO | automated | PASS | 10s |
| EO-ui-report | EO | automated | PASS | 15s |
| EO-ui-sweep | EO | automated | PASS | 12s |
| EO-ui-trial | EO | automated | PASS | 13s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 38s |
| LC-deb-install | LC | automated | PASS | 12s |
| LC-deb-reinstall | LC | automated | PASS | 30s |
| LC-deb-uninstall | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-deb-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-deb-upgrade-workspace | LC | automated | PASS | 53s |
| LC-macos-pkg-first-run | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-macos-pkg-install | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-macos-pkg-reinstall | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-macos-pkg-uninstall | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-macos-pkg-update | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-macos-pkg-upgrade-workspace | LC | human | NOT RUN | human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain) |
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
| LC-rpm-first-run | LC | automated | PASS | 59s |
| LC-rpm-install | LC | automated | PASS | 34s |
| LC-rpm-reinstall | LC | automated | PASS | 36s |
| LC-rpm-uninstall | LC | automated | PASS | 22s |
| LC-rpm-update | LC | automated | PASS | 21s |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 37s |
| LC-source-first-run | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-install | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-reinstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-uninstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-update | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-upgrade-workspace | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-tarball-first-run | LC | automated | PASS | 33s |
| LC-tarball-install | LC | automated | PASS | 7s |
| LC-tarball-reinstall | LC | automated | PASS | 18s |
| LC-tarball-uninstall | LC | automated | PASS | 9s |
| LC-tarball-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-tarball-upgrade-workspace | LC | automated | PASS | 23s |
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
| LC-windows-zip-first-run | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-zip-install | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-zip-reinstall | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-zip-uninstall | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-zip-update | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-windows-zip-upgrade-workspace | LC | human | NOT RUN | human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain) |
| MCP-http-open | MCP | automated | PASS | 5s |
| MCP-http-token | MCP | automated | PASS | 6s |
| MCP-stdio | MCP | automated | PASS | 29s |
| NET-advisor | NET | automated | PASS | 12s |
| NET-env-plan | NET | automated | PASS | 5s |
| NET-fetch | NET | automated | PASS | 6s |
| NET-paper-import | NET | automated | PASS | 7s |
| NET-update | NET | automated | PASS | 7s |
| OPS-advisor | OPS | automated | PASS | 34s |
| OPS-basics | OPS | automated | PASS | 81s |
| OPS-colab | OPS | automated | PASS | 10s |
| OPS-env | OPS | automated | PASS | 13s |
| OPS-paper | OPS | automated | PASS | 18s |
| OPS-sweep | OPS | automated | PASS | 49s |
| OPS-trials | OPS | automated | PASS | 375s |
| OPS-unfold | OPS | automated | PASS | 5s |
| OPS-uninstall | OPS | automated | PASS | 9s |
| PW-001 | PW | automated | PASS | 3s |
| PW-003 | PW | automated | PASS | 21s |
| PW-004 | PW | automated | PASS | 20s |
| PW-005 | PW | automated | PASS | 24s |
| PW-006 | PW | automated | PASS | 24s |
| PW-007 | PW | automated | PASS | 22s |
| PW-009 | PW | automated | PASS | 24s |
| PW-013 | PW | automated | PASS | 22s |
| PW-015 | PW | automated | PASS | 6s |
| PW-017 | PW | automated | PASS | 49s |
| PW-018 | PW | automated | PASS | 56s |
| PW-019 | PW | automated | PASS | 61s |
| PW-020 | PW | automated | PASS | 53s |
| PW-021 | PW | automated | PASS | 83s |
| PW-022 | PW | automated | PASS | 5s |
| PW-024 | PW | automated | PASS | 35s |
| PW-025 | PW | automated | PASS | 41s |
| PW-026 | PW | automated | PASS | 29s |
| PW-027 | PW | automated | PASS | 30s |
| PW-028 | PW | automated | PASS | 29s |
| PW-029 | PW | automated | PASS | 26s |
| PW-031 | PW | automated | PASS | 29s |
| PW-032 | PW | automated | PASS | 22s |
| PW-033 | PW | automated | PASS | 5s |
| PW-034 | PW | automated | PASS | 19s |
| PW-035 | PW | automated | PASS | 27s |
| PW-036 | PW | automated | PASS | 30s |
| PW-037 | PW | automated | PASS | 30s |
| PW-038 | PW | automated | PASS | 3s |
| PW-040 | PW | automated | PASS | 10s |
| PW-041 | PW | automated | PASS | 10s |
| PW-042 | PW | automated | PASS | 12s |
| PW-043 | PW | automated | PASS | 10s |
| PW-044 | PW | automated | PASS | 10s |
| PW-045 | PW | automated | PASS | 4s |
| PW-047 | PW | automated | PASS | 14s |
| PW-048 | PW | automated | PASS | 13s |
| PW-049 | PW | automated | PASS | 12s |
| PW-050 | PW | automated | PASS | 10s |
| PW-051 | PW | automated | PASS | 10s |
| PW-052 | PW | automated | PASS | 4s |
| PW-054 | PW | automated | PASS | 20s |
| PW-055 | PW | automated | PASS | 24s |
| PW-056 | PW | automated | PASS | 17s |
| PW-057 | PW | automated | PASS | 20s |
| PW-058 | PW | automated | PASS | 21s |
| PW-060 | PW | automated | PASS | 20s |
| PW-062 | PW | automated | PASS | 12s |
| PW-063 | PW | automated | PASS | 4s |
| PW-066 | PW | automated | PASS | 4s |
| PW-067 | PW | automated | PASS | 10s |
| PW-068 | PW | automated | PASS | 14s |
| PW-072 | PW | automated | PASS | 28s |
| PW-074 | PW | automated | PASS | 4s |
| PW-076 | PW | automated | PASS | 3s |
| PW-077 | PW | automated | PASS | 14s |
| PW-078 | PW | automated | PASS | 13s |
| PW-080 | PW | automated | PASS | 4s |
| PW-081 | PW | automated | PASS | 4s |
| PW-082 | PW | automated | PASS | 4s |
| PW-083 | PW | automated | PASS | 3s |
| PW-085 | PW | automated | PASS | 10s |
| PW-086 | PW | automated | PASS | 11s |
| PW-087 | PW | automated | PASS | 9s |
| PW-088 | PW | automated | PASS | 9s |
| PW-089 | PW | automated | PASS | 9s |
| PW-090 | PW | automated | PASS | 4s |
| PW-092 | PW | automated | PASS | 11s |
| PW-093 | PW | automated | PASS | 11s |
| PW-094 | PW | automated | PASS | 8s |
| PW-095 | PW | automated | PASS | 9s |
| PW-096 | PW | automated | PASS | 10s |
| PW-097 | PW | automated | PASS | 3s |
| PW-099 | PW | automated | PASS | 16s |
| PW-100 | PW | automated | PASS | 17s |
| PW-101 | PW | automated | PASS | 11s |
| PW-102 | PW | automated | PASS | 15s |
| PW-103 | PW | automated | PASS | 14s |
| PW-104 | PW | automated | PASS | 4s |
| PW-106 | PW | automated | PASS | 14s |
| PW-107 | PW | automated | PASS | 13s |
| PW-108 | PW | automated | PASS | 10s |
| PW-109 | PW | automated | PASS | 11s |
| PW-110 | PW | automated | PASS | 14s |
| PW-111 | PW | automated | PASS | 7s |
| PW-113 | PW | automated | PASS | 16s |
| PW-114 | PW | automated | PASS | 14s |
| PW-115 | PW | automated | PASS | 5s |
| PW-117 | PW | automated | PASS | 33s |
| PW-118 | PW | automated | PASS | 20s |
| PW-120 | PW | automated | PASS | 11s |
| PW-121 | PW | automated | PASS | 11s |
| PW-123 | PW | automated | PASS | 5s |
| PW-124 | PW | automated | PASS | 3s |
| PW-125 | PW | automated | PASS | 9s |
| PW-126 | PW | automated | PASS | 11s |
| PW-127 | PW | automated | PASS | 10s |
| PW-128 | PW | automated | PASS | 11s |
| PW-131 | PW | automated | PASS | 36s |
| PW-132 | PW | automated | PASS | 20s |
| PW-135 | PW | automated | PASS | 5s |
| PW-136 | PW | automated | PASS | 3s |
| PW-138 | PW | automated | PASS | 13s |
| PW-139 | PW | automated | PASS | 13s |
| PW-140 | PW | automated | PASS | 11s |
| PW-141 | PW | automated | PASS | 11s |
| PW-142 | PW | automated | PASS | 10s |
| PW-143 | PW | automated | PASS | 5s |
| PW-145 | PW | automated | PASS | 38s |
| PW-146 | PW | automated | PASS | 37s |
| PW-147 | PW | automated | PASS | 33s |
| PW-148 | PW | automated | PASS | 41s |
| PW-149 | PW | automated | PASS | 30s |
| PW-150 | PW | automated | PASS | 4s |
| PW-152 | PW | automated | PASS | 5s |
| PW-153 | PW | automated | PASS | 16s |
| PW-155 | PW | automated | PASS | 10s |
| PW-157 | PW | automated | PASS | 13s |
| PW-158 | PW | automated | PASS | 4s |
| PW-159 | PW | automated | PASS | 11s |
| PW-162 | PW | automated | PASS | 14s |
| PW-163 | PW | automated | PASS | 12s |
| PW-165 | PW | automated | PASS | 3s |
| PW-166 | PW | automated | PASS | 11s |
| PW-167 | PW | automated | PASS | 11s |
| PW-168 | PW | automated | PASS | 11s |
| PW-169 | PW | automated | PASS | 12s |
| PW-170 | PW | automated | PASS | 13s |
| PW-171 | PW | automated | PASS | 12s |
| PW-172 | PW | automated | PASS | 10s |
| PW-173 | PW | automated | PASS | 10s |
| PW-174 | PW | automated | PASS | 10s |
| PW-175 | PW | automated | PASS | 10s |
| PW-176 | PW | automated | PASS | 3s |
| PW-177 | PW | automated | PASS | 10s |
| PW-178 | PW | automated | PASS | 10s |
| PW-179 | PW | automated | PASS | 10s |
| PW-180 | PW | automated | PASS | 10s |
| PW-181 | PW | automated | PASS | 13s |
| PW-182 | PW | automated | PASS | 12s |
| PW-183 | PW | automated | PASS | 14s |
| PW-184 | PW | automated | PASS | 8s |
| PW-188 | PW | automated | PASS | 25s |
| PW-189 | PW | automated | PASS | 23s |
| PW-190 | PW | automated | PASS | 23s |
| PW-191 | PW | automated | PASS | 19s |
| PW-192 | PW | automated | PASS | 20s |
| PW-193 | PW | automated | PASS | 19s |
| PW-194 | PW | automated | PASS | 27s |
| PW-195 | PW | automated | PASS | 27s |
| PW-196 | PW | automated | PASS | 27s |
| PW-197 | PW | automated | PASS | 28s |
| PW-198 | PW | automated | PASS | 25s |
| PW-202 | PW | automated | PASS | 3s |
| PW-203 | PW | automated | PASS | 4s |
| PW-204 | PW | automated | PASS | 4s |
| PW-205 | PW | automated | PASS | 5s |
| PW-206 | PW | automated | PASS | 4s |
| PW-207 | PW | automated | PASS | 4s |
| PW-208 | PW | automated | PASS | 30s |
| PW-209 | PW | automated | PASS | 42s |
| PW-210 | PW | automated | PASS | 12s |
| PW-211 | PW | automated | PASS | 14s |
| PW-212 | PW | automated | PASS | 75s |
| PW-213 | PW | automated | PASS | 28s |
| PW-214 | PW | automated | PASS | 29s |
| PW-215 | PW | automated | PASS | 34s |
| PW-216 | PW | automated | PASS | 29s |
| PW-217 | PW | automated | PASS | 26s |
| PW-218 | PW | automated | PASS | 11s |
| PW-219 | PW | automated | PASS | 11s |
| PW-220 | PW | automated | PASS | 31s |
| PW-221 | PW | automated | PASS | 33s |
| PW-222 | PW | automated | PASS | 56s |
| PW-223 | PW | automated | PASS | 22s |
| PW-224 | PW | automated | PASS | 24s |
| PW-225 | PW | automated | PASS | 22s |
| PW-226 | PW | automated | PASS | 36s |
| RES-consistency | RES | automated | PASS | 45s |
| RES-leakage | RES | automated | PASS | 52s |
| RES-package | RES | automated | PASS | 36s |
| RES-reproducible | RES | automated | PASS | 36s |
| RES-seed | RES | automated | PASS | 25s |
| RES-verdict | RES | automated | PASS | 54s |
| START-audio | START | automated | PASS | 32s |
| START-doctor | START | automated | PASS | 7s |
| START-graph | START | automated | PASS | 13s |
| START-hsi | START | automated | PASS | 32s |
| START-hsi_sr | START | automated | PASS | 21s |
| START-image_classification | START | automated | PASS | 30s |
| START-image_reconstruction | START | automated | PASS | 30s |
| START-image_segmentation | START | automated | PASS | 33s |
| START-own-data | START | automated | PASS | 33s |
| START-recsys | START | automated | PASS | 18s |
| START-tabular | START | automated | PASS | 25s |
| START-timeseries | START | automated | PASS | 32s |
| START-volume | START | automated | PASS | 34s |
| UI-browser | UI | automated | PASS | 96s |
| UI-drive-keyboard | UI | automated | PASS | 83s |
| UI-drive-mouse | UI | automated | PASS | 95s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | PASS | 16s |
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
- LC-macos-pkg-first-run: macos-pkg: first-run (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-macos-pkg-install: macos-pkg: install (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. install the package the way the channel documents it, then `dlnet --version` prints X
- LC-macos-pkg-reinstall: macos-pkg: reinstall (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-macos-pkg-uninstall: macos-pkg: uninstall (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-macos-pkg-update: macos-pkg: update (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-macos-pkg-upgrade-workspace: macos-pkg: upgrade-workspace (human tier: macos-pkg cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone. a workspace written by the previous release (runs, trials, sweeps) opens in this release
- LC-npm-first-run: npm: first-run (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-npm-install: npm: install (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it install the package the way the channel documents it, then `dlnet --version` prints X
- LC-npm-reinstall: npm: reinstall (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-npm-uninstall: npm: uninstall (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-npm-update: npm: update (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-npm-upgrade-workspace: npm: upgrade-workspace (human tier: npm cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Node 18+: `npm install -g dlnet-mcp-X.tgz`; with DLNet on PATH `dlnet-mcp` starts the stdio server (send an initialize line); without DLNet and without podman it exits 1 and prints install links; `npm rm -g dlnet-mcp` removes it a workspace written by the previous release (runs, trials, sweeps) opens in this release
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
- LC-windows-zip-first-run: windows-zip: first-run (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. `dlnet quickstart` finishes and prints a leaderboard; `dlnet doctor` is green
- LC-windows-zip-install: windows-zip: install (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. install the package the way the channel documents it, then `dlnet --version` prints X
- LC-windows-zip-reinstall: windows-zip: reinstall (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. install again after the uninstall; `dlnet --version` runs and the workspace is still there
- LC-windows-zip-uninstall: windows-zip: uninstall (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. `dlnet uninstall --yes` leaves no ~/.dlnet, no client entry, keeps the workspace; the package is gone
- LC-windows-zip-update: windows-zip: update (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. `dlnet update --check` names the newest release; `dlnet update --yes` applies it; `dlnet --version` shows it
- LC-windows-zip-upgrade-workspace: windows-zip: upgrade-workspace (human tier: windows-zip cannot be installed by this runner (another platform or a heavy toolchain))
  - steps: Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck from a path with spaces. a workspace written by the previous release (runs, trials, sweeps) opens in this release
- UI-expiry: the page token expires while the page is open (human tier: needs the page token to age out (hours) or a hand-edited server)
  - steps: `dlnet ui`; leave the page open until the token expires (or restart the server with a new token) and check the 'expired' message offers a reload that works.

## FAIL LC-deb-uninstall: deb: uninstall

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK deb installs
OK dlnet is on PATH
OK dlnet --version is 2.5.0
OK uninstall --dry-run
OK the dry run removed nothing
BAD uninstall --yes: dlnet: cannot run sudo apt remove -y dlnet: [Errno 2] No such file or directory: 'sudo'
Uninstall, install kind: deb
  [done ] remove-client-entry: Claude Code: /root/qa-home/.claude.json
  [     ] keep-workspace: /root/qa-ws  (your workspace is data: --purge-workspace PATH removes it)
  left alone (your config as it was before DLNet): /root/qa-home/.claude.json.dlnet-backup
  ran: sudo apt remove dlnet
BAD dlnet is gone from PATH: /usr/bin/dlnet
BAD /opt/dlnet is removed: _internal
dlnet
OK no ~/.dlnet is left
OK the client entry is gone
OK the workspace is kept
LIFECYCLE DONE ok=8 bad=3
```

## FAIL LC-deb-update: deb: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK deb installs
OK dlnet is on PATH
OK dlnet --version is 2.5.0
BAD update --check reaches the release feed (exit 2): dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD no TLS error or traceback: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD update without --yes prints a plan: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
OK the plan changed nothing
BAD the plan names the channel: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
LIFECYCLE DONE ok=4 bad=4
```

## FAIL LC-tarball-update: tarball: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK tarball installs
OK dlnet is on PATH
OK dlnet --version is 2.5.0
BAD update --check reaches the release feed (exit 2): dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD no TLS error or traceback: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD update without --yes prints a plan: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
OK the plan changed nothing
BAD the plan names the channel: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
LIFECYCLE DONE ok=4 bad=4
```
