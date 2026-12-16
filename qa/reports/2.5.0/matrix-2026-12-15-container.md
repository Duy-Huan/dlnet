# QA matrix run - DLNet 2.5.0 on container

Date: 2026-12-15  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.5.0  

Totals: 240 PASS, 29 FAIL, 0 SKIPPED, 54 NOT RUN

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| DD-gan | DD | automated | PASS | 11s |
| DD-graph | DD | automated | PASS | 15s |
| DD-hsi | DD | automated | PASS | 36s |
| DD-hsi-sr | DD | automated | PASS | 21s |
| DD-image | DD | automated | PASS | 27s |
| DD-reconstruction | DD | automated | PASS | 11s |
| DD-recsys | DD | automated | PASS | 11s |
| DD-segmentation | DD | automated | PASS | 19s |
| DD-tab-binary | DD | automated | PASS | 10s |
| DD-tab-categorical | DD | automated | PASS | 9s |
| DD-tab-dup-columns | DD | automated | PASS | 10s |
| DD-tab-idcol | DD | automated | PASS | 9s |
| DD-tab-large | DD | automated | PASS | 12s |
| DD-tab-missing | DD | automated | PASS | 10s |
| DD-tab-multiclass | DD | automated | PASS | 10s |
| DD-tab-regression | DD | automated | PASS | 10s |
| DD-tab-tiny | DD | automated | PASS | 11s |
| DD-timeseries | DD | automated | PASS | 31s |
| EO-cli-design | EO | automated | PASS | 10s |
| EO-cli-notebook | EO | automated | PASS | 12s |
| EO-cli-paper-check | EO | automated | PASS | 4s |
| EO-cli-plan | EO | automated | PASS | 9s |
| EO-cli-report | EO | automated | PASS | 17s |
| EO-cli-standalone | EO | automated | PASS | 12s |
| EO-cli-sweep | EO | automated | PASS | 12s |
| EO-cli-trial | EO | automated | PASS | 17s |
| EO-mcp-http-check-spec | EO | automated | PASS | 5s |
| EO-mcp-http-design | EO | automated | PASS | 13s |
| EO-mcp-http-explain | EO | automated | PASS | 26s |
| EO-mcp-http-export | EO | automated | PASS | 18s |
| EO-mcp-http-paper-check | EO | automated | PASS | 7s |
| EO-mcp-http-plan | EO | automated | PASS | 12s |
| EO-mcp-http-report | EO | automated | PASS | 17s |
| EO-mcp-http-sweep | EO | automated | PASS | 13s |
| EO-mcp-http-trial | EO | automated | PASS | 18s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 6s |
| EO-mcp-stdio-design | EO | automated | PASS | 14s |
| EO-mcp-stdio-explain | EO | automated | PASS | 30s |
| EO-mcp-stdio-export | EO | automated | PASS | 20s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 8s |
| EO-mcp-stdio-plan | EO | automated | PASS | 12s |
| EO-mcp-stdio-report | EO | automated | PASS | 15s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 12s |
| EO-mcp-stdio-trial | EO | automated | PASS | 16s |
| EO-ui-check-spec | EO | automated | PASS | 4s |
| EO-ui-design | EO | automated | PASS | 20s |
| EO-ui-explain | EO | automated | PASS | 34s |
| EO-ui-export | EO | automated | PASS | 22s |
| EO-ui-paper-check | EO | automated | PASS | 14s |
| EO-ui-plan | EO | automated | PASS | 11s |
| EO-ui-report | EO | automated | PASS | 15s |
| EO-ui-sweep | EO | automated | PASS | 11s |
| EO-ui-trial | EO | automated | PASS | 17s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | PASS | 38s |
| LC-deb-install | LC | automated | PASS | 15s |
| LC-deb-reinstall | LC | automated | PASS | 28s |
| LC-deb-uninstall | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-deb-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-deb-upgrade-workspace | LC | automated | PASS | 30s |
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
| LC-rpm-first-run | LC | automated | PASS | 46s |
| LC-rpm-install | LC | automated | PASS | 20s |
| LC-rpm-reinstall | LC | automated | PASS | 128s |
| LC-rpm-uninstall | LC | automated | PASS | 26s |
| LC-rpm-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-rpm-upgrade-workspace | LC | automated | PASS | 50s |
| LC-source-first-run | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-install | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-reinstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-uninstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-update | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-upgrade-workspace | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-tarball-first-run | LC | automated | PASS | 44s |
| LC-tarball-install | LC | automated | PASS | 21s |
| LC-tarball-reinstall | LC | automated | PASS | 24s |
| LC-tarball-uninstall | LC | automated | PASS | 12s |
| LC-tarball-update | LC | automated | FAIL | exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/ |
| LC-tarball-upgrade-workspace | LC | automated | PASS | 30s |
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
| NET-advisor | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_ADVISOR DONE ok=\d+ bad=0/ |
| NET-env-plan | NET | automated | PASS | 10s |
| NET-fetch | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_FETCH DONE ok=\d+ bad=0/ |
| NET-paper-import | NET | automated | PASS | 7s |
| NET-update | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_UPDATE DONE ok=\d+ bad=0/ |
| OPS-advisor | OPS | automated | PASS | 34s |
| OPS-basics | OPS | automated | PASS | 65s |
| OPS-colab | OPS | automated | PASS | 9s |
| OPS-env | OPS | automated | PASS | 13s |
| OPS-paper | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_PAPER DONE ok=\d+ bad=0/ |
| OPS-sweep | OPS | automated | PASS | 46s |
| OPS-trials | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_TRIALS DONE ok=\d+ bad=0/ |
| OPS-unfold | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_UNFOLD DONE ok=\d+ bad=0/ |
| OPS-uninstall | OPS | automated | PASS | 10s |
| PW-001 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-003 | PW | automated | PASS | 7s |
| PW-004 | PW | automated | PASS | 7s |
| PW-005 | PW | automated | PASS | 6s |
| PW-006 | PW | automated | PASS | 5s |
| PW-007 | PW | automated | PASS | 5s |
| PW-009 | PW | automated | PASS | 11s |
| PW-013 | PW | automated | PASS | 11s |
| PW-015 | PW | automated | PASS | 3s |
| PW-017 | PW | automated | PASS | 44s |
| PW-018 | PW | automated | PASS | 43s |
| PW-019 | PW | automated | PASS | 52s |
| PW-020 | PW | automated | PASS | 50s |
| PW-021 | PW | automated | PASS | 40s |
| PW-022 | PW | automated | PASS | 6s |
| PW-024 | PW | automated | PASS | 16s |
| PW-025 | PW | automated | PASS | 16s |
| PW-026 | PW | automated | PASS | 17s |
| PW-027 | PW | automated | PASS | 18s |
| PW-028 | PW | automated | PASS | 19s |
| PW-029 | PW | automated | PASS | 24s |
| PW-031 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-032 | PW | automated | PASS | 23s |
| PW-033 | PW | automated | PASS | 5s |
| PW-034 | PW | automated | PASS | 21s |
| PW-035 | PW | automated | PASS | 33s |
| PW-036 | PW | automated | PASS | 35s |
| PW-037 | PW | automated | PASS | 34s |
| PW-038 | PW | automated | PASS | 4s |
| PW-040 | PW | automated | PASS | 13s |
| PW-041 | PW | automated | PASS | 11s |
| PW-042 | PW | automated | PASS | 10s |
| PW-043 | PW | automated | PASS | 9s |
| PW-044 | PW | automated | PASS | 9s |
| PW-045 | PW | automated | PASS | 3s |
| PW-047 | PW | automated | PASS | 11s |
| PW-048 | PW | automated | PASS | 12s |
| PW-049 | PW | automated | PASS | 10s |
| PW-050 | PW | automated | PASS | 9s |
| PW-051 | PW | automated | PASS | 10s |
| PW-052 | PW | automated | PASS | 3s |
| PW-054 | PW | automated | PASS | 28s |
| PW-055 | PW | automated | PASS | 28s |
| PW-056 | PW | automated | PASS | 26s |
| PW-057 | PW | automated | PASS | 25s |
| PW-058 | PW | automated | PASS | 31s |
| PW-060 | PW | automated | PASS | 31s |
| PW-062 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-063 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-066 | PW | automated | PASS | 7s |
| PW-067 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-068 | PW | automated | PASS | 18s |
| PW-072 | PW | automated | PASS | 32s |
| PW-074 | PW | automated | PASS | 6s |
| PW-076 | PW | automated | PASS | 6s |
| PW-077 | PW | automated | PASS | 7s |
| PW-078 | PW | automated | PASS | 14s |
| PW-080 | PW | automated | PASS | 4s |
| PW-081 | PW | automated | PASS | 4s |
| PW-082 | PW | automated | PASS | 4s |
| PW-083 | PW | automated | PASS | 4s |
| PW-085 | PW | automated | PASS | 11s |
| PW-086 | PW | automated | PASS | 10s |
| PW-087 | PW | automated | PASS | 9s |
| PW-088 | PW | automated | PASS | 9s |
| PW-089 | PW | automated | PASS | 8s |
| PW-090 | PW | automated | PASS | 3s |
| PW-092 | PW | automated | PASS | 10s |
| PW-093 | PW | automated | PASS | 10s |
| PW-094 | PW | automated | PASS | 9s |
| PW-095 | PW | automated | PASS | 8s |
| PW-096 | PW | automated | PASS | 9s |
| PW-097 | PW | automated | PASS | 4s |
| PW-099 | PW | automated | PASS | 15s |
| PW-100 | PW | automated | PASS | 15s |
| PW-101 | PW | automated | PASS | 13s |
| PW-102 | PW | automated | PASS | 13s |
| PW-103 | PW | automated | PASS | 13s |
| PW-104 | PW | automated | PASS | 3s |
| PW-106 | PW | automated | PASS | 11s |
| PW-107 | PW | automated | PASS | 11s |
| PW-108 | PW | automated | PASS | 10s |
| PW-109 | PW | automated | PASS | 10s |
| PW-110 | PW | automated | PASS | 9s |
| PW-111 | PW | automated | PASS | 5s |
| PW-113 | PW | automated | PASS | 15s |
| PW-114 | PW | automated | PASS | 15s |
| PW-115 | PW | automated | PASS | 5s |
| PW-117 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-118 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-120 | PW | automated | PASS | 14s |
| PW-121 | PW | automated | PASS | 11s |
| PW-123 | PW | automated | PASS | 9s |
| PW-124 | PW | automated | PASS | 6s |
| PW-125 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-126 | PW | automated | PASS | 16s |
| PW-127 | PW | automated | PASS | 16s |
| PW-128 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-131 | PW | automated | PASS | 34s |
| PW-132 | PW | automated | PASS | 32s |
| PW-135 | PW | automated | PASS | 6s |
| PW-136 | PW | automated | PASS | 4s |
| PW-138 | PW | automated | PASS | 9s |
| PW-139 | PW | automated | PASS | 9s |
| PW-140 | PW | automated | PASS | 8s |
| PW-141 | PW | automated | PASS | 8s |
| PW-142 | PW | automated | PASS | 9s |
| PW-143 | PW | automated | PASS | 3s |
| PW-145 | PW | automated | PASS | 31s |
| PW-146 | PW | automated | PASS | 30s |
| PW-147 | PW | automated | PASS | 28s |
| PW-148 | PW | automated | PASS | 33s |
| PW-149 | PW | automated | PASS | 36s |
| PW-150 | PW | automated | PASS | 4s |
| PW-152 | PW | automated | PASS | 5s |
| PW-153 | PW | automated | PASS | 18s |
| PW-155 | PW | automated | PASS | 12s |
| PW-157 | PW | automated | PASS | 16s |
| PW-158 | PW | automated | PASS | 6s |
| PW-159 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-162 | PW | automated | PASS | 16s |
| PW-164 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-165 | PW | automated | PASS | 12s |
| PW-166 | PW | automated | PASS | 11s |
| PW-167 | PW | automated | PASS | 11s |
| PW-168 | PW | automated | PASS | 11s |
| PW-169 | PW | automated | PASS | 11s |
| PW-170 | PW | automated | PASS | 11s |
| PW-171 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-172 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-173 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-174 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-175 | PW | automated | PASS | 3s |
| PW-176 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-177 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-178 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-179 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-180 | PW | automated | PASS | 14s |
| PW-181 | PW | automated | PASS | 10s |
| PW-182 | PW | automated | PASS | 11s |
| PW-183 | PW | automated | PASS | 5s |
| PW-187 | PW | automated | PASS | 19s |
| PW-188 | PW | automated | PASS | 19s |
| PW-189 | PW | automated | PASS | 19s |
| PW-190 | PW | automated | PASS | 20s |
| PW-191 | PW | automated | PASS | 21s |
| PW-192 | PW | automated | PASS | 19s |
| PW-193 | PW | automated | PASS | 27s |
| PW-194 | PW | automated | PASS | 27s |
| PW-195 | PW | automated | PASS | 27s |
| PW-196 | PW | automated | PASS | 27s |
| PW-197 | PW | automated | PASS | 27s |
| PW-201 | PW | automated | PASS | 3s |
| PW-202 | PW | automated | PASS | 4s |
| PW-203 | PW | automated | PASS | 4s |
| PW-204 | PW | automated | PASS | 4s |
| PW-205 | PW | automated | PASS | 4s |
| PW-206 | PW | automated | PASS | 4s |
| PW-207 | PW | automated | PASS | 25s |
| PW-208 | PW | automated | PASS | 32s |
| PW-209 | PW | automated | PASS | 11s |
| PW-210 | PW | automated | PASS | 11s |
| PW-211 | PW | automated | PASS | 29s |
| PW-212 | PW | automated | PASS | 15s |
| PW-213 | PW | automated | PASS | 14s |
| PW-214 | PW | automated | PASS | 15s |
| PW-215 | PW | automated | PASS | 12s |
| PW-216 | PW | automated | PASS | 11s |
| PW-217 | PW | automated | PASS | 12s |
| PW-218 | PW | automated | PASS | 4s |
| PW-219 | PW | automated | PASS | 4s |
| PW-220 | PW | automated | PASS | 16s |
| PW-221 | PW | automated | PASS | 16s |
| PW-222 | PW | automated | PASS | 25s |
| PW-223 | PW | automated | PASS | 11s |
| PW-224 | PW | automated | PASS | 10s |
| PW-225 | PW | automated | PASS | 11s |
| PW-226 | PW | automated | PASS | 13s |
| RES-consistency | RES | automated | PASS | 17s |
| RES-leakage | RES | automated | PASS | 16s |
| RES-package | RES | automated | PASS | 20s |
| RES-reproducible | RES | automated | PASS | 20s |
| RES-seed | RES | automated | PASS | 22s |
| RES-verdict | RES | automated | PASS | 44s |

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

## FAIL LC-rpm-update: rpm: update

Reason: exit 1, expected 0; output does not match /LIFECYCLE DONE ok=\d+ bad=0/

```
OK rpm installs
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

## FAIL NET-advisor: a design with an advisor command still finishes; the advisor's HTTPS is its own

Reason: exit 1, expected 0; output does not match /NET_ADVISOR DONE ok=\d+ bad=0/

```
OK the design finishes with the agent command
OK an agent command started by dlnet can use HTTPS: no TLS error
OK curl run by the agent command gets an HTTP answer
BAD the bundle's private library path does not leak into the agent command: ['PWD=/tmp/dlnet-qa.WYngED', 'SUPPORT=/tmp/dlnet-qa-support', 'HOME=/tmp/dlnet-qa.WYngED/home', 'SCRATCH=/tmp/dlnet-qa.WYngED', 'QA_ART=/tmp/dlnet-qm-art/dlnet-qa.WYngED']
NET_ADVISOR DONE ok=3 bad=1
```

## FAIL NET-fetch: MCP dlnet_fetch downloads an https URL (needs --allow-fetch)

Reason: exit 1, expected 0; output does not match /NET_FETCH DONE ok=\d+ bad=0/

```
BAD dlnet_fetch of an https URL: no TLS error: error: download failed: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
BAD the file arrives in the workspace: error: download failed: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
OK a refused connection is a clean error result
OK a file:// URL is refused
OK without --allow-fetch the tool refuses
NET_FETCH DONE ok=3 bad=2
```

## FAIL NET-update: `dlnet update --check` reaches GitHub over HTTPS (frozen bundle has a CA store)

Reason: exit 1, expected 0; output does not match /NET_UPDATE DONE ok=\d+ bad=0/

```
BAD update --check: no TLS error: dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>

BAD update --check reaches GitHub (exit 0 = current, 1 = newer exists, never 2): rc=2 dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>

BAD update --check honours SSL_CERT_FILE: rc=2 dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>

NET_UPDATE DONE ok=0 bad=3
```

## FAIL OPS-paper: operation: paper check / build on a card

Reason: exit 1, expected 0; output does not match /OPS_PAPER DONE ok=\d+ bad=0/

```
OK check passes on a matching card
OK check --json
OK a card whose parameter count is off is reported (exit 1)
BAD a broken YAML card is one clean line: rser.ParserError: while parsing a flow sequence
  in "<unicode string>", line 1, column 8:
    paper: [unclosed
           ^
expected ',' or ']', but got '{'
  in "<unicode string>", line 2, column 5:
      - {
        ^
[PYI-10130:ERROR] Failed to execute script 'entry' due to unhandled exception!

OK build writes a package
BAD a missing card is one clean line: 
  File "dlnet/paper.py", line 89, in load
  File "pathlib.py", line 1027, in read_text
  File "pathlib.py", line 1013, in open
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.VUhGgg/ops/nope.yaml'
[PYI-10180:ERROR] Failed to execute script 'entry' due to unhandled exception!

OPS_PAPER DONE ok=4 bad=2
```

## FAIL OPS-trials: operation: trial train / list / show / curve / report / compare / resume / cancel / promote / delete

Reason: exit 1, expected 0; output does not match /OPS_TRIALS DONE ok=\d+ bad=0/

```
OK a design to train from
OK train finishes and names a trial
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1097, in _main
  File "dlnet/cli.py", line 658, in run_script
  File "<frozen runpy>", line 287, in run_path
  File "<frozen runpy>", line 98, in _run_module_code
  File "<frozen runpy>", line 88, in _run_code
  File "/tmp/dlnet-qa-support/ops.py", line 414, in <module>
    sys.exit({"basics": basics, "trials": trials, "sweep": sweep, "env": env, "unfold": unfold, "advisor": advisor,
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/tmp/dlnet-qa-support/ops.py", line 94, in trials
    rep.check("list shows it", rc == 0 and tid in o, o[-300:])
                                           ^^^^^^^^
TypeError: 'in <string>' requires string as left operand, not dict
[PYI-10262:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL OPS-unfold: operation: deep unfolding on a synthetic inverse problem

Reason: exit 1, expected 0; output does not match /OPS_UNFOLD DONE ok=\d+ bad=0/

```
OK unfold finishes
OK the leaderboard compares with ISTA / FISTA at the same depth
BAD a missing file is one clean line: pl.py", line 454, in load
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.64OZXu/ops/missing.npz'
[PYI-10512:ERROR] Failed to execute script 'entry' due to unhandled exception!

OPS_UNFOLD DONE ok=2 bad=1
```

## FAIL PW-001: cli design on gan, failure missing-file, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1150, in _dispatch_rest
  File "dlnet/gan_run.py", line 207, in run
  File "dlnet/gan_run.py", line 215, in _run
  File "dlnet/gan_run.py", line 196, in _data
  File "dlnet/array_data.py", line 295, in load_x
  File "numpy/lib/_npyio_impl.py", line 454, in load
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.59hvkC/work/ws/data/data.npz'
[PYI-11083:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [missing-file]: a traceback reached the user:
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1150, in _dispatch_rest
  File "dlnet/gan_run.py", line 207, in run
  File "dlnet/gan_run.py", line 215, in _run
  File "dlnet/gan_run.py", line 196, in _data
  File "dlnet/array_data.py", line 295, in load_x
  File "numpy/lib/_npyio_impl.py", line 454, in load
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.59hvkC/work/ws/data/data.npz'
[PYI-11083:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-031: cli trial on image, failure ctrl-c, path relative

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
dules/module.py", line 1787, in _wrapped_call_impl
  File "torch/nn/modules/module.py", line 1798, in _call_impl
  File "dlnet/zoo/ops_more.py", line 580, in forward
  File "torch/nn/modules/module.py", line 1787, in _wrapped_call_impl
  File "torch/nn/modules/module.py", line 1798, in _call_impl
  File "torch/nn/modules/conv.py", line 565, in forward
  File "torch/nn/modules/conv.py", line 560, in _conv_forward
  File "torch/utils/_device.py", line 122, in __torch_function__
  File "torch/_meta_registrations.py", line 2982, in meta_conv
  File "torch/_prims_common/wrappers.py", line 291, in _fn
KeyboardInterrupt
[PYI-14986:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-062: ui trial on tab-binary, failure empty-dataset, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
line 98, in _run_module_code", "  File \"<frozen runpy>\", line 88, in _run_code", "  File \"/tmp/dlnet-qa.i3wP3E/donn\u00e9es-\u65e5\u672c\u8a9e/ws/trials/tr-261215-151646-c4d9/package/train.py\", line 27, in <module>", "    data = core.prepare(X, y, cfg[\"task\"], seed=cfg[\"split_seed\"])", "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^", "  File \"/tmp/dlnet-qa.i3wP3E/donn\u00e9es-\u65e5\u672c\u8a9e/ws/trials/tr-261215-151646-c4d9/package/core.py\", line 205, in prepare", "    raise ValueError(", "ValueError: too few samples (0) for a 60/20/20 split: train=0 val=0 test=0", "[PYI-18594:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
ROW FAIL Fail: ui trial [empty-dataset]: a traceback reached the user:
58, in run_script", "  File \"<frozen runpy>\", line 287, in run_path", "  File \"<frozen runpy>\", line 98, in _run_module_code", "  File \"<frozen runpy>\", line 88, in _run_code", "  File \"/tmp/dlnet-qa.i3wP3E/donn\u00e9es-\u65e5\u672c\u8a9e/ws/trials/tr-261215-151646-c4d9/package/train.py\", line 27, in <module>", "    data = core.prepare(X, y, cfg[\"task\"], seed=cfg[\"split_seed\"])", "           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^", "  File \"/tmp/dlnet-qa.i3wP3E/donn\u00e9es-\u65e5\u672c\u8a9e/ws/trials/tr-261215-151646-c4d9/package/core.py\", line 205, in prepare", "    raise ValueError(", "ValueError: too few samples (0) for a 60/20/20 split: train=0 val=0 test=0", "[PYI-18594:ERROR] Failed to execute script 'entry' due to unhandled exception!"], "ok": false}
```

## FAIL PW-063: cli notebook on tab-binary, failure missing-file, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=True rc=0
[notebook] /tmp/dlnet-qa.4DTneJ/work/ws/runs/r0/baselines.ipynb and architecture.svg in 1 package(s)

ROW FAIL Fail: cli notebook [missing-file]: succeeded but the product must refuse this input
```

## FAIL PW-067: cli design on tab-binary, failure out-of-disk, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.p8BsY0/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-18949:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [out-of-disk]: a traceback reached the user:
ARNING: spent 12 of a 6s budget (+101.1%)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.p8BsY0/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-18949:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-117: mcp-http trial on tab-multiclass, failure sigkill-resume, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
server killed with SIGKILL
ROW FAIL Fail: processes survive the kill: ['/opt/dlnet/dlnet design --data /tmp/dlnet-qa.JeSMhA/work/ws/data/data.csv --out /tmp/dlnet-qa.JeSMhA/work/ws/runs/r1 --budget 40s --topk 1 --target y ']
```

## FAIL PW-118: mcp-http sweep on tab-multiclass, failure sigterm-resume, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
server killed with SIGTERM
ROW FAIL Fail: processes survive the kill: ['/opt/dlnet/dlnet design --data /tmp/dlnet-qa.n578rv/donnees-日本語/ws/data/data.csv --out /tmp/dlnet-qa.n578rv/donnees-日本語/ws/runs/r1 --budget 40s --topk 1 --target y ']
```

## FAIL PW-125: cli design on tab-regression, failure nan-data, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/reference.py", line 42, in run_reference
  File "sklearn/linear_model/_ridge.py", line 1290, in predict
  File "sklearn/linear_model/_base.py", line 316, in predict
  File "sklearn/linear_model/_base.py", line 294, in _decision_function
  File "sklearn/utils/validation.py", line 3041, in validate_data
  File "sklearn/utils/validation.py", line 1083, in check_array
  File "sklearn/utils/validation.py", line 133, in _assert_all_finite
  File "sklearn/utils/validation.py", line 182, in _assert_all_finite_element_wise
ValueError: Input X contains infinity or a value too large for dtype('float32').
[PYI-25533:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [nan-data]: a traceback reached the user:
ign
  File "dlnet/cli.py", line 276, in _design
  File "dlnet/plugins/tabular.py", line 117, in reference
  File "dlnet/reference.py", line 42, in run_reference
  File "sklearn/linear_model/_ridge.py", line 1290, in predict
  File "sklearn/linear_model/_base.py", line 316, in predict
  File "sklearn/linear_model/_base.py", line 294, in _decision_function
  File "sklearn/utils/validation.py", line 3041, in validate_data
  File "sklearn/utils/validation.py", line 1083, in check_array
  File "sklearn/utils/validation.py", line 133, in _assert_all_finite
  File "sklearn/utils/validation.py", line 182, in _assert_all_finite_element_wise
ValueError: Input X contains infinity or a value too large for dtype('float32').
[PYI-25533:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-128: mcp-http design on tab-regression, failure out-of-disk, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
\"dlnet/cli.py\", line 583, in _design", "  File \"dlnet/export.py\", line 299, in export", "  File \"shutil.py\", line 435, in copy", "  File \"shutil.py\", line 273, in copyfile", "  File \"shutil.py\", line 170, in _fastcopy_sendfile", "  File \"shutil.py\", line 150, in _fastcopy_sendfile", "OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.TFB5oa/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'", "[PYI-25874:ERROR] Failed to execute script 'entry' due to unhandled exception!", "[search] 88 candidates, rungs=(4, 12, 30)", "[search] rung 1 (4 ep): kept 1; best val=-0.3426", "[search] time budget reached; ranking with what is done"], "ok": false}
ROW FAIL Fail: mcp-http design [out-of-disk]: a traceback reached the user:
et/cli.py\", line 1151, in _dispatch_rest", "  File \"dlnet/cli.py\", line 192, in design", "  File \"dlnet/cli.py\", line 583, in _design", "  File \"dlnet/export.py\", line 299, in export", "  File \"shutil.py\", line 435, in copy", "  File \"shutil.py\", line 273, in copyfile", "  File \"shutil.py\", line 170, in _fastcopy_sendfile", "  File \"shutil.py\", line 150, in _fastcopy_sendfile", "OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.TFB5oa/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'", "[PYI-25874:ERROR] Failed to execute script 'entry' due to unhandled exception!", "[search] 88 candidates, rungs=(4, 12, 30)", "[search] rung 1 (4 ep): kept 1; best val=-0.3426", "[search] time budget reached; ranking with what is done"], "ok": false}
```

## FAIL PW-159: ui design on tab-binary, failure out-of-disk, path relative

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
result: ok=False rc=None
 \"dlnet/cli.py\", line 583, in _design", "  File \"dlnet/export.py\", line 299, in export", "  File \"shutil.py\", line 435, in copy", "  File \"shutil.py\", line 273, in copyfile", "  File \"shutil.py\", line 170, in _fastcopy_sendfile", "  File \"shutil.py\", line 150, in _fastcopy_sendfile", "OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.8ivIDZ/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'", "[PYI-29605:ERROR] Failed to execute script 'entry' due to unhandled exception!", "[search] 88 candidates, rungs=(4, 12, 30)", "[search] rung 1 (4 ep): kept 1; best val=0.9787", "[search] time budget reached; ranking with what is done"], "ok": false}
ROW FAIL Fail: ui design [out-of-disk]: a traceback reached the user:
net/cli.py\", line 1151, in _dispatch_rest", "  File \"dlnet/cli.py\", line 192, in design", "  File \"dlnet/cli.py\", line 583, in _design", "  File \"dlnet/export.py\", line 299, in export", "  File \"shutil.py\", line 435, in copy", "  File \"shutil.py\", line 273, in copyfile", "  File \"shutil.py\", line 170, in _fastcopy_sendfile", "  File \"shutil.py\", line 150, in _fastcopy_sendfile", "OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.8ivIDZ/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'", "[PYI-29605:ERROR] Failed to execute script 'entry' due to unhandled exception!", "[search] 88 candidates, rungs=(4, 12, 30)", "[search] rung 1 (4 ep): kept 1; best val=0.9787", "[search] time budget reached; ranking with what is done"], "ok": false}
```

## FAIL PW-164: cli paper-check on tab-binary, failure bad-json, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
expected ',' or ']', but got '{'
  in "<unicode string>", line 2, column 5:
      - {
        ^
[PYI-29692:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli paper-check [bad-json]: a traceback reached the user:
structor.py", line 49, in get_single_data
  File "yaml/composer.py", line 36, in get_single_node
  File "yaml/composer.py", line 55, in compose_document
  File "yaml/composer.py", line 84, in compose_node
  File "yaml/composer.py", line 133, in compose_mapping_node
  File "yaml/composer.py", line 82, in compose_node
  File "yaml/composer.py", line 110, in compose_sequence_node
  File "yaml/parser.py", line 98, in check_event
  File "yaml/parser.py", line 483, in parse_flow_sequence_entry
yaml.parser.ParserError: while parsing a flow sequence
  in "<unicode string>", line 1, column 8:
    paper: [unclosed
           ^
expected ',' or ']', but got '{'
  in "<unicode string>", line 2, column 5:
      - {
        ^
[PYI-29692:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-171: cli design on tab-binary, failure ctrl-c, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
 <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 406, in _design
  File "dlnet/search.py", line 357, in run_search
  File "dlnet/search.py", line 53, in cost
  File "dlnet/core.py", line 514, in probe_epoch_seconds
  File "torch/_tensor.py", line 623, in backward
  File "torch/autograd/__init__.py", line 395, in backward
  File "torch/autograd/graph.py", line 1113, in _engine_run_backward
KeyboardInterrupt
[PYI-30827:ERROR] Failed to execute script 'entry' due to unhandled exception!
[search] 86 candidates, rungs=(4, 12, 30)
```

## FAIL PW-172: cli design on tab-binary, failure ctrl-c, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
oo_glu', 'zoo_glu_tt_linear', 'zoo_lowrank_linear', 'zoo_lowrank_linear_moe', 'zoo_mlp', 'zoo_mlp_moe', 'zoo_mlp_realmlp']
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 322, in _design
  File "dlnet/proxies.py", line 157, in score
  File "dlnet/proxies.py", line 150, in <lambda>
  File "dlnet/proxies.py", line 45, in naswot
  File "copy.py", line 145, in deepcopy
KeyboardInterrupt
[PYI-31069:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-173: cli design on tab-binary, failure ctrl-c, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
st recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 322, in _design
  File "dlnet/proxies.py", line 157, in score
  File "dlnet/proxies.py", line 154, in <lambda>
  File "dlnet/proxies.py", line 108, in zico
  File "torch/_tensor.py", line 623, in backward
  File "torch/autograd/__init__.py", line 395, in backward
  File "torch/autograd/graph.py", line 1113, in _engine_run_backward
KeyboardInterrupt
[PYI-31135:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-174: cli design on tab-binary, failure ctrl-c, path xdg-config

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
e 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 322, in _design
  File "dlnet/proxies.py", line 157, in score
  File "dlnet/proxies.py", line 154, in <lambda>
  File "dlnet/proxies.py", line 107, in zico
  File "torch/nn/modules/module.py", line 2979, in zero_grad
  File "torch/nn/modules/module.py", line 2700, in parameters
  File "torch/nn/modules/module.py", line 2733, in named_parameters
  File "torch/nn/modules/module.py", line 2667, in _named_members
  File "torch/_tensor.py", line 1234, in __hash__
KeyboardInterrupt
[PYI-31425:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-176: cli design on tab-binary, failure nan-data, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/plugins/tabular.py", line 117, in reference
  File "dlnet/reference.py", line 42, in run_reference
  File "sklearn/linear_model/_base.py", line 414, in predict
  File "sklearn/linear_model/_base.py", line 389, in decision_function
  File "sklearn/utils/validation.py", line 3041, in validate_data
  File "sklearn/utils/validation.py", line 1083, in check_array
  File "sklearn/utils/validation.py", line 133, in _assert_all_finite
  File "sklearn/utils/validation.py", line 182, in _assert_all_finite_element_wise
ValueError: Input X contains infinity or a value too large for dtype('float32').
[PYI-31694:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [nan-data]: a traceback reached the user:
 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 276, in _design
  File "dlnet/plugins/tabular.py", line 117, in reference
  File "dlnet/reference.py", line 42, in run_reference
  File "sklearn/linear_model/_base.py", line 414, in predict
  File "sklearn/linear_model/_base.py", line 389, in decision_function
  File "sklearn/utils/validation.py", line 3041, in validate_data
  File "sklearn/utils/validation.py", line 1083, in check_array
  File "sklearn/utils/validation.py", line 133, in _assert_all_finite
  File "sklearn/utils/validation.py", line 182, in _assert_all_finite_element_wise
ValueError: Input X contains infinity or a value too large for dtype('float32').
[PYI-31694:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-177: cli design on tab-binary, failure out-of-disk, path home-unset

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.Igx2bv/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-31776:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [out-of-disk]: a traceback reached the user:
 WARNING: spent 7 of a 6s budget (+11.2%)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.Igx2bv/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-31776:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-178: cli design on tab-binary, failure out-of-disk, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.2xUJ5h/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-31839:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [out-of-disk]: a traceback reached the user:
 WARNING: spent 7 of a 6s budget (+23.4%)
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.2xUJ5h/work/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-31839:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-179: cli design on tab-binary, failure out-of-disk, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.t7gAwH/my work dir/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-32134:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli design [out-of-disk]: a traceback reached the user:
 hparams 0.0s/0ep, export 0.0s/0ep
Traceback (most recent call last):
  File "entry.py", line 10, in <module>
  File "dlnet/cli.py", line 1042, in main
  File "dlnet/cli.py", line 1098, in _main
  File "dlnet/cli.py", line 1151, in _dispatch_rest
  File "dlnet/cli.py", line 192, in design
  File "dlnet/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.t7gAwH/my work dir/ws/runs/r1/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-32134:ERROR] Failed to execute script 'entry' due to unhandled exception!
```
