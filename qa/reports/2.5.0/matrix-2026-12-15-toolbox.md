# QA matrix run - DLNet 2.5.0 on toolbox

Date: 2026-12-15  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.5.0  

Totals: 129 PASS, 15 FAIL, 33 SKIPPED, 55 NOT RUN

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CLI-colab | CLI | automated | PASS | 51s |
| CLI-completion | CLI | automated | PASS | 14s |
| CLI-design | CLI | automated | PASS | 236s |
| CLI-dlnet | CLI | automated | PASS | 13s |
| CLI-doctor | CLI | automated | PASS | 16s |
| CLI-env | CLI | automated | PASS | 36s |
| CLI-gan | CLI | automated | PASS | 55s |
| CLI-info | CLI | automated | PASS | 10s |
| CLI-latex | CLI | automated | PASS | 16s |
| CLI-mcp | CLI | automated | PASS | 93s |
| CLI-notebook | CLI | automated | PASS | 36s |
| CLI-paper | CLI | automated | PASS | 60s |
| CLI-plan | CLI | automated | PASS | 172s |
| CLI-quickstart | CLI | automated | PASS | 9s |
| CLI-run-script | CLI | automated | PASS | 12s |
| CLI-selfcheck | CLI | automated | PASS | 6s |
| CLI-serve | CLI | automated | PASS | 67s |
| CLI-standalone | CLI | automated | PASS | 12s |
| CLI-sweep | CLI | automated | PASS | 52s |
| CLI-trials | CLI | automated | PASS | 44s |
| CLI-ui | CLI | automated | PASS | 10s |
| CLI-unfold | CLI | automated | PASS | 21s |
| CLI-uninstall | CLI | automated | PASS | 12s |
| CLI-update | CLI | automated | PASS | 11s |
| CLI-zoo | CLI | automated | PASS | 5s |
| CLIENT-antigravity | CLIENT | automated | PASS | 17s |
| CLIENT-claude | CLIENT | automated | PASS | 17s |
| CLIENT-claude-desktop | CLIENT | automated | FAIL | exit 1, expected 0; output does not match /CLIENT_CLAUDE_DESKTOP DONE ok=\d+ bad=0/ |
| CLIENT-codex | CLIENT | automated | FAIL | exit 1, expected 0; output does not match /CLIENT_CODEX DONE ok=\d+ bad=0/ |
| CLIENT-cursor | CLIENT | automated | PASS | 17s |
| CLIENT-gemini | CLIENT | automated | PASS | 17s |
| CLIENT-vscode | CLIENT | automated | FAIL | exit 1, expected 0; output does not match /CLIENT_VSCODE DONE ok=\d+ bad=0/ |
| DD-gan | DD | automated | PASS | 7s |
| DD-graph | DD | automated | PASS | 10s |
| DD-hsi | DD | automated | PASS | 42s |
| DD-hsi-sr | DD | automated | PASS | 24s |
| DD-image | DD | automated | PASS | 45s |
| DD-reconstruction | DD | automated | PASS | 11s |
| DD-recsys | DD | automated | PASS | 21s |
| DD-segmentation | DD | automated | PASS | 44s |
| DD-tab-binary | DD | automated | PASS | 20s |
| DD-tab-categorical | DD | automated | PASS | 22s |
| DD-tab-dup-columns | DD | automated | PASS | 22s |
| DD-tab-idcol | DD | automated | PASS | 22s |
| DD-tab-large | DD | automated | PASS | 37s |
| DD-tab-missing | DD | automated | PASS | 24s |
| DD-tab-multiclass | DD | automated | PASS | 25s |
| DD-tab-regression | DD | automated | PASS | 23s |
| DD-tab-tiny | DD | automated | PASS | 20s |
| DD-timeseries | DD | automated | PASS | 74s |
| EO-cli-design | EO | automated | PASS | 29s |
| EO-cli-notebook | EO | automated | PASS | 30s |
| EO-cli-paper-check | EO | automated | PASS | 11s |
| EO-cli-plan | EO | automated | PASS | 21s |
| EO-cli-report | EO | automated | PASS | 30s |
| EO-cli-standalone | EO | automated | PASS | 21s |
| EO-cli-sweep | EO | automated | PASS | 19s |
| EO-cli-trial | EO | automated | PASS | 22s |
| EO-mcp-http-check-spec | EO | automated | PASS | 6s |
| EO-mcp-http-design | EO | automated | PASS | 12s |
| EO-mcp-http-explain | EO | automated | PASS | 25s |
| EO-mcp-http-export | EO | automated | PASS | 16s |
| EO-mcp-http-paper-check | EO | automated | PASS | 5s |
| EO-mcp-http-plan | EO | automated | PASS | 9s |
| EO-mcp-http-report | EO | automated | PASS | 18s |
| EO-mcp-http-sweep | EO | automated | PASS | 13s |
| EO-mcp-http-trial | EO | automated | PASS | 22s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 6s |
| EO-mcp-stdio-design | EO | automated | PASS | 28s |
| EO-mcp-stdio-explain | EO | automated | PASS | 76s |
| EO-mcp-stdio-export | EO | automated | PASS | 36s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 17s |
| EO-mcp-stdio-plan | EO | automated | PASS | 27s |
| EO-mcp-stdio-report | EO | automated | PASS | 44s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 33s |
| EO-mcp-stdio-trial | EO | automated | PASS | 38s |
| EO-ui-check-spec | EO | automated | PASS | 10s |
| EO-ui-design | EO | automated | PASS | 26s |
| EO-ui-explain | EO | automated | PASS | 64s |
| EO-ui-export | EO | automated | PASS | 33s |
| EO-ui-paper-check | EO | automated | PASS | 15s |
| EO-ui-plan | EO | automated | PASS | 23s |
| EO-ui-report | EO | automated | PASS | 39s |
| EO-ui-sweep | EO | automated | PASS | 28s |
| EO-ui-trial | EO | automated | PASS | 31s |
| LC-container-first-run | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-install | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-reinstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-uninstall | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-update | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-container-upgrade-workspace | LC | human | NOT RUN | human tier: container cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-deb-first-run | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-deb-install | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-deb-reinstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-deb-uninstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-deb-update | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-deb-upgrade-workspace | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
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
| LC-rpm-first-run | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-rpm-install | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-rpm-reinstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-rpm-uninstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-rpm-update | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-rpm-upgrade-workspace | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-source-first-run | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-install | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-reinstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-uninstall | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-update | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-source-upgrade-workspace | LC | human | NOT RUN | human tier: source cannot be installed by this runner (another platform or a heavy toolchain) |
| LC-tarball-first-run | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-tarball-install | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-tarball-reinstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-tarball-uninstall | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-tarball-update | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
| LC-tarball-upgrade-workspace | LC | automated | SKIPPED | isolated install scenarios run in fresh containers only (use --target container) |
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
| MCP-http-open | MCP | automated | PASS | 10s |
| MCP-http-token | MCP | automated | PASS | 11s |
| MCP-stdio | MCP | automated | PASS | 59s |
| NET-advisor | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_ADVISOR DONE ok=\d+ bad=0/ |
| NET-env-plan | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_ENV_PLAN DONE ok=\d+ bad=0/ |
| NET-fetch | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_FETCH DONE ok=\d+ bad=0/ |
| NET-paper-import | NET | automated | PASS | 11s |
| NET-update | NET | automated | FAIL | exit 1, expected 0; output does not match /NET_UPDATE DONE ok=\d+ bad=0/ |
| OPS-advisor | OPS | automated | PASS | 64s |
| OPS-basics | OPS | automated | PASS | 121s |
| OPS-colab | OPS | automated | PASS | 23s |
| OPS-env | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_ENV DONE ok=\d+ bad=0/ |
| OPS-paper | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_PAPER DONE ok=\d+ bad=0/ |
| OPS-sweep | OPS | automated | PASS | 114s |
| OPS-trials | OPS | automated | PASS | 437s |
| OPS-unfold | OPS | automated | FAIL | exit 1, expected 0; output does not match /OPS_UNFOLD DONE ok=\d+ bad=0/ |
| OPS-uninstall | OPS | automated | PASS | 26s |
| PW-002 | PW | automated | PASS | 39s |
| PW-008 | PW | automated | PASS | 12s |
| PW-010 | PW | automated | PASS | 10s |
| PW-011 | PW | automated | PASS | 8s |
| PW-012 | PW | automated | PASS | 10s |
| PW-014 | PW | automated | PASS | 9s |
| PW-016 | PW | automated | PASS | 76s |
| PW-023 | PW | automated | PASS | 41s |
| PW-030 | PW | automated | PASS | 82s |
| PW-039 | PW | automated | PASS | 26s |
| PW-046 | PW | automated | PASS | 26s |
| PW-053 | PW | automated | PASS | 58s |
| PW-059 | PW | automated | PASS | 7s |
| PW-061 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-064 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-065 | PW | automated | PASS | 24s |
| PW-069 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-070 | PW | automated | PASS | 48s |
| PW-071 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-073 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-075 | PW | automated | PASS | 8s |
| PW-079 | PW | automated | PASS | 11s |
| PW-084 | PW | automated | PASS | 21s |
| PW-091 | PW | automated | PASS | 24s |
| PW-098 | PW | automated | PASS | 27s |
| PW-105 | PW | automated | PASS | 22s |
| PW-112 | PW | automated | PASS | 7s |
| PW-116 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-119 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-122 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-129 | PW | automated | PASS | 28s |
| PW-130 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-133 | PW | automated | PASS | 53s |
| PW-134 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-137 | PW | automated | PASS | 20s |
| PW-144 | PW | automated | PASS | 12s |
| PW-151 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-154 | PW | automated | PASS | 31s |
| PW-156 | PW | automated | PASS | 15s |
| PW-160 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-161 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-164 | PW | automated | PASS | 21s |
| PW-185 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-186 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-187 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-199 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-200 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-201 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| RES-consistency | RES | automated | PASS | 24s |
| RES-leakage | RES | automated | PASS | 23s |
| RES-package | RES | automated | PASS | 28s |
| RES-reproducible | RES | automated | PASS | 30s |
| RES-seed | RES | automated | PASS | 33s |
| RES-verdict | RES | automated | PASS | 71s |
| UI-browser | UI | automated | PASS | 101s |
| UI-http | UI | automated | PASS | 8s |
| UI-keyboard | UI | human | NOT RUN | human tier: needs a driven browser session (key events, killing the server mid page); Chromium here is only used for dump-dom and screenshots |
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
- UI-keyboard: dashboard by keyboard only and error states that need a dead server (human tier: needs a driven browser session (key events, killing the server mid page); Chromium here is only used for dump-dom and screenshots)
  - steps: `dlnet ui`; with Tab / Shift+Tab / Enter only open every tab of every section and submit `Start > New design`; stop the server and check the page shows the offline error with a Retry that works after restart; wait out the page token and check the expired message.

## FAIL CLIENT-claude-desktop: register / list / unregister the claude-desktop client in a throwaway HOME

Reason: exit 1, expected 0; output does not match /CLIENT_CLAUDE_DESKTOP DONE ok=\d+ bad=0/

```
OK home is throwaway
OK register stdio
OK list shows it registered
BAD config is under HOME: /opt/ai-sandbox/home/.config/Claude/claude_desktop_config.json
OK config names dlnet mcp --stdio
OK register twice is idempotent
OK a remote url is refused in words
OK unregister
OK list shows it gone
OK unregister twice does not crash
OK uninstall dry-run runs
OK the real HOME was not written
CLIENT_CLAUDE_DESKTOP DONE ok=11 bad=1
```

## FAIL CLIENT-codex: register / list / unregister the codex client in a throwaway HOME

Reason: exit 1, expected 0; output does not match /CLIENT_CODEX DONE ok=\d+ bad=0/

```
OK home is throwaway
OK register stdio
OK list shows it registered
BAD config is under HOME: /opt/ai-sandbox/home/.codex/config.toml
OK config names dlnet mcp --stdio
OK register twice is idempotent
OK register a remote url
OK unregister
OK list shows it gone
OK unregister twice does not crash
OK uninstall dry-run runs
OK the real HOME was not written
CLIENT_CODEX DONE ok=11 bad=1
```

## FAIL CLIENT-vscode: register / list / unregister the vscode client in a throwaway HOME

Reason: exit 1, expected 0; output does not match /CLIENT_VSCODE DONE ok=\d+ bad=0/

```
OK home is throwaway
OK register stdio
OK list shows it registered
BAD config is under HOME: /opt/ai-sandbox/home/.config/Code/User/mcp.json
OK config names dlnet mcp --stdio
OK register twice is idempotent
OK register a remote url
OK unregister
OK list shows it gone
OK unregister twice does not crash
OK uninstall dry-run runs
OK the real HOME was not written
CLIENT_VSCODE DONE ok=11 bad=1
```

## FAIL NET-advisor: a design with an advisor command still finishes; the advisor's HTTPS is its own

Reason: exit 1, expected 0; output does not match /NET_ADVISOR DONE ok=\d+ bad=0/

```
OK the design finishes with the agent command
OK an agent command started by dlnet can use HTTPS: no TLS error
OK curl run by the agent command gets an HTTP answer
BAD the bundle's private library path does not leak into the agent command: ['PWD=/tmp/dlnet-qa.j2HrHW', 'SUPPORT=/tmp/dlnet-qa-support', 'HOME=/tmp/dlnet-qa.j2HrHW/home', 'SCRATCH=/tmp/dlnet-qa.j2HrHW', 'QA_ART=/tmp/dlnet-qm-art/dlnet-qa.j2HrHW']
NET_ADVISOR DONE ok=3 bad=1
```

## FAIL NET-env-plan: `dlnet env plan` asks the torch wheel index over HTTPS

Reason: exit 1, expected 0; output does not match /NET_ENV_PLAN DONE ok=\d+ bad=0/

```
OK env plan: no TLS error
OK env plan answers
OK env setup --dry-run asks the wheel index: no TLS error
BAD the dry run answers with the wheel it chose: [env] cuda: chosen with --wheel
dlnet env: the packaged program has no pip: use the container, or install DLNet with pip

NET_ENV_PLAN DONE ok=3 bad=1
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

## FAIL OPS-env: operation: env scan / plan / status / setup --dry-run

Reason: exit 1, expected 0; output does not match /OPS_ENV DONE ok=\d+ bad=0/

```
OK env scan
OK env plan
OK env status
OK env setup
BAD setup --dry-run --wheel cpu answers with the wheel it chose: [env] cuda: chosen with --wheel
dlnet env: the packaged program has no pip: use the container, or install DLNet with pip

OK setup --auto does nothing without a GPU
OPS_ENV DONE ok=5 bad=1
```

## FAIL OPS-paper: operation: paper check / build on a card

Reason: exit 1, expected 0; output does not match /OPS_PAPER DONE ok=\d+ bad=0/

```
OK check passes on a matching card
OK check --json
OK a card whose parameter count is off is reported (exit 1)
BAD a broken YAML card is one clean line: er.ParserError: while parsing a flow sequence
  in "<unicode string>", line 1, column 8:
    paper: [unclosed
           ^
expected ',' or ']', but got '{'
  in "<unicode string>", line 2, column 5:
      - {
        ^
[PYI-3582556:ERROR] Failed to execute script 'entry' due to unhandled exception!

OK build writes a package
BAD a missing card is one clean line:  File "dlnet/paper.py", line 89, in load
  File "pathlib.py", line 1027, in read_text
  File "pathlib.py", line 1013, in open
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.DAnlzW/ops/nope.yaml'
[PYI-3583746:ERROR] Failed to execute script 'entry' due to unhandled exception!

OPS_PAPER DONE ok=4 bad=2
```

## FAIL OPS-unfold: operation: deep unfolding on a synthetic inverse problem

Reason: exit 1, expected 0; output does not match /OPS_UNFOLD DONE ok=\d+ bad=0/

```
OK unfold finishes
OK the leaderboard compares with ISTA / FISTA at the same depth
BAD a missing file is one clean line: .py", line 454, in load
FileNotFoundError: [Errno 2] No such file or directory: '/tmp/dlnet-qa.bv2WVu/ops/missing.npz'
[PYI-3584300:ERROR] Failed to execute script 'entry' due to unhandled exception!

OPS_UNFOLD DONE ok=2 bad=1
```

## FAIL PW-061: cli design on tab-binary, failure ctrl-c, path absolute

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
mportlib._bootstrap>", line 1360, in _find_and_load
  File "<frozen importlib._bootstrap>", line 1331, in _find_and_load_unlocked
  File "<frozen importlib._bootstrap>", line 935, in _load_unlocked
  File "pyimod02_importers.py", line 457, in exec_module
  File "torch/_dynamo/convert_frame.py", line 1223, in <module>
  File "dataclasses.py", line 1275, in dataclass
  File "dataclasses.py", line 1265, in wrap
  File "dataclasses.py", line 1063, in _process_class
  File "dataclasses.py", line 619, in _init_fn
  File "dataclasses.py", line 473, in _create_fn
  File "<string>", line 0, in <module>
KeyboardInterrupt
[PYI-3594688:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-064: cli plan on tab-binary, failure nan-data, path home-unset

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
[PYI-3595157:ERROR] Failed to execute script 'entry' due to unhandled exception!

ROW FAIL Fail: cli plan [nan-data]: a traceback reached the user:
i.py", line 1067, in _main
  File "dlnet/plan.py", line 286, in run
  File "dlnet/plan.py", line 135, in make
  File "dlnet/plugins/tabular.py", line 117, in reference
  File "dlnet/reference.py", line 42, in run_reference
  File "sklearn/linear_model/_base.py", line 414, in predict
  File "sklearn/linear_model/_base.py", line 389, in decision_function
  File "sklearn/utils/validation.py", line 3041, in validate_data
  File "sklearn/utils/validation.py", line 1083, in check_array
  File "sklearn/utils/validation.py", line 133, in _assert_all_finite
  File "sklearn/utils/validation.py", line 182, in _assert_all_finite_element_wise
ValueError: Input X contains infinity or a value too large for dtype('float32').
[PYI-3595157:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-071: mcp-stdio trial on tab-binary, failure sigterm-resume, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
server killed with SIGTERM
ROW FAIL Fail: processes survive the kill: ['/opt/dlnet/dlnet design --data /tmp/dlnet-qa.J7z5G3/work/ws/data/data.csv --out /tmp/dlnet-qa.J7z5G3/work/ws/runs/r1 --budget 40s --topk 1 --target y ']
```

## FAIL PW-116: mcp-stdio trial on tab-multiclass, failure out-of-disk, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not prepare a run: t/cli.py", line 583, in _design
  File "dlnet/export.py", line 299, in export
  File "shutil.py", line 435, in copy
  File "shutil.py", line 273, in copyfile
  File "shutil.py", line 170, in _fastcopy_sendfile
  File "shutil.py", line 150, in _fastcopy_sendfile
OSError: [Errno 27] File too large: '/opt/dlnet/_internal/dlnet/core.py' -> '/tmp/dlnet-qa.MHAZHf/donnees-日本語/ws/runs/r0/.dlnet_export_tmp/top1_mlp/core.py'
[PYI-3601787:ERROR] Failed to execute script 'entry' due to unhandled exception!
```

## FAIL PW-122: cli trial on tab-regression, failure ctrl-c, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code 1
ROW FAIL Fail: Ctrl-C printed a traceback:
y", line 249, in inner
  File "torch/_library/custom_ops.py", line 310, in __init__
  File "torch/_library/custom_ops.py", line 762, in _register_to_dispatcher
  File "torch/_library/custom_ops.py", line 798, in _register_fake_dispatcher_impl
  File "torch/library.py", line 333, in _register_fake
  File "torch/_library/utils.py", line 45, in get_source
  File "inspect.py", line 1718, in getframeinfo
  File "inspect.py", line 1090, in findsource
  File "inspect.py", line 1016, in getmodule
  File "<frozen posixpath>", line 424, in realpath
  File "<frozen posixpath>", line 468, in _joinrealpath
KeyboardInterrupt
[PYI-3603464:ERROR] Failed to execute script 'entry' due to unhandled exception!
```
