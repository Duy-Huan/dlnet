# QA matrix run - DLNet 2.5.0 on toolbox

Date: 2026-12-16  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.5.0  

Totals: 166 PASS, 2 FAIL, 33 SKIPPED, 55 NOT RUN

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CLI-colab | CLI | automated | PASS | 16s |
| CLI-completion | CLI | automated | PASS | 4s |
| CLI-design | CLI | automated | PASS | 97s |
| CLI-dlnet | CLI | automated | PASS | 4s |
| CLI-doctor | CLI | automated | PASS | 7s |
| CLI-env | CLI | automated | PASS | 12s |
| CLI-gan | CLI | automated | PASS | 20s |
| CLI-info | CLI | automated | PASS | 4s |
| CLI-latex | CLI | automated | PASS | 6s |
| CLI-mcp | CLI | automated | PASS | 35s |
| CLI-notebook | CLI | automated | PASS | 13s |
| CLI-paper | CLI | automated | PASS | 22s |
| CLI-plan | CLI | automated | PASS | 107s |
| CLI-plugins | CLI | automated | PASS | 4s |
| CLI-quickstart | CLI | automated | PASS | 4s |
| CLI-run-script | CLI | automated | PASS | 5s |
| CLI-selfcheck | CLI | automated | PASS | 3s |
| CLI-serve | CLI | automated | PASS | 29s |
| CLI-standalone | CLI | automated | PASS | 4s |
| CLI-start | CLI | automated | PASS | 12s |
| CLI-sweep | CLI | automated | PASS | 28s |
| CLI-trials | CLI | automated | PASS | 40s |
| CLI-ui | CLI | automated | PASS | 9s |
| CLI-unfold | CLI | automated | PASS | 26s |
| CLI-uninstall | CLI | automated | PASS | 15s |
| CLI-update | CLI | automated | PASS | 10s |
| CLI-zoo | CLI | automated | PASS | 4s |
| CLIENT-antigravity | CLIENT | automated | PASS | 13s |
| CLIENT-claude | CLIENT | automated | PASS | 14s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 12s |
| CLIENT-codex | CLIENT | automated | PASS | 12s |
| CLIENT-cursor | CLIENT | automated | PASS | 12s |
| CLIENT-gemini | CLIENT | automated | PASS | 12s |
| CLIENT-vscode | CLIENT | automated | PASS | 13s |
| DD-gan | DD | automated | PASS | 4s |
| DD-graph | DD | automated | PASS | 9s |
| DD-hsi | DD | automated | PASS | 24s |
| DD-hsi-sr | DD | automated | PASS | 15s |
| DD-image | DD | automated | PASS | 20s |
| DD-reconstruction | DD | automated | PASS | 9s |
| DD-recsys | DD | automated | PASS | 9s |
| DD-segmentation | DD | automated | PASS | 18s |
| DD-tab-binary | DD | automated | PASS | 9s |
| DD-tab-categorical | DD | automated | PASS | 10s |
| DD-tab-dup-columns | DD | automated | PASS | 9s |
| DD-tab-idcol | DD | automated | PASS | 10s |
| DD-tab-large | DD | automated | PASS | 12s |
| DD-tab-missing | DD | automated | PASS | 9s |
| DD-tab-multiclass | DD | automated | PASS | 9s |
| DD-tab-regression | DD | automated | PASS | 9s |
| DD-tab-tiny | DD | automated | PASS | 9s |
| DD-timeseries | DD | automated | PASS | 28s |
| EO-cli-design | EO | automated | PASS | 9s |
| EO-cli-notebook | EO | automated | PASS | 16s |
| EO-cli-paper-check | EO | automated | PASS | 5s |
| EO-cli-plan | EO | automated | PASS | 8s |
| EO-cli-report | EO | automated | PASS | 22s |
| EO-cli-standalone | EO | automated | PASS | 17s |
| EO-cli-sweep | EO | automated | PASS | 17s |
| EO-cli-trial | EO | automated | PASS | 18s |
| EO-mcp-http-check-spec | EO | automated | PASS | 4s |
| EO-mcp-http-design | EO | automated | PASS | 10s |
| EO-mcp-http-explain | EO | automated | PASS | 22s |
| EO-mcp-http-export | EO | automated | PASS | 22s |
| EO-mcp-http-paper-check | EO | automated | PASS | 6s |
| EO-mcp-http-plan | EO | automated | PASS | 11s |
| EO-mcp-http-report | EO | automated | PASS | 20s |
| EO-mcp-http-sweep | EO | automated | PASS | 17s |
| EO-mcp-http-trial | EO | automated | PASS | 19s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 5s |
| EO-mcp-stdio-design | EO | automated | PASS | 11s |
| EO-mcp-stdio-explain | EO | automated | PASS | 22s |
| EO-mcp-stdio-export | EO | automated | PASS | 21s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 7s |
| EO-mcp-stdio-plan | EO | automated | PASS | 9s |
| EO-mcp-stdio-report | EO | automated | PASS | 18s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 15s |
| EO-mcp-stdio-trial | EO | automated | PASS | 20s |
| EO-ui-check-spec | EO | automated | PASS | 4s |
| EO-ui-design | EO | automated | PASS | 10s |
| EO-ui-explain | EO | automated | PASS | 21s |
| EO-ui-export | EO | automated | PASS | 17s |
| EO-ui-paper-check | EO | automated | PASS | 5s |
| EO-ui-plan | EO | automated | PASS | 10s |
| EO-ui-report | EO | automated | PASS | 17s |
| EO-ui-sweep | EO | automated | PASS | 16s |
| EO-ui-trial | EO | automated | PASS | 18s |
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
| MCP-http-open | MCP | automated | PASS | 4s |
| MCP-http-token | MCP | automated | PASS | 4s |
| MCP-stdio | MCP | automated | PASS | 24s |
| NET-advisor | NET | automated | PASS | 11s |
| NET-env-plan | NET | automated | PASS | 4s |
| NET-fetch | NET | automated | PASS | 5s |
| NET-paper-import | NET | automated | PASS | 4s |
| NET-update | NET | automated | PASS | 4s |
| OPS-advisor | OPS | automated | PASS | 32s |
| OPS-basics | OPS | automated | PASS | 65s |
| OPS-colab | OPS | automated | PASS | 8s |
| OPS-env | OPS | automated | PASS | 11s |
| OPS-paper | OPS | automated | PASS | 16s |
| OPS-sweep | OPS | automated | PASS | 42s |
| OPS-trials | OPS | automated | PASS | 358s |
| OPS-unfold | OPS | automated | PASS | 5s |
| OPS-uninstall | OPS | automated | PASS | 8s |
| PW-002 | PW | automated | PASS | 3s |
| PW-008 | PW | automated | PASS | 3s |
| PW-010 | PW | automated | PASS | 3s |
| PW-011 | PW | automated | PASS | 3s |
| PW-012 | PW | automated | PASS | 2s |
| PW-014 | PW | automated | PASS | 3s |
| PW-016 | PW | automated | PASS | 34s |
| PW-023 | PW | automated | PASS | 16s |
| PW-030 | PW | automated | PASS | 38s |
| PW-039 | PW | automated | PASS | 13s |
| PW-046 | PW | automated | PASS | 11s |
| PW-053 | PW | automated | PASS | 21s |
| PW-059 | PW | automated | PASS | 3s |
| PW-061 | PW | automated | PASS | 11s |
| PW-064 | PW | automated | PASS | 8s |
| PW-065 | PW | automated | PASS | 11s |
| PW-069 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-070 | PW | automated | PASS | 41s |
| PW-071 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-073 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-075 | PW | automated | PASS | 3s |
| PW-079 | PW | automated | PASS | 4s |
| PW-084 | PW | automated | PASS | 9s |
| PW-091 | PW | automated | PASS | 9s |
| PW-098 | PW | automated | PASS | 10s |
| PW-105 | PW | automated | PASS | 10s |
| PW-112 | PW | automated | PASS | 3s |
| PW-116 | PW | automated | PASS | 16s |
| PW-119 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-122 | PW | automated | PASS | 22s |
| PW-129 | PW | automated | PASS | 16s |
| PW-130 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-133 | PW | automated | PASS | 35s |
| PW-134 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-137 | PW | automated | PASS | 9s |
| PW-144 | PW | automated | PASS | 4s |
| PW-151 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-154 | PW | automated | PASS | 18s |
| PW-156 | PW | automated | PASS | 5s |
| PW-160 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-161 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-164 | PW | automated | PASS | 16s |
| PW-185 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-186 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-187 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-199 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-200 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-201 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| RES-consistency | RES | automated | PASS | 16s |
| RES-leakage | RES | automated | PASS | 16s |
| RES-package | RES | automated | PASS | 20s |
| RES-reproducible | RES | automated | PASS | 21s |
| RES-seed | RES | automated | PASS | 22s |
| RES-verdict | RES | automated | PASS | 49s |
| RES2-breast-cancer | RES2 | automated | PASS | 105s |
| RES2-diabetes | RES2 | automated | PASS | 86s |
| RES2-digits | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/ |
| RES2-hsi | RES2 | automated | PASS | 512s |
| RES2-timeseries | RES2 | automated | PASS | 447s |
| RES2-wine | RES2 | automated | PASS | 56s |
| START-audio | START | automated | PASS | 35s |
| START-doctor | START | automated | PASS | 5s |
| START-forecasting | START | automated | PASS | 30s |
| START-graph | START | automated | PASS | 12s |
| START-hsi | START | automated | PASS | 29s |
| START-hsi_sr | START | automated | PASS | 16s |
| START-image_classification | START | automated | PASS | 32s |
| START-image_reconstruction | START | automated | PASS | 30s |
| START-image_segmentation | START | automated | PASS | 28s |
| START-own-data | START | automated | PASS | 28s |
| START-recsys | START | automated | PASS | 18s |
| START-tabular | START | automated | PASS | 16s |
| START-timeseries | START | automated | PASS | 28s |
| START-volume | START | automated | PASS | 25s |
| UI-browser | UI | automated | PASS | 67s |
| UI-drive-keyboard | UI | automated | PASS | 85s |
| UI-drive-mouse | UI | automated | PASS | 100s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | PASS | 6s |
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

## FAIL PW-071: mcp-stdio trial on tab-binary, failure sigterm-resume, path other-cwd

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
server killed with SIGTERM
ROW FAIL Fail: processes survive the kill: ['/opt/dlnet/dlnet design --data /tmp/dlnet-qa.hDpBnY/work/ws/data/data.csv --out /tmp/dlnet-qa.hDpBnY/work/ws/runs/r1 --budget 40s --topk 1 --target y ']
```

## FAIL RES2-digits: researcher journey on scikit-learn digits as 8x8 images (1797), image plugin: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/

```
NOTE wall clock 150s for a 150s budget
OK the leaderboard lists the requested Top-3
OK classical reference baselines are listed
OK the leaderboard has a Verdict section
OK the verdict names the best reference and the noise
OK the verdict states win / no win in words
OK a claimed win is larger than the noise on validation and positive on test
NOTE verdict: beats random_forest (val margin 0.02347, noise 0.00528, test margin 0.01449)
NOTE top1 top1_zoo_conv_bn_act: val 0.99249 +/- 0.00528, test {'accuracy': 0.99547, 'balanced_accuracy': 0.99537, 'kappa': 0.99497, 'score': 0.99547}, params 103466
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
NOTE warning: The Top-K models have different numbers of runs ([1, 3]): compare their means with care.
NOTE warning: Only 18 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 13s
OK predict.py writes predictions
OK the two epoch-budget designs finish
BAD same seed, -b 400ep: the leaderboard repeats exactly: top-1 differs: top1_zoo_simam val 0.99155 test {'accuracy': 0.99638, 'balanced_accuracy': 0.99632, 'kappa': 0.99597, 'score': 0.99638} vs top1_zoo_simam val 0.99296 test {'accuracy': 0.99321, 'balanced_accuracy': 0.99309, 'kappa': 0.99245, 'score': 0.99321}
OK same seed with --threads 1: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (400ep): top1 top1_zoo_simam 0.9916 vs top1_zoo_focal_block 0.9916 (noise 0.00528)
RES2_DIGITS DONE ok=18 bad=1
```
