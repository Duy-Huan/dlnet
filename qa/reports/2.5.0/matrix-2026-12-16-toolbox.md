# QA matrix run - DLNet 2.5.0 on toolbox

Date: 2026-12-16  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.5.0  

Totals: 158 PASS, 3 FAIL, 33 SKIPPED, 55 NOT RUN

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CLI-colab | CLI | automated | PASS | 51s |
| CLI-completion | CLI | automated | PASS | 16s |
| CLI-design | CLI | automated | PASS | 272s |
| CLI-dlnet | CLI | automated | PASS | 13s |
| CLI-doctor | CLI | automated | PASS | 19s |
| CLI-env | CLI | automated | PASS | 33s |
| CLI-gan | CLI | automated | PASS | 56s |
| CLI-info | CLI | automated | PASS | 14s |
| CLI-latex | CLI | automated | PASS | 17s |
| CLI-mcp | CLI | automated | PASS | 114s |
| CLI-notebook | CLI | automated | PASS | 38s |
| CLI-paper | CLI | automated | PASS | 73s |
| CLI-plan | CLI | automated | PASS | 255s |
| CLI-plugins | CLI | automated | PASS | 13s |
| CLI-quickstart | CLI | automated | PASS | 9s |
| CLI-run-script | CLI | automated | PASS | 11s |
| CLI-selfcheck | CLI | automated | PASS | 5s |
| CLI-serve | CLI | automated | PASS | 51s |
| CLI-standalone | CLI | automated | PASS | 9s |
| CLI-start | CLI | automated | PASS | 21s |
| CLI-sweep | CLI | automated | PASS | 70s |
| CLI-trials | CLI | automated | PASS | 124s |
| CLI-ui | CLI | automated | PASS | 29s |
| CLI-unfold | CLI | automated | PASS | 64s |
| CLI-uninstall | CLI | automated | PASS | 35s |
| CLI-update | CLI | automated | PASS | 29s |
| CLI-zoo | CLI | automated | PASS | 12s |
| CLIENT-antigravity | CLIENT | automated | PASS | 43s |
| CLIENT-claude | CLIENT | automated | PASS | 40s |
| CLIENT-claude-desktop | CLIENT | automated | PASS | 47s |
| CLIENT-codex | CLIENT | automated | PASS | 48s |
| CLIENT-cursor | CLIENT | automated | PASS | 52s |
| CLIENT-gemini | CLIENT | automated | PASS | 51s |
| CLIENT-vscode | CLIENT | automated | PASS | 47s |
| DD-gan | DD | automated | PASS | 44s |
| DD-graph | DD | automated | PASS | 35s |
| DD-hsi | DD | automated | PASS | 78s |
| DD-hsi-sr | DD | automated | PASS | 44s |
| DD-image | DD | automated | PASS | 58s |
| DD-reconstruction | DD | automated | PASS | 15s |
| DD-recsys | DD | automated | PASS | 24s |
| DD-segmentation | DD | automated | PASS | 47s |
| DD-tab-binary | DD | automated | PASS | 24s |
| DD-tab-categorical | DD | automated | PASS | 26s |
| DD-tab-dup-columns | DD | automated | PASS | 27s |
| DD-tab-idcol | DD | automated | PASS | 22s |
| DD-tab-large | DD | automated | PASS | 30s |
| DD-tab-missing | DD | automated | PASS | 16s |
| DD-tab-multiclass | DD | automated | PASS | 14s |
| DD-tab-regression | DD | automated | PASS | 11s |
| DD-tab-tiny | DD | automated | PASS | 11s |
| DD-timeseries | DD | automated | PASS | 55s |
| EO-cli-design | EO | automated | PASS | 10s |
| EO-cli-notebook | EO | automated | PASS | 14s |
| EO-cli-paper-check | EO | automated | PASS | 6s |
| EO-cli-plan | EO | automated | PASS | 12s |
| EO-cli-report | EO | automated | PASS | 33s |
| EO-cli-standalone | EO | automated | PASS | 23s |
| EO-cli-sweep | EO | automated | PASS | 24s |
| EO-cli-trial | EO | automated | PASS | 30s |
| EO-mcp-http-check-spec | EO | automated | PASS | 9s |
| EO-mcp-http-design | EO | automated | PASS | 23s |
| EO-mcp-http-explain | EO | automated | PASS | 42s |
| EO-mcp-http-export | EO | automated | PASS | 29s |
| EO-mcp-http-paper-check | EO | automated | PASS | 12s |
| EO-mcp-http-plan | EO | automated | PASS | 15s |
| EO-mcp-http-report | EO | automated | PASS | 14s |
| EO-mcp-http-sweep | EO | automated | PASS | 10s |
| EO-mcp-http-trial | EO | automated | PASS | 13s |
| EO-mcp-stdio-check-spec | EO | automated | PASS | 4s |
| EO-mcp-stdio-design | EO | automated | PASS | 10s |
| EO-mcp-stdio-explain | EO | automated | PASS | 22s |
| EO-mcp-stdio-export | EO | automated | PASS | 16s |
| EO-mcp-stdio-paper-check | EO | automated | PASS | 6s |
| EO-mcp-stdio-plan | EO | automated | PASS | 10s |
| EO-mcp-stdio-report | EO | automated | PASS | 13s |
| EO-mcp-stdio-sweep | EO | automated | PASS | 10s |
| EO-mcp-stdio-trial | EO | automated | PASS | 14s |
| EO-ui-check-spec | EO | automated | PASS | 4s |
| EO-ui-design | EO | automated | PASS | 12s |
| EO-ui-explain | EO | automated | PASS | 59s |
| EO-ui-export | EO | automated | PASS | 22s |
| EO-ui-paper-check | EO | automated | PASS | 15s |
| EO-ui-plan | EO | automated | PASS | 33s |
| EO-ui-report | EO | automated | PASS | 39s |
| EO-ui-sweep | EO | automated | PASS | 29s |
| EO-ui-trial | EO | automated | PASS | 34s |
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
| MCP-http-open | MCP | automated | PASS | 13s |
| MCP-http-token | MCP | automated | PASS | 11s |
| MCP-stdio | MCP | automated | PASS | 44s |
| NET-advisor | NET | automated | PASS | 20s |
| NET-env-plan | NET | automated | PASS | 10s |
| NET-fetch | NET | automated | PASS | 13s |
| NET-paper-import | NET | automated | PASS | 12s |
| NET-update | NET | automated | PASS | 11s |
| OPS-advisor | OPS | automated | PASS | 45s |
| OPS-basics | OPS | automated | PASS | 110s |
| OPS-colab | OPS | automated | PASS | 16s |
| OPS-env | OPS | automated | PASS | 25s |
| OPS-paper | OPS | automated | PASS | 29s |
| OPS-sweep | OPS | automated | PASS | 75s |
| OPS-trials | OPS | automated | PASS | 389s |
| OPS-unfold | OPS | automated | PASS | 14s |
| OPS-uninstall | OPS | automated | PASS | 13s |
| PW-002 | PW | automated | PASS | 5s |
| PW-008 | PW | automated | PASS | 3s |
| PW-010 | PW | automated | PASS | 4s |
| PW-011 | PW | automated | PASS | 3s |
| PW-012 | PW | automated | PASS | 5s |
| PW-014 | PW | automated | PASS | 5s |
| PW-016 | PW | automated | PASS | 40s |
| PW-023 | PW | automated | PASS | 27s |
| PW-030 | PW | automated | PASS | 46s |
| PW-039 | PW | automated | PASS | 16s |
| PW-046 | PW | automated | PASS | 13s |
| PW-053 | PW | automated | PASS | 28s |
| PW-059 | PW | automated | PASS | 4s |
| PW-061 | PW | automated | PASS | 11s |
| PW-064 | PW | automated | PASS | 14s |
| PW-065 | PW | automated | PASS | 17s |
| PW-069 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-070 | PW | automated | PASS | 46s |
| PW-071 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-073 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-075 | PW | automated | PASS | 9s |
| PW-079 | PW | automated | PASS | 11s |
| PW-084 | PW | automated | PASS | 24s |
| PW-091 | PW | automated | PASS | 17s |
| PW-098 | PW | automated | PASS | 27s |
| PW-105 | PW | automated | PASS | 24s |
| PW-112 | PW | automated | PASS | 7s |
| PW-116 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-119 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-122 | PW | automated | FAIL | exit 1, expected 0; output does not match /ROW (PASS/SKIP)/ |
| PW-129 | PW | automated | PASS | 34s |
| PW-130 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-133 | PW | automated | PASS | 40s |
| PW-134 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-137 | PW | automated | PASS | 11s |
| PW-144 | PW | automated | PASS | 5s |
| PW-151 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-154 | PW | automated | PASS | 14s |
| PW-156 | PW | automated | PASS | 6s |
| PW-160 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-161 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-164 | PW | automated | PASS | 11s |
| PW-185 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-186 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-187 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root ignores read-only directories (the toolbox run covers it) |
| PW-199 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-200 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| PW-201 | PW | automated | SKIPPED | precondition missing (step exit 77): ROW SKIP root can read any file, so an unreadable file cannot be made (the toolbox run covers it) |
| RES-consistency | RES | automated | PASS | 17s |
| RES-leakage | RES | automated | PASS | 17s |
| RES-package | RES | automated | PASS | 22s |
| RES-reproducible | RES | automated | PASS | 21s |
| RES-seed | RES | automated | PASS | 27s |
| RES-verdict | RES | automated | PASS | 93s |
| START-audio | START | automated | PASS | 37s |
| START-doctor | START | automated | PASS | 13s |
| START-graph | START | automated | PASS | 31s |
| START-hsi | START | automated | PASS | 31s |
| START-hsi_sr | START | automated | PASS | 24s |
| START-image_classification | START | automated | PASS | 33s |
| START-image_reconstruction | START | automated | PASS | 28s |
| START-image_segmentation | START | automated | PASS | 30s |
| START-own-data | START | automated | PASS | 25s |
| START-recsys | START | automated | PASS | 14s |
| START-tabular | START | automated | PASS | 13s |
| START-timeseries | START | automated | PASS | 32s |
| START-volume | START | automated | PASS | 26s |
| UI-browser | UI | automated | PASS | 84s |
| UI-drive-keyboard | UI | automated | PASS | 86s |
| UI-drive-mouse | UI | automated | PASS | 99s |
| UI-expiry | UI | human | NOT RUN | human tier: needs the page token to age out (hours) or a hand-edited server |
| UI-http | UI | automated | PASS | 10s |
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
ROW FAIL Fail: processes survive the kill: ['/opt/dlnet/dlnet design --data /tmp/dlnet-qa.rDDinP/work/ws/data/data.csv --out /tmp/dlnet-qa.rDDinP/work/ws/runs/r1 --budget 40s --topk 1 --target y ']
```

## FAIL PW-116: mcp-stdio trial on tab-multiclass, failure out-of-disk, path non-ascii

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
ROW FAIL RuntimeError: could not prepare a run: ; raise --budget, or lower --zoo / --per-family, or use --seeds N.
[budget] load 1.5s/0ep, reference 2.0s/0ep, generate 7.6s/0ep, proxies 0.6s/0ep, seed_selection 0.0s/0ep, search 0.0s/4ep, evolution 0.0s/0ep, runs 0.0s/0ep, hparams 0.0s/0ep, export 0.0s/0ep
[budget] WARNING: spent 12 of a 6s budget (+95.8%)
dlnet: error: cannot write /tmp/dlnet-qa.j4uiEa/données-日本語/ws/runs/r0: File too large
  next: Free space or choose another --out folder; nothing half-written is left behind. [E-DISK-WRITE]
```

## FAIL PW-122: cli trial on tab-regression, failure ctrl-c, path spaces

Reason: exit 1, expected 0; output does not match /ROW (PASS|SKIP)/

```
Ctrl-C: exit code -9
ROW FAIL Fail: Ctrl-C printed a traceback:
tention: 144 training images: global attention needs much data
[seeds] 86/86 candidates, rankers ['prior']; first: ['mlp', 'mlp', 'mlp', 'mlp', 'mlp']
[cost] 8 candidates; FLOPs/sample min 10,240 median 33,280 max 395,264
[evolve] generation 1: 8 children of ['tide_mlp', 'realmlp', 'zoo_lowrank_linear_moe']
[hparams] estimating lr / batch size / weight decay for the finalists
[hparams] zoo_lowrank_linear_moe: searched val=-0.0983 estimated val=-0.1154 -> searched
[hparams] zoo_mlp_moe: searched val=-0.0987 estimated val=-0.0999 -> searched
[hparams] resmlp: searched val=-0.1092 estimated val=-0.1014 -> searched
[hparams] zoo_tide_block: searched val=-0.1086 estimated val=-0.1009 -> searched
```
