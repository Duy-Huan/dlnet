# Install DLNet as a program (Windows, Fedora, Ubuntu)

Since v1.5, every release on GitHub (the **Releases** page, tag `vX.Y.Z`) ships installers for Windows, Fedora and Ubuntu (x64). **Since v2.9.0 there is no macOS installer, no portable `.zip` / `.tar.gz` and no Linux ARM64 package** (older releases keep theirs; the npm launcher, pip/pipx/uv and the container image run on any system). The installer bundles Python, PyTorch (CPU) and every library DLNet needs: **no Python install required**. After installing, the `dlnet` command works in a terminal, the same as `python -m dlnet`.

| Operating system | Installer |
|---|---|
| Windows 10/11 x64 | `DLNet-<ver>-windows-x64-setup.exe` |
| Linux x64 (glibc ≥ 2.35: Ubuntu 22.04+, Debian 12+, ...) | `DLNet-<ver>-linux-x64.deb`, `DLNet-<ver>-linux-x64.rpm` (Fedora) |

Each platform has a `SHA256SUMS-<os>-<arch>.txt` to verify the downloaded files.

## Installation

**Windows**: run `DLNet-<ver>-windows-x64-setup.exe`. Without administrator rights, choose "Install for me only". The installer adds `dlnet` to PATH (open a new terminal after installing) and creates two Start menu entries: *DLNet MCP server* (runs `dlnet serve`, workspace at `Documents\dlnet-workspace`) and *DLNet command prompt*. Uninstall in *Settings → Apps*. Windows SmartScreen may warn because the installer is not code-signed: choose *More info → Run anyway*.

**Linux**:

```bash
sudo apt install ./DLNet-<ver>-linux-x64.deb      # installs to /opt/dlnet, command /usr/bin/dlnet
sudo apt remove dlnet                              # uninstall
```

Fedora (and other dnf-based distributions) use the `.rpm`; it installs the same files (`/opt/dlnet`, command `/usr/bin/dlnet`):

```bash
sudo dnf install ./DLNet-<ver>-linux-x64.rpm
sudo dnf remove dlnet                              # uninstall (or: sudo rpm -e dlnet)
```

## Check after installing

```bash
dlnet --version
dlnet selfcheck            # runs one full design trial (about 20-60 seconds)
```

## Bundled data readers

The standalone installers (`.exe`, `.deb`, `.rpm`) and the product container (`Containerfile`) bundle `Pillow`, `openpyxl`, `tifffile` and `h5py` (pinned in `requirements-bundle.txt`) in addition to the pure-Python readers (8-bit PNG, WAV, CSV, ENVI):

- **Works out of the box** in the installed program and container: CSV / TSV (tabular, text, forecasting), Excel (`.xlsx`), JPEG / WebP / PNG (with EXIF orientation), GeoTIFF / multi-page TIFF (`.tif`, `.tiff`), HDF5 / PRISMA `.he5` / MATLAB 7.3 (`.mat`), ENVI (`.dat`+`.hdr`), and WAV audio folders.
- **Not bundled (pip install only)**: **Parquet** (`pyarrow`, large binary wheel) and **NIfTI** (`nibabel`). In the installed program or container, DLNet refuses those two formats with a one-line conversion command (pandas `.to_csv()` for Parquet, nibabel `np.savez()` for NIfTI) or suggests a pip install with the `import` extra (`pip install -e ".[import]"` from source, or `pip install "dlnet[import] @ <wheel URL>"`). Plain `pip install` stays small and installs only what you request.

## Usage

Every command is as in [user-guide.md](user-guide.md), with `dlnet` in place of `python -m dlnet`:

```bash
dlnet design --data data.csv --target y --budget 10m --out results
dlnet serve --workspace ~/dlnet-workspace          # MCP server over HTTP for Claude / Codex / Antigravity (mcp-server.md)
dlnet mcp register claude --workspace ~/dlnet-workspace   # or: claude mcp add dlnet -- dlnet mcp --stdio
```

The scripts in an output package (`train.py`, `predict.py`) need Python and PyTorch. A machine that only has the installed DLNet (no Python) runs them with the DLNet program itself:

```bash
dlnet run-script results/top1_cnn/train.py --data data.csv --target y
dlnet run-script results/top1_cnn/predict.py --data new.csv --out pred.csv
```

The package's `model.py` is pure PyTorch and works in any environment that has `torch`.

### MCP over npm (`npx -y @winxkin/dlnet`)

To use DLNet as a stdio MCP server for Claude Code, Codex, Cursor or VS Code without configuring an HTTP server yourself: `claude mcp add dlnet -- npx -y @winxkin/dlnet`. The launcher (Node 18+) uses `dlnet` from PATH and otherwise Podman / Docker with the image `ghcr.io/duy-huan/dlnet:<version>`. Details and the JSON configuration of each client: [mcp-server.md](mcp-server.md). The npm package is built and tested in `release.yml` (job `npm`) and attached to the GitHub Release; it is published to npm only when the repository has the secret `NPM_TOKEN`.

## Updating

`dlnet update` updates DLNet the way you installed it. It never checks in the background and never phones home: it only looks when you run it.

```bash
dlnet update --check        # exit 0 = up to date, 1 = a newer release exists, 2 = lookup failed (--json for scripts)
dlnet update                # print what would be done
dlnet update --yes          # download, verify the SHA-256 against SHA256SUMS-<os>-<arch>.txt, apply
```

The latest version comes from the GitHub Release (`https://api.github.com/repos/Duy-Huan/DLNet/releases/latest`, stable releases only) or, for the npm launcher, from the npm registry. DLNet never installs an older or the same version. The download goes to a fresh temporary folder; a cut connection, a hash mismatch or a missing entry in the checksum file aborts and deletes everything it created. A running `dlnet serve` / `dlnet ui` is reported before you apply an update; stop it first. HTTP proxies (`HTTPS_PROXY`) are not supported: the downloader refuses private addresses and a proxy would bypass that check.

| Installed as | `dlnet update --yes` does | Or run it yourself |
|---|---|---|
| `.deb` (Debian, Ubuntu) | downloads, verifies, runs `sudo apt install ./DLNet-<v>-linux-<arch>.deb` | the same command |
| `.rpm` (Fedora) | downloads, verifies, runs `sudo dnf upgrade ./DLNet-<v>-linux-<arch>.rpm` | the same command |
| Windows setup | downloads, verifies, runs the installer `/SILENT /CLOSEAPPLICATIONS` (same app id: upgrades in place) | download the new setup |
| old macOS `.pkg`, portable folder, Linux ARM64 (v2.8 and earlier) | refuses: `no release asset for this install kind / platform`, new releases ship only the Windows x64 setup, the Linux x64 `.rpm` / `.deb` and npm; install one of those or use npm / pip | `npm i -g @winxkin/dlnet` |
| pip wheel / pipx / uv | prints `pip install -U "dlnet @ <wheel url>"`, `pipx install --force <url>` or `uv tool install --force <url>` (the wheel is on the GitHub Release, not on PyPI) | the printed command |
| source checkout | prints `git pull && pip install -e .` | |
| npm launcher `@winxkin/dlnet` | runs `npm i -g @winxkin/dlnet@latest` (`npx -y @winxkin/dlnet` already resolves the latest by itself) | |
| container | prints `podman pull ghcr.io/duy-huan/dlnet:latest` and a restart hint; it never updates itself | the printed commands |

The kind is detected from how the program runs (package ownership via `rpm -qf` / `dpkg -S` for `/opt/dlnet`, `/Library/DLNet`, `unins000.exe`, `pip` metadata, `DLNET_CONTAINER=1`). The npm launcher sets `DLNET_INSTALLED_VIA=npm`; `dlnet update --via npm|github` forces the channel. After an update, `dlnet env status` tells whether your GPU torch build still fits.

## Uninstalling

Two steps, in this order: **your user data first, the package second.** Package scripts (`apt remove`, `dnf remove`, the Windows uninstaller) are root-only and never touch your home folder, so they cannot clean user-level traces after the program is gone.

```bash
dlnet uninstall               # plan only: lists exactly what would happen (same as --dry-run)
dlnet uninstall --yes         # does it, then runs the package-removal command (not for a container)
```
The package command runs with `sudo`, except when you are root (a container, a minimal server): then it runs directly. Where a normal user has no `sudo`, DLNet prints the command to run as root and exits non-zero.


What `dlnet uninstall --yes` does, without root:

1. stops `dlnet` servers listening on the dashboard / MCP ports;
2. removes the entry named `dlnet` from the configuration of every AI client it knows (Claude Code, Codex CLI, Antigravity, Cursor, VS Code, Gemini CLI, Claude Desktop); the rest of each file is kept (`--keep-clients` skips this step);
3. deletes the dashboard state file (`~/.dlnet/ui.json` or `$DLNET_UI_STATE`; it holds the MCP token) and `~/.dlnet` when nothing else is left in it (your project list, for example, is kept and named);
4. deletes the torch environment (`~/.dlnet/env` or `$DLNET_ENV_DIR`) only with `--purge-env`, and only if DLNet's marker file `dlnet-env.json` is inside it;
5. lists leftover `*.dlnet-backup` files (your client configs as they were before DLNet first edited them) and leaves them alone;
6. keeps your workspace (`~/dlnet-workspace` or `$DLNET_WORKSPACE`): it is your data. `--purge-workspace PATH` deletes it only when `PATH` equals the workspace folder exactly (never `/`, never your home);
7. prints, and with `--yes` runs, the removal command of the install kind: `sudo apt remove dlnet`, `sudo dnf remove dlnet`, `sudo rm -rf /Library/DLNet /usr/local/bin/dlnet && sudo pkgutil --forget io.github.dlnet`, `unins000.exe /SILENT`, `pip uninstall dlnet` / `pipx uninstall dlnet` / `uv tool uninstall dlnet` / `npm uninstall -g @winxkin/dlnet` (and the pre-rename name `dlnet-mcp`, which is always printed too). A portable folder is deleted by you; a container prints `podman rm -f dlnet` and never removes its volume for you.

**Honest limit:** only entries named `dlnet` in those seven client files are guaranteed to be removed. An entry you wrote by hand under another name whose command mentions `dlnet` / `@winxkin/dlnet` (for example `npx -y @winxkin/dlnet`) is listed as "not removed, you added it by hand". Servers started by an AI client over stdio are not running processes of DLNet's own and end with the client.

## Run in a container (Podman / Docker)

Since v1.8.2, the repo has a `Containerfile`: a Linux image with Python 3.12, PyTorch 2.15 (CPU) and DLNet, about 1.4 GB. The image runs on any machine with **Podman**: directly on Linux, and on Windows and macOS through the `podman machine` virtual machine. Docker works too. Data and results live in a folder on your machine, mounted into the container at `/workspace`; the container is deleted when it finishes (`--rm`), so nothing is lost.

### 1. Install Podman

| Operating system | Install | Preparation (once) |
|---|---|---|
| Windows 10/11 | Podman Desktop or the `podman` package from podman.io; needs WSL2 (`wsl --install`) | `podman machine init --cpus 4 --memory 8192` then `podman machine start` |
| macOS | Podman Desktop, or `brew install podman` | `podman machine init --cpus 4 --memory 8192` then `podman machine start` |
| Linux | `sudo apt install podman` / `sudo dnf install podman` | not needed |

On Windows and macOS, the container runs inside Podman's virtual machine. The default VM has only 2 GB RAM, which is not enough for training, so give it **at least 8 GB**. If the VM already exists, adjust it:

```bash
podman machine stop
```

```bash
podman machine set --cpus 4 --memory 8192
```

```bash
podman machine start
```

Check: if `podman info` runs without error, you are done.

### 2. Get the code and build the image

```bash
git clone -b dev https://github.com/Duy-Huan/DLNet.git
```

```bash
cd DLNet
```

```bash
podman build -t dlnet -f Containerfile .
```

The first time takes a few minutes (downloading PyTorch CPU). Try it right away:

```bash
podman run --rm dlnet selfcheck
```

If it prints `selfcheck OK`, the image works.

### 3. Run commands on your data

Create a working folder, for example `work`, copy your data into it (`work/data.csv`), then mount it at `/workspace`. **Every path in a `dlnet` command is relative to this folder**: `--data data.csv` and `--out runs/a` will write to `work/runs/a` on your machine.

Linux (`:Z` is for SELinux: Fedora, RHEL; `--userns=keep-id:uid=1000,gid=1000` is for rootless Podman, 4.3 or newer: the image runs as uid 1000, and with it that user is you, so it can write `work/` and the files are yours):

```bash
podman run --rm --userns=keep-id:uid=1000,gid=1000 -v ./work:/workspace:Z dlnet design --data data.csv --target y --budget 10m --out runs/a
```

macOS:

```bash
podman run --rm -v "$PWD/work":/workspace dlnet design --data data.csv --target y --budget 10m --out runs/a
```

Windows PowerShell:

```powershell
podman run --rm -v "${PWD}\work:/workspace" dlnet design --data data.csv --target y --budget 10m --out runs/a
```

Windows cmd: replace `${PWD}\work` with `%cd%\work`.

Every other command is written the same way, only changing what follows `dlnet`, for example `selfcheck`, `paper import`, `run-script runs/a/top1_.../train.py --data data.csv --target y`, `predict`.

To keep it short, you can define a shortcut. On Linux, add this line to `~/.bashrc` or `~/.zshrc` (macOS: without `--userns=...` and `:Z`):

```bash
alias dlnet-c='podman run --rm --userns=keep-id:uid=1000,gid=1000 -v "$PWD":/workspace:Z dlnet'
```

Then, from inside the data folder, type `dlnet-c design --data data.csv --target y --out runs/a`. On PowerShell, add to `$PROFILE`:

```powershell
function dlnet-c { podman run --rm -v "${PWD}:/workspace" dlnet @args }
```

### MCP over stdio from the container

An AI client can start the container itself and talk to it over stdin / stdout, with no port and no token (`-i` keeps stdin open, nothing else may be attached to the terminal):

```bash
claude mcp add dlnet -- podman run -i --rm -v dlnet-ws:/workspace:Z ghcr.io/duy-huan/dlnet mcp --stdio --workspace /workspace
```

The workspace is the volume, so datasets and results stay between sessions. See [mcp-server.md](mcp-server.md) §2.

### 4. Dashboard and MCP server in the container

The image's default command is `dlnet ui --workspace /workspace --no-browser`: **the dashboard and the MCP server run together in the container**, and the MCP server starts by itself when the dashboard opens (it can be turned off on the AI page). You only need to publish two ports:

```bash
podman run -d --init --name dlnet -p 127.0.0.1:8780:8780 -p 127.0.0.1:8781:8781 -v ./work:/workspace:Z --userns=keep-id:uid=1000,gid=1000 dlnet
```

The program runs as the non-root user `dlnet` (uid 1000); `--userns=keep-id:uid=1000,gid=1000` makes that user your own on the host, so the files in `work/` are yours. Open `http://127.0.0.1:8780/`; the **AI** page shows the MCP server address (`http://127.0.0.1:8781/mcp`), the token, the log, and the commands to register it with Claude Code / Codex / Antigravity running on your machine. View the log with `podman logs dlnet`, stop it with `podman stop dlnet`.

With compose (`compose.yaml` at the code root, works with `podman compose` and `docker compose`):

```bash
podman compose up -d
```

With systemd (Quadlet, restarts after the machine boots):

```bash
mkdir -p ~/.config/containers/systemd
cp packaging/container/dlnet.container packaging/container/dlnet-work.volume packaging/container/dlnet-colab.volume ~/.config/containers/systemd/
systemctl --user daemon-reload && systemctl --user start dlnet
```

The official image is pushed for every release to `ghcr.io/duy-huan/dlnet:<version>` and `:latest` (linux/amd64 and linux/arm64), so there is no need to build: `podman pull ghcr.io/duy-huan/dlnet:latest` then run it as above with that image name. The first time, GitHub creates the package as private, and the repo owner must set it to **Public** once.

Data and state live in the folder mounted at `/workspace` (data, runs, jobs, and `jobs/dashboard.json`, which holds the MCP server token, permission 0600), so **the token is kept when the container restarts**. To set your own token: `-e DLNET_TOKEN=<token>`.

Properties inside the container:
- the external port defaults to the same as the internal one. If you change the external port, tell the container: `-p 127.0.0.1:9000:8780 -e DLNET_UI_PUBLIC_PORT=9000` and `-p 127.0.0.1:9001:8781 -e DLNET_MCP_PUBLIC_PORT=9001`; the dashboard uses them to display the right address and accept the right Host. The dashboard only answers to the Host `127.0.0.1` / `localhost`; to use it from another machine, open an SSH tunnel to that port, do not publish it to the network;
- inside the image, the dashboard and the MCP server listen on 0.0.0.0 so the forwarded port can reach them; always write `127.0.0.1:` before the published port. The MCP server always has a token;
- the dashboard cannot edit the configuration files of Claude / Codex / Antigravity because they are on the host machine. The client card shows a command to copy and run on the host (for example `claude mcp add --transport http dlnet http://127.0.0.1:8781/mcp --header "Authorization: Bearer <token>"`); the status (connected / ready) is still taken from the server's real activity;
- to run only the MCP server, without the dashboard: `podman run --rm --init -p 127.0.0.1:8781:8781 --userns=keep-id:uid=1000,gid=1000 -v ./work:/workspace:Z -e DLNET_TOKEN=<token> dlnet serve --host 0.0.0.0 --workspace /workspace`.

### 5. Update to a new version

```bash
git pull
```

```bash
podman build -t dlnet -f Containerfile .
```

```bash
podman image prune -f
```

The last command deletes old images that no longer have a name. Data in `work/` is not affected.

### 6. Common errors

| Symptom | Cause and fix |
|---|---|
| The command stops midway, reporting `Killed` or exit code 137 | Out of RAM. On Windows / macOS, increase the RAM of the `podman machine` (section 1); or reduce `--budget`. |
| `Permission denied` when writing `/workspace` on Linux | SELinux: add `:Z` after the mount path (`-v ./work:/workspace:Z`). The image runs as the non-root user `dlnet` (uid 1000), so a folder you mount must be writable for uid 1000: with rootless Podman add `--userns=keep-id:uid=1000,gid=1000` (the files stay yours); with Docker run `chown -R 1000:1000 work` or add `--user "$(id -u):$(id -g)"`. Named volumes need nothing. Files that a container wrote earlier without this option belong to a subordinate user id: `podman unshare chown -R 0:0 work` makes them yours. |
| Files in `work/` belong to uid 1000 (when using Docker) | That is the image user. Add `--user "$(id -u):$(id -g)"` to `docker run` to get your own uid. Rootless Podman with `--userns=keep-id:uid=1000,gid=1000` does not have this problem. |
| The UI page reports `this interface only answers on 127.0.0.1 / localhost` | Open it with `127.0.0.1` / `localhost`, not the machine IP; the external and internal ports must be the same. |
| `address already in use` | The port is busy: pick another port, the same number for both `-p` and `--port`. |
| `data.csv` not found | Paths are relative to `/workspace`: the file must be in the mounted folder, write `--data data.csv` and not your machine's path. |
| Build fails while downloading packages (corporate network) | Podman passes your machine's `HTTP_PROXY` / `HTTPS_PROXY` variables into the build; check that these variables are set. |
| Want to use a GPU | Run the container with a GPU (`podman run --device nvidia.com/gpu=all ...` or `docker run --gpus all ...`): on first start, the dashboard scans the GPU and installs the right PyTorch build into `/workspace/.env` (see the section **GPU in a container** below). Or use the installer / `pip install` as in the section **NVIDIA GPU**. |

### 7. Testing the image (for developers)

`python scripts/test_container.py` (needs Python 3 on the machine) builds the image and then tries it like a user:
- `--version` and `selfcheck`;
- `design` → `train.py` → `predict.py` on a mounted folder, checking that written files belong to the user;
- the default command: the dashboard opens, the MCP server starts by itself in the container, the host's token can call `initialize` and `tools/call`, the activity shows on the dashboard, and the token is kept after the container restarts with the same volume;
- `serve` and `ui` separately through the published ports.

Add `--engine docker` to use Docker. The CI job `container` runs this script with Podman on every commit.

The Linux packages `Recommends: git` (the `dlnet git`, `worktree` and `project` commands run your own `git`); without it those commands say "git is not installed" with the install command for your system (error id `E-GIT-MISSING`).

## GPU in a container (v2.3)

The image stays small (PyTorch CPU). When run with a GPU, DLNet takes care of the rest:

1. Scan the host: `nvidia-smi` (GPU name, memory, driver, the highest CUDA version the driver can run), ROCm, Apple MPS: `dlnet env scan`.
2. Choose the torch build from one table (`envsetup.WHEEL_TABLE`), taking the first row the driver can run: CUDA ≥ 13.4 → `cu134` (torch 2.15.0), ≥ 13.2 → `cu132` (2.15.0), ≥ 13.0 → `cu130` (2.14.1), ≥ 12.6 → `cu126` (2.14.1), ROCm → `rocm7.2` (2.14.1; no ROCm index has 2.15.0 yet). When the row has an older torch than DLNet pins, the reason says so ("torch 2.14.1, the newest build for this driver; DLNet is tested with 2.15.0"). A driver older than CUDA 12.6 gets the CPU wheel and the message says which CUDA version the driver needs; a CUDA version that nvidia-smi does not print ("CUDA Version", "CUDA UMD Version", `--version`, `-q`) is reported as "could not read the CUDA version", never as "older". `--wheel TAG` takes any tag of the table. `python scripts/verify_torch_wheels.py` asks the real PyTorch index whether every row exists: `dlnet env plan`.
3. Check that the index has the torch version DLNet uses, install into the separate folder `DLNET_ENV_DIR` (in the container: `/workspace/.env`, inside the volume so it is installed only once), then run a matrix multiplication on the GPU as a test: `dlnet env setup`. The new build replaces the one in use only after it passed; a failed setup changes nothing (while it runs, both need disk space). `--dry-run` only prints the plan.

On the first start with a GPU, the dashboard runs `dlnet env setup --auto` by itself as a job (see it on the Jobs page; set `DLNET_AUTO_ENV=0` to turn it off, then press the button on the System page when you want it). Every DLNet process and every training puts that folder at the front of `sys.path` / `PYTHONPATH`, so the image is not modified; deleting `/workspace/.env` returns to CPU. With several GPUs, each new trial takes the GPU with the fewest trainings (`cuda:N`).

Run with a GPU: Podman (needs `nvidia-ctk cdi generate` once) `podman run --device nvidia.com/gpu=all ...`; Docker `docker run --gpus all ...`; `compose.yaml` and Quadlet have lines ready to uncomment. **Not yet verified on a real GPU** in the project's CI (CI has no GPU): the scanning and build selection are checked with a fake `nvidia-smi`, and the real CUDA install needs you to try it on a machine with a GPU.

## NVIDIA GPU

**Installed program (rpm, deb, exe), since 2.10.1.** The installer carries torch CPU. Run `dlnet env setup` once: it makes a real virtual environment in `~/.dlnet/gpu` (`DLNET_GPU_ENV` changes the folder) with a system Python 3.11 to 3.15 (`python3`, then `python3.15` down to `python3.11`; `py -3` on Windows; Ubuntu needs `python3-venv`, Fedora `python3`), installs the torch of the table above, then DLNet itself with the same version as the running program (the wheel of its GitHub release; `DLNET_WHEEL=<path or URL>` for an offline machine), the `design` extra and pytest, runs a matrix product on the GPU and writes `dlnet-gpu.json` (dlnet version, torch, wheel tag, python). `dlnet env setup --dry-run` prints the commands and the disk needed (about 6 GB for CUDA) and the free space is checked first. The folder must be on a disk that keeps permissions (not NTFS or exFAT): this is checked before the download. A failed step says which step it was and removes nothing you made; run `dlnet env setup` again to continue.

From then on every command except `env`, `update`, `uninstall`, `doctor`, `version`/`--version`, `completion` and `run-script` is run in that environment (`os.execve` on Linux, a child process with the same exit code on Windows); the check is one small file read. `DLNET_BUNDLED=1` keeps the bundled CPU program. After `dlnet update` the versions differ: the bundled program runs and one stderr line says to run `dlnet env setup` (it reinstalls only DLNet). A broken marker, a missing interpreter, or a marker/interpreter that another user owns or that everybody can write gives one stderr line and the bundled program runs. `dlnet doctor` shows the state (no GPU; GPU but no environment; ready with torch version and device; environment of another version) and `dlnet uninstall --purge-env` removes the environment. In a pip install or the container nothing changes. The environment is started with `python -P -m dlnet` (the current folder is never searched for modules). A dashboard or MCP server that is already running keeps the program it started with: start it again after `env setup` to use the GPU. From inside such a server, `update`, `uninstall`, `doctor` and `env` still act on the installed program (`DLNET_LAUNCHER`, checked against the marker). The wheel is installed with the sha256 digest that GitHub reports.

The installers use PyTorch **CPU** (the CUDA build weighs several GB, exceeding the GitHub Releases file limit). A machine with an NVIDIA GPU should install DLNet with pip in a Python environment, with PyTorch CUDA:

```bash
./scripts/setup_env.sh --gpu                          # Linux / macOS (from source)
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Gpu   # Windows
# or: pip install torch (CUDA build per pytorch.org, tag from `dlnet env plan`: cu134 / cu132 / cu130 / cu126) then pip install "dlnet[design] @ <wheel in the Release>"
```

## Release process (for developers)

Every release tag **must** have installers for every platform in `scripts/release.py` (`PLATFORMS`: Windows x64 and Linux x64; macOS, portable archives and Linux ARM64 were dropped in v2.9.0) (agent.md §11). `release.yml` calls `installers.yml`: on the Windows and Linux (Ubuntu 22.04) runners, `scripts/build_installer.py` builds the program with PyInstaller (`packaging/dlnet.spec`), **runs the packaged program itself** (`--version`, `selfcheck`, one `design` and then `run-script train.py` and `predict.py` of the output package, `serve` answering `/healthz` and MCP `initialize`), and only then creates the installer (Inno Setup on Windows, `dpkg-deb` on Linux, and also `rpmbuild` in a Fedora container for the `.rpm`). Then `scripts/test_install.py` **really installs the package just created** like a user (Windows `setup.exe /VERYSILENT /CURRENTUSER`, Linux `sudo apt-get install ./*.deb`, and the `.rpm` is installed with `dnf install`, used (`--version`, `selfcheck`) and removed with `dlnet uninstall --yes` in a clean Fedora container, which also checks that a client entry made by `dlnet mcp register` is gone), checks `SHA256SUMS`, calls `dlnet` from the new PATH (`--version` matches the file name, `selfcheck`, `serve` answers `/healthz`), then uninstalls and checks that the program and the PATH entry are removed. Only when `python scripts/release.py assets` sees every file are the tag and the GitHub Release created (with the wheel and sdist). If one platform fails to build or run, that version is not released; fix it and push again, and `release.yml` re-runs by itself.

Trial build on your machine (creates the installer for the operating system you are using in `dist/installers/`):

```bash
pip install ".[design]" -r requirements-bundle.txt "pyinstaller==6.22.0"     # torch CPU first, unless you want a package of several GB
python scripts/build_installer.py
```

Not available yet: code signing (Windows Authenticode, Apple notarization), Homebrew / winget packages, Windows ARM. **macOS Intel is not supported**: PyTorch stopped releasing builds for macOS x86_64 since 2.3, and DLNet uses PyTorch 2.15 and has not been tested with PyTorch 2.2.
