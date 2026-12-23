# DLNet

Automatically proposes Top-K deep learning baselines (PyTorch) for a dataset. Architecture: see `agent.md`.

**Full documentation: [`doc/`](doc/README.md)** (user guide, command reference, architecture, algorithms).

## Install as a program (no Python needed)

Each release (the **Releases** page) ships Windows, Fedora and Ubuntu installers (`.exe`; `.rpm` for Fedora: `sudo dnf install ./DLNet-<ver>-linux-x64.rpm`; `.deb` for Ubuntu) and the npm launcher. Since v2.9.0 there is no macOS `.pkg`, no portable `.zip`/`.tar.gz` and no Linux ARM64 package; on those systems use npm, pip/pipx/uv or the container. After installing, use the `dlnet` command in a terminal (`dlnet --version`, `dlnet selfcheck`, `dlnet design ...`, `dlnet serve`). CI really installs each package, runs it and uninstalls it before the tag is created. Keep it current with `dlnet update` (`--check` to only look) and remove it cleanly with `dlnet uninstall` (user data first, then the package). Details, GPU, updating and uninstalling: [doc/install.md](doc/install.md).

## Run in a container (Podman / Docker)

Since v1.8.2 the repo has a `Containerfile` (Python 3.12, PyTorch CPU, DLNet). Data and results live in a folder on your machine, mounted at `/workspace`:

```bash
podman build -t dlnet -f Containerfile .
```

```bash
podman run --rm -v ./work:/workspace:Z dlnet design --data data.csv --target y --budget 10m --out runs/a
```

Dashboard + MCP server: `podman run -d --name dlnet -p 127.0.0.1:8780:8780 -p 127.0.0.1:8781:8781 -v ./work:/workspace:Z dlnet` (or `podman compose up -d`, Quadlet, or the image `ghcr.io/duy-huan/dlnet:latest`), then open `http://127.0.0.1:8780/`. Ports (v2.10.0): dashboard 8780, MCP server 8781 (8765 is LeafGit's; a busy port is named, never replaced automatically). Windows / macOS need a `podman machine` with at least 8 GB RAM, and the mount path syntax differs from Linux. The full guide covers installing Podman, commands for each operating system, the shortcut alias, the MCP server, updating to a new version and a table of common errors: [`doc/install.md`](doc/install.md#run-in-a-container-podman--docker). The image is built and tried with Podman on CI at every commit (`scripts/test_container.py`).

## Quick install (Python environment)

The virtual environment (`.venv`) is **not** in git (it weighs gigabytes, is specific to each machine, and GitHub rejects files over 100 MB). The repo records the **Python version** (`.python-version` = 3.12) and the **package list** (`requirements.txt`). After `git pull`, use Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # add pytest/ruff: requirements-dev.txt
pip install -e .                   # puts the `dlnet` command on your PATH
dlnet start                        # guided first run on a built-in sample (or your --data): checks, design, Top-K
dlnet doctor                       # python, torch, device, folders, disk, ports, CA store, update server; runs a 5 second design
dlnet quickstart                   # first run on a synthetic CSV, offline, about a minute
```

`dlnet selfcheck` is kept (a 30 second end-to-end check). Without `pip install -e .`, run `python -m dlnet ...` from the repo root instead. On Linux/Windows a lighter CPU-only torch is enough: see the comment line in `requirements.txt`.

Optional (does all the steps above in one command, finds Python 3.10–3.13 by itself and falls back to the PyPI torch if the network blocks the other index): `./scripts/setup_env.sh` or `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1`. CI verifies both paths (the script and `requirements.txt`) on every push.

## Status
- `tabular` plugin (CSV) and `hsi` plugin (hyperspectral images: cube + ground truth, pixel classification).
- **v2.1: 2024–2026 sequence architectures** in the zoo: RWKV-7, Kimi Delta Attention + MLA (Kimi Linear, DeepSeek), Forgetting Transformer, Mamba-3, and a shared `scan2d_block` for images / HSI; families `rwkv7`, `kimi_linear`, `fox`, `mamba3`, `mamba3_vision`. Written in pure PyTorch, numerically checked against flash-linear-attention 0.6.0 and state-spaces/mamba (job `verify-v21`).
- **v2.0: `hsi_sr` plugin, hyperspectral image super-resolution.** Given a high-resolution cube, DLNet creates the low-resolution images itself (Wald protocol, `--scale`, `--degrade bicubic|gauss`), searches for networks among the SRCNN, VDSR, EDSR, RCAN, SSPSR, 3D-FCNN, SwinIR (window attention), MST++ (spectral attention) and low-rank (CP convolution + spectral subspace) families and the zoo (pixel shuffle head + bicubic residual), and compares them with nearest / bilinear / bicubic interpolation by MPSNR, SSIM, SAM, ERGAS. `predict.py` upscales a low-resolution cube of any size. Guide: [doc/user-guide.md](doc/user-guide.md#4-running-by-problem-type).
- `dlnet unfold` command: deep unfolding (LISTA) for the inverse problem `y = A x + noise` when the matrix `A` is known.
- Library modules: Tensor-LoRA (`dlnet/tensor_lora.py`), HOSVD (`dlnet/tensor.py`); not yet used by `design`.
- `graph` plugin (X, A, y), `recsys` (ids, y), `image_reconstruction` (X only); command `dlnet gan --data images.npz` (DCGAN, ranked by MMD).
- `image_classification`, `image_segmentation` (mask `y` (N,H,W), metric mIoU) and `timeseries` plugins (`.npz` file with `X` and `y`), and the `audio` plugin (`.npz` with `wave`, `y` and `recording`: waveform windows split by recording, so windows of one recording never straddle train and test) and the `volume` plugin (`.npz` with `vol` (N, D, H, W[, C]), `y` and `subject`: 3D images split by subject; families `cnn3d`, `resnet3d`) and the `forecasting` plugin (`.npz` with `series` (T[, C]), options `--lookback` / `--horizon`: multi-step forecasts split in time order with a gap, scored against persistence, ridge and a random forest). Tabular (`--target a,b`), image and series data accept several targets per sample: multi-output regression, or multi-label classification when every target column is 0/1 (macro F1).
- **Module zoo `dlnet/zoo/` (260 modules + 11 segmentation decoders, from torchvision, timm, segmentation_models_pytorch, MONAI and the official code of 2022–2025 papers; numerically checked against the original code on GitHub Actions, see `THIRD_PARTY.md`)**: every `design` adds architectures from the zoo (`--zoo`, `--evolve`: aging evolution); `dlnet zoo` lists the modules; `dlnet plugins` lists the domain plugins (file formats, tasks, split unit, metrics); sources are in `THIRD_PARTY.md`. [doc/zoo.md](doc/zoo.md) is the generated catalog (kinds, domains, licence, source per module). [doc/library-catalog.md](doc/library-catalog.md) is the plan and progress of the library (sources, licences, status per track, metrics). v1.4 added 21 modules and 13 families (DLinear, TSMixer, TiDE; GATv2, GCNII, APPNP, SGC; xDeepFM, AutoInt, FiBiNET; Set Transformer, attention pooling; InceptionNeXt, FocalNet, non-local, PVTv2, BlurPool, SimAM, GeM); 53/53 checks against the original code match. v2.0 added 4 super-resolution blocks (`edsr_block`, `rcab`, `ssb`, `sr3d`) written from the papers, not yet numerically checked.
- **Plotting and comparison toolbox (`dlnet/toolbox/plot/`, `dlnet plot`)**: SVG-first, stdlib-only figures (`Figure` with `.svg`, `.data()`, data-generated `.caption`, `.save(path)`, colour-blind-safe palette, light/dark CSS variables, no inline JS) covering design comparison (ranking bars with CI, paired-difference vs baseline with Holm marks and noise band, verdict strip, Friedman/Nemenyi CD diagram, seed variance, Pareto front, learning curves, budget vs score) and classification diagnostics (confusion matrix, per-class P/R/F1, OA/AA/kappa, one-vs-rest ROC/PR, calibration curve + ECE). Guide: [doc/user-guide.md](doc/user-guide.md#plotting-and-comparison-dlnet-plot).
- **Chat building blocks (v2.7.0, `dlnet/chat/`)**: a live model pool for Claude Code, Codex and agy (provider API, CLI, config file, offline list, each entry labelled with its source), usage-limit windows per agent (unknown is never shown as 0%) and the handoff that continues a session on another provider or model. See [doc/ui.md](doc/ui.md#chat-models-usage-limits-and-handoff).
- **Image data analysis and seed selection**: `[datacard]` (spectrum, correlation length, position dependence, random convolution probe...), `--context "medical CT"`, `--goal small`, `--seeds N`, `--scheduler hyperband`. Measured on MNIST/Fashion: the prior cannot yet predict the ranking (`agent.md` §16.5), so by default no candidate is dropped.
- **DLNet as an MCP server over stdio** (`dlnet mcp --stdio`, no port, no token; `claude mcp add dlnet -- dlnet mcp --stdio`, or `dlnet mcp register <client>` for Claude Code, Codex, Antigravity, Cursor, VS Code, Gemini CLI, Claude Desktop). Guide: [doc/mcp-server.md](doc/mcp-server.md).
- **Chat with your agent** (`dlnet chat`): talk to Claude Code, Codex or agy in a terminal; the agent calls DLNet's tools (profile, design, leaderboard, train, predict) through a per-session MCP configuration, read-only by default (`--permission ask`). Sessions live in `<workspace>/chats/` and are shared with the dashboard. Guide: [doc/user-guide.md](doc/user-guide.md#chat-with-an-agent-dlnet-chat).
- **DLNet is an MCP service over HTTP** (`dlnet serve`): Claude Code, Codex, Antigravity connect to `http://<host>:8781/mcp` and use DLNet to analyze data, generate networks, train, evaluate and predict (33 tools with output schemas, resources for reports and models, compare / explain / export, background jobs, tokens, isolated workspace; the token is as powerful as a shell for the server's user, so run it in the container: threat model in the guide). Guide: [doc/mcp-server.md](doc/mcp-server.md).
- **MCP robustness**: a crashing tool is an error reply (never a hung client), a burst of clients is queued instead of reset, a full disk is one `E-DISK-WRITE` line, epoch budgets obey the server limit, the leaderboard keeps its noise / group fields, run names are reserved, sweeps rank only comparable configurations and a probe cannot overwrite a better trained model. See [doc/mcp-server.md](doc/mcp-server.md), [doc/lab.md](doc/lab.md).
- **MCP over npm (stdio)**: `claude mcp add dlnet -- npx -y @winxkin/dlnet` (a Node launcher in `packaging/npm`; uses `dlnet` on PATH, otherwise Podman / Docker). See [doc/mcp-server.md](doc/mcp-server.md).
- **v1.8**: base layer library (nearly all of `torch.nn` + tensor operations, `dlnet/zoo/ops_prim.py`) and a rewritten `dlnet paper import`: **75/75 torchvision classification networks are rebuilt bit-for-bit** from the original code (ResNet, EfficientNet, ConvNeXt, ViT, Swin v1/v2, MaxViT, ...), checked with `scripts/bench_import.py`; v1.8.1: timm (fixed sample of 200 networks) **161/163 rebuilt bit-for-bit**, including networks with an `if` on sizes in forward; 5 new efficient blocks for the search (FasterNet, MambaOut, MobileViT v1/v2, EdgeNeXt), bit-for-bit identical to timm.
- **v2.10.1 hotfix**: `python train.py --seed N` of an exported package repeats (the seed was set after the network was built); the installed program uses the GPU: `dlnet env setup` builds `~/.dlnet/gpu` and every command then runs there (`doctor` shows the state); `python -m pytest <package>/tests` works from any folder; a machine without git gets "git is not installed" and the install command (the packages recommend git); MCP `example run` and `dlnet env status` work in the installed program; `dlnet env` reads the CUDA version of the new nvidia-smi and picks wheels that exist (cu134, cu132, cu130, cu126, rocm7.2); on a GPU the 3-D HSI networks (SSRN, SSFTT, HybridSN, CNN3D, FNO2d, FAHM) can be built again, and a candidate that raised an error is named in the leaderboard warning.
- **MLflow tracking** (v2.10.0): `dlnet mlflow set --uri http://minipc.lan:5000` records every trial, sweep trial and `dlnet design` (parent run + one child per Top-K entry) on your own MLflow server: per-epoch curves, params, final scores, `config.yaml` / `report.md` / `metrics.jsonl`, with no `mlflow` package and no risk for training (3 s timeout, one warning, then off); `dlnet mlflow sync` backfills. See "Record runs to MLflow" in [doc/user-guide.md](doc/user-guide.md).
- **v2.3**: **Training lab** (Lab page): real training that records hyperparameters, per-epoch metrics, checkpoints and a report (`dlnet trials`), PyTorch auto-installed for the right GPU (`dlnet env`), parallel training on this machine and Google Colab with compute unit monitoring (`dlnet colab`), hyperparameter sweeps from the Top-K with a paired test + Holm (`dlnet sweep`); readable through the web, CLI and MCP. See [doc/lab.md](doc/lab.md).
- **Clearer verdicts and warnings** (v2.10.0): a top-1 far below the reference is called worse (and flagged when it is at the majority-class score), the "Inconclusive" and "Not reliable" verdicts show the best reference and both margins vs noise, the block-split and optimistic-test warnings say what to do, and `--budget Nep` on a CPU runs auto threads as 1, so the same command and `--seed` repeat exactly ([doc/user-guide.md](doc/user-guide.md)).
- **The module zoo as a toolbox** (v2.12.0, `nn` domain): `dlnet toolbox list --domain nn`, `dlnet toolbox search`, `dlnet toolbox doc nn.<op>` give every zoo block (generated from the registry, so a new op appears by itself) with its kinds, parameters and defaults, source paper or repository with the licence of that source, cross-check status as recorded in `THIRD_PARTY.md` ("not cross-checked" where that is the truth), the size and FLOPs of a small instance and a runnable example; `dlnet vendor add nn.<op>` copies a block into a project's `lib/` as plain PyTorch that runs without DLNet. The dashboard Toolbox page and the MCP tool `dlnet_toolbox` show the same entries. Guide: [doc/user-guide.md](doc/user-guide.md#neural-blocks-as-a-toolbox-nn).
- **Toolbox function browser** (v2.10.0): `#/toolbox` in `dlnet ui` lists the HSI and plot functions in a tree with search, signature, citation, docstring and "Copy as code", and previews each plot from sample data. Guide: [doc/ui.md](doc/ui.md#toolbox).
- **Dashboard shell** (v2.9.0): `dlnet ui` has a new top bar (Home, Projects, Editor, Toolbox, Examples, Results; Chat, Jobs and Settings on the right). Home is drop data, target, budget, **Design**; Results groups the verdict, the ranking and the Diagram / Curves / Confusion / Report / Code tabs; Settings holds AI clients, the system check, theme and workspace; old `#/start`, `#/designs`, `#/lab`, `#/files`, `#/connect` links redirect. Guide: [doc/ui.md](doc/ui.md). After a restart of `dlnet ui` an open tab now gets the normal "reload the page" message instead of a raw 501 page (rejected requests no longer corrupt the connection).
- **v2.2**: **dashboard** `dlnet ui` (five sections: Start, Designs, Lab, Files, Connect; runs with a "Why #1" explanation, live progress and side-by-side compare, designed models, jobs + live logs, every CLI command as a form, MCP server management with copy-paste registration commands and the connection status of Claude Code / Codex / Antigravity, machine folder picker, keyboard and screen-reader friendly, usable on a phone, a "Check for updates" button) and a **container environment** that runs the dashboard + MCP server (`compose.yaml`, Quadlet, GHCR image). See [doc/ui.md](doc/ui.md), [doc/install.md](doc/install.md).
- **v1.7**: `dlnet plan` (estimate before running), comparison with 10-20 papers in one command with a paired t-test + Holm correction, LaTeX table `results.tex` (`dlnet latex`), and the **optional web interface `dlnet ui`** (6 screens, light/dark). Guide: [doc/ui.md](doc/ui.md).
- `--rung-score val|tse|val+tse`, `--rungs`: how each successive halving rung is ranked (TSE, Ru et al. 2021). Measured at v1.5: does not improve top-1, the default stays `val` (`qa/reports/v1.5.0/`).
- `--meta-store file.jsonl`: learns the family order from previous runs (only reorders; measured 58% top-3, the 80% target is not reached yet).
- FLOPs/VRAM cost model (`--max-flops`, `--max-vram`), Mamba/Mamba-2. Not yet available: numbers on real sample image data (CIFAR...) and real time series.

**DLNet skills for AI agents** (v2.7.0): `dlnet skills list`, `dlnet skills show NAME` and `dlnet skills install claude|codex|agy` give an agent short, checked playbooks for using DLNet (design workflow, reading results honestly, troubleshooting); the MCP tool `dlnet_skills` serves the same text. `skills/` in this repository is different: playbooks for people who change DLNet's code. See [doc/user-guide.md](doc/user-guide.md#dlnet-skills-for-ai-agents).

**Domain toolboxes** (`dlnet/toolbox/`, `dlnet toolbox list|doc|search`): pure NumPy/SciPy classical domain functions separate from the neural module zoo, extensible via the `dlnet.toolboxes` entry point group. Starts with 23 Hyperspectral Imaging (HSI) functions (cube I/O with ENVI/JSON headers, RGB/CIR/false-colour rendering, band selection/resampling, PCA, MNF and MNF denoising, SAM, SID, SAM library classification, NDVI/NDWI/NDBI/NBR indices, N-FINDR and PPI endmembers, FCLS unmixing, RX anomaly detection, CEM/matched-filter/ACE target detection, Brovey and PCA pansharpening, ISODATA clustering and SLIC superpixels), each with its paper citation. The read-only MCP tool `dlnet_toolbox` (`list`, `search`, `describe`) and the skill `dlnet-toolbox` let an AI agent find them. Reference: [doc/toolbox.md](doc/toolbox.md).

**Projects in the dashboard**: `dlnet ui` > Projects lists your project repositories and has a New project wizard, Git & Sync (commit graph, commit / push / pull, branches, per-hunk revert and conflict choices, versions, stash), Worktrees, GitHub (visibility changes need the visibility typed back; a push is never forced) and Health. See [doc/ui.md](doc/ui.md#projects).

**Projects, Git, GitHub and worktrees**: `dlnet project new|open|list|check|config`, `dlnet git status|diff|log|commit|push|pull|branch|stash|resolve`, `dlnet worktree list|add|remove`, `dlnet github auth|repo|visibility|issue|pr|release`, and `dlnet version create|restore|release` manage project repositories using your own `git` and `gh` CLIs (no tokens stored), with safety checks, backup commits before pull/restore, per-hunk conflict resolution, and git-ignored worktrees under `.dlnet/worktree/`. See [doc/user-guide.md](doc/user-guide.md#projects-git-github-worktrees-and-versions).

**Research project** (`dlnet project new NAME --dest DIR --git`, `dlnet project check|promote|exp new`, `dlnet chat --project DIR`): a long-running layout (`src/<pkg>/`, `configs/exp/E0NN.yaml`, `data/manifest.json` with sha256 per file, fixed `splits/`, `experiments/LOG.md`, `requirements.lock`, `AGENTS.md`, `paper/`) in which every reported number traces to one commit, config and data version; `project check` verifies that chain, `promote` turns a lab into an experiment, and the generated project and its tests run without DLNet. See [doc/user-guide.md](doc/user-guide.md#research-project-dlnet-project-new---git).

**Example notebooks** (`dlnet example`; in the dashboard, the **Examples** page: gallery by field, Open into your own folder with git/GitHub, Run all, benchmark tables, Open in Editor, and the `--jupyter` command line to copy): runnable percent-cell notebooks (`example.py` + `example.ipynb`) laid out under `examples/<field>/<topic>/` (indexed in [examples/INDEX.md](examples/INDEX.md)). `dlnet example list|show|open|data|check|run` lists packaged examples, opens one into your own external project folder (with `AGENTS.md`, `.agents/memory.md`, `.gitignore`, `.gitattributes`, `dlnet.project.yaml`), checks structure and split leakage, and runs notebooks via the optional `dlnet[notebook]` extra (`pip install -e ".[notebook]"`). The MCP tool `dlnet_example` exposes the same workflow to AI agents. See [doc/user-guide.md](doc/user-guide.md#example-notebooks-dlnet-example).

**Optional local VS Code Server (`dlnet ide`)**: `dlnet ide start|stop|status|url --folder DIR` launches an externally installed `openvscode-server` or `code-server` on `127.0.0.1` with a mode-`0600` per-workspace connection token (or prints Remote-SSH / Dev Containers guidance when neither is installed); `--port N` on a busy port is refused at once, naming the program that holds it. The dashboard embeds it on the **Editor** page (`#/editor`) with an exact loopback `frame-src` CSP; containers also ship an opt-in `ide` profile in `compose.yaml` and Quadlet unit `packaging/container/dlnet-ide.container`. See [doc/ui.md](doc/ui.md).

**Vendor the code a project uses** (`dlnet vendor add|sync|check|update`, experimental): copies the toolbox functions, zoo blocks and exported `model.py` files a project uses into its own `lib/` (only the definitions they need, imports rewritten to relative ones, nothing under `lib/` imports `dlnet`), with a `lib/MANIFEST.json` (origin, sha256, paper reference), a licence note (DLNet is UNLICENSED) and a minimal `requirements.txt`, so a clean `git clone` of the project runs with only numpy/torch. See [doc/user-guide.md](doc/user-guide.md).

## Quick try
```bash
pip install -e ".[design]"
dlnet quickstart                                   # synthetic CSV, offline, ~1 minute: prints the leaderboard path and next steps
dlnet doctor --json                                # installation checks for scripts and agents (exit 0 / 1)

# tabular
dlnet design -d data.csv -t label -b 5m -k 3        # short flags; --json prints the result on stdout, logs go to stderr

# hyperspectral (.mat / .npz / .npy)
dlnet design --data cube.mat --gt gt.mat --split block --patch 9 --pca 30 --budget 10m --topk 3

# images (.npz: X (N,H,W[,C]), y) and time series (.npz: X (N,T[,C]), y)
dlnet design --data images.npz --budget 10m --topk 3          # y (N,): classification
dlnet design --data masks.npz --budget 10m --topk 3           # y (N,H,W): segmentation
dlnet design --data series.npz --budget 10m --topk 3

# hyperspectral image super-resolution (high-resolution cube; an .npz with an hr array picks the plugin by itself)
dlnet design --data PaviaU.mat --plugin hsi_sr --scale 4 --budget 30m --topk 3
# the same cube as an LR-HSI + HR-MSI fusion task (the MSI is simulated with a spectral response)
dlnet design --data PaviaU.mat --plugin hsi_sr --task fusion --scale 4 --msi-bands 4 --budget 30m --topk 3

# inverse problem y = A x + noise (.npz containing A, Y, X): LISTA versus ISTA / FISTA with the same number of iterations
dlnet unfold --data problem.npz --layers 4,8,16 --epochs 100
```
Every baseline comes with hyperparameters (lr, weight decay, batch, epochs, schedule) under `hyperparameters` in `config.yaml`/`leaderboard.json`, estimated with an LR range test + gradient noise scale and accepted only when better than the version found by the search.
Integer labels that are consecutive class codes (0..K-1) in an image/series file are taken as classification even if K > 20; when unsure DLNet prints a warning, and you can force it with `--task`. Candidates are built one at a time, and a candidate that cannot be built (out of memory) is dropped instead of breaking the run.
`--cv-splits K`: ranks the finalists on K different data splits (HSI uses 3 block splits by default), so that +/- std includes the variation from the split. The splits share one held-out test set, so no test row is used to select a model.
`leaderboard.md` also has a correlation table for the zero-cost proxies (for reference only, they do not drop candidates). Re-running the same command reuses the trainings that are already done (`--no-cache` turns this off). A model ranked on a short search is marked "ranked at N epochs, not trained to full budget". `--final-share 0.3` retrains the Top-K with the full recipe from a reserved part of the budget (informational; the ranking is unchanged). It helps only when the reserved share per model is well above the search epochs (about 480 epochs of budget or more); at `--budget 60ep` it did not help (`qa/reports/2.7.0/final-share/`).

Every output folder has `baselines.ipynb` (Jupyter / Google Colab: environment setup, data, block diagram, train each baseline, comparison, reload) and every package has `architecture.svg` (paper-style block diagram); for an old folder: `dlnet notebook <out> --data <file>`. `dlnet paper import` generates a draft card from the original code (torch.fx); `dlnet design --papers papers/` trains the networks from papers on the same data, with the same protocol as top-1, and adds a comparison table (number reported by the paper / shared protocol / authors' recipe). **Networks from papers**: write a published network as a YAML card in `papers/` (one line `{id, from, module, args}` per block), and `dlnet paper check|build|verify` rebuilds it as a baseline and measures its fidelity to the authors' original code (A/B/C; see doc/user-guide.md). `predict.py --export model.pt2` saves the `torch.export` graph (graph and weights only). The `model.py` of each package is the generated network itself, written in pure PyTorch (only `import torch`, no DLNet dependency): copying just that file into a notebook works (`from model import build_model`). Old packages: `dlnet standalone <package>`.

Results: `dlnet_out/leaderboard.md` and `dlnet_out/top1_*/ ...` (every package is self-contained: `model.py`, `core.py`, `train.py`,
`config.yaml`, `report.md`, `tests/`). Fully train a package: `python train.py -h`.

## Notes on HSI evaluation
- `--split auto` (the default): `block` when `--patch` > 1, else `pixel`.
- `--split pixel`: few-shot split by pixel, but the train/test patches overlap so OA is usually inflated; with `--patch` > 1 the leaderboard marks the split as leaky and declares no win.
- `--split block`: split by non-overlapping blocks, dropping pixels whose patch touches another split's region. The numbers are more honest. If the requested block puts some classes only in validation/test (small scenes), smaller blocks are tried (never below patch + 2) so every class is in train; if fewer than two classes can reach train, the run stops with `E-DATA-UNUSABLE` and says what to change. The block size used is stored in `config.yaml`.
- The ranking is only an estimate from a small budget; ranks in the same `group` may swap after full training.

## Development
Before pushing: `python scripts/ci_local.py` runs the CI gates on your machine (`--quick` a few seconds, `--full` all tests, `--coverage` the CI coverage job with its 100 % floor). Install the hook once: `python scripts/ci_local.py --install`, after which every `git push` is checked first. With `--podman` the gate container is named after the worktree, stopped on Ctrl-C/SIGTERM, and a second `--podman` gate on the same worktree is refused with the command to stop the first.

Testing: **100 % coverage** (since v1.9.0; the CI job `coverage` fails below 100 %). Every fixed bug has a regression test (`pytest -m regression`). A few lines that only run with a CUDA GPU or on Windows are marked `# pragma: no cover` with a reason.

## Roadmap and QA
Planned versions are written up in [`upgrade/`](upgrade/README.md); install and agent-integration scenarios are in [`qa/scenarios/`](qa/scenarios/README.md) (`python qa/run_scenarios.py`).

## Versions
See [CHANGELOG.md](CHANGELOG.md) and the Releases page (tag `vX.Y.Z`). Release process: `agent.md` §11.2.
