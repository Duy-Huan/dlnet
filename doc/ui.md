# Dashboard (`dlnet ui`)

The dashboard lets you use DLNet **through the interface alone**: pick a folder, import data, run every CLI command from a form, follow the log live, see every network you have designed, and manage the MCP server and AI clients (Claude Code, Codex, Antigravity). It reads and writes the same working directory as the CLI, so runs started in a terminal or by an AI show up here too. Every action shows the equivalent CLI command.

```bash
dlnet ui                                    # opens http://127.0.0.1:8766 in the browser
dlnet ui --workspace ~/research/hsi-paper   # open a specific workspace
dlnet ui --port 9000 --no-browser
```

The first time, without `--workspace`, DLNet creates `./dlnet-workspace`. From then on it opens the most recently used workspace (the list is stored in `~/.dlnet/ui.json`, readable only by you because it holds the MCP server token). In a container: see [install.md](install.md#run-in-a-container-podman--docker); the dashboard and the MCP server run together in the container.

## Workspace

A folder containing:

| Folder | Contents |
|---|---|
| `data/` | data: `.csv`, `.npz`, `.npy`, `.mat` |
| `papers/` | paper cards `.yaml` to compare against |
| `runs/` | one folder per `design` run (`runs/_trash/` keeps discarded runs) |
| `jobs/` | state and log of every job (written by the dashboard, the MCP server and AI) |

A run started in a terminal (`dlnet design ... --out runs/name`) inside the workspace also shows up on the dashboard.

## Screens

Left sidebar: **Overview, Runs, Models, Training Lab, Jobs, Files, Commands, AI, System**, the **New run** button, and the workspace folder (click to change it). A green dot next to AI means the MCP server is running; the number on Jobs is the number of running jobs.

1. **Overview**: number of runs, designed networks, running / failed jobs, the state of the MCP server and the active AI clients; the latest job, the latest results, the three AI clients and their most recent tool calls. Refreshes itself every few seconds.
2. **Runs**: every folder in `runs/` with top-1, val (± deviation), test, time and status; there is a search box. Click one to see details:
   - the Top-K table, the best classical baseline and each paper (last column: Δ test against top-1 together with the Holm-corrected p-value);
   - the block diagram of top-1, the main files, download the whole run as a `.zip`;
   - the command that was run, the LaTeX table, the log;
   - **Open folder** (in the machine's file manager), **Stop** while it is still running, **Move to trash** (moves to `runs/_trash/`, nothing is deleted).
3. **Models**: every network proposed by the runs (one row per Top-K package) with a thumbnail diagram, network family, number of parameters, FLOPs, val, test; search, filter by run, sort. Click a network:
   - the block diagram, the architecture as a zoo spec, the package files, and `report.md`, `model.py` (pure PyTorch), `config.yaml`, `train.py`, `predict.py` viewable right on the page;
   - **Full training…** and **Predict…**: choose data in the workspace (or import from the machine) and run `dlnet_train` / `dlnet_predict` as a job;
   - **Pure PyTorch** (`dlnet standalone`), download `.zip`, open folder.
3b. **Training Lab** (`#/lab`): every real training of the designed networks (each one is a folder `trials/<id>/`, also readable with `dlnet trials` and the MCP tool `dlnet_trials`...). The list is filterable by status and updates live; the detail of one training has loss / validation curves per epoch, a table of the hyperparameters used compared with the designed ones that were found, the analysis report, and the buttons **Stop, Resume** (from a checkpoint), **Clone, Use weights** (copied into the package for prediction), **Delete**. **New training…** picks the network, data, target column and epochs / seed / lr / wd / batch / device / numeric precision; tick two or more runs and then **Compare** to overlay the curves and place the hyperparameters side by side.
4. **Jobs and logs**: every job of the workspace, including jobs started by AI through the MCP server or by another DLNet process, labeled with the source (dashboard, AI client, other process). Filter by running / failed / source. The log of a running job scrolls live (scroll up to stop following), download the log, see the command, **Stop** the job. A job started by AI is stopped through the very MCP server that ran it; a job from another process must be stopped in that process.
5. **Files**: the workspace file tree, drag and drop to upload (data into `data/`, `.yaml` into `papers/`), or **Import from this computer…**: browse any folder on the machine and copy files into the workspace (large data does not need to go through the browser). Click a file to see what DLNet recognizes it as (image, hyperspectral image, table...), its size, the number of classes; text files show their content.
6. **New run**: choose the input (or import from the machine) and the ground truth (a hyperspectral image needs a `.mat` label file; DLNet guesses the file with `gt` in its name), the output name (set automatically if left empty), the budget, the number of baselines, and the papers to compare. The **Advanced options** section has every remaining option of `dlnet design`, read from the CLI; whichever option you set, the dashboard runs the CLI command with exactly that option. **Estimate first** runs `dlnet plan` (below).
7. **Commands**: every CLI command (`design`, `plan`, `paper`, `notebook`, `standalone`, `latex`, `unfold`, `gan`, `selfcheck`, `zoo`) as a form with each option, **taken directly from the CLI's argument parser** (`dlnet/cli_schema.py`): add an option to the CLI and the form has it immediately, with no interface change (`tests/test_dashboard.py` checks this for every command). A command runs only if it is valid according to the CLI's own parser; it runs as a job in the workspace and opens the log page. Three commands have no form: `ui` (the dashboard itself), `serve` (managed by the AI page), `run-script` (runs any Python file; training and prediction are on the Models page).
8. **AI** (below).
9. **System**: DLNet and PyTorch versions, device (CPU / CUDA / MPS), number of threads, the catalog of 221 zoo modules with search and filtering by input kind, and the **Self-check** button (`dlnet selfcheck`).

## AI page: managing the MCP server and clients

The **MCP server** (`dlnet serve`) runs as a child process of the dashboard:
- Start, stop, restart, **Test connection** (the dashboard plays an MCP client itself: `initialize`, `tools/list`); shows the address, process and uptime.
- Settings: port, simultaneous jobs, maximum budget, allow the local network, allow downloading public datasets, **start automatically when the dashboard opens**. The equivalent `dlnet serve` command is shown next to them.
- **The token is kept between starts** (in `~/.dlnet/ui.json`, permissions `0600`), so registered clients keep working after a restart. **New token** makes a different token (clients must be updated again).
- **Recent tool calls** (tool, client, time, success or error), **open sessions**, and the server log. The server reports through `GET /status` (needs the token); it is kept in memory only and does not store call parameters.

**AI clients on this computer** (Claude Code, Codex CLI, Google Antigravity): each client has a card showing whether the program is installed, whether DLNet is already in its configuration, its **state**, and the last time it used DLNet:

| State | Meaning |
|---|---|
| not connected | the client's configuration has no `dlnet` entry |
| needs update | the `dlnet` entry points to another address or token (the port or token has changed) |
| server stopped | registered, but the MCP server is not running |
| ready | registered with the correct server and token |
| connected | the server received a call from that client in the last 15 minutes |

The **Connect** button writes the `dlnet` entry into the client's own configuration (the first time it keeps a copy `<file>.dlnet-backup`, the rest of the file is left unchanged), **Disconnect** removes that entry; afterwards restart the client. Configuration files:

| Client | File | Entry |
|---|---|---|
| Claude Code | `~/.claude.json` (user scope) | `mcpServers.dlnet = {type: "http", url, headers}` |
| Codex CLI | `$CODEX_HOME/config.toml` (default `~/.codex`) | `[mcp_servers.dlnet]` with `url` and `http_headers` |
| Antigravity | `~/.gemini/config/mcp_config.json` (older versions: `~/.gemini/antigravity/mcp_config.json`) | `mcpServers.dlnet = {serverUrl, headers}` |

A client is recognized by the `clientInfo` it sends when it connects, or by its User-Agent. **Honesty about verification**: Codex's keys come from the Codex source code (`codex-rs/config/src/mcp_types.rs`), the Antigravity path comes from the Antigravity documentation; writing and removing the configuration is tested with fake files, but has not been run with these three programs themselves.

In a container, the client's configuration lives on the host machine so the dashboard cannot write it: the card shows a command to copy and run on the host, and the state comes from the server's activity.

## Light/dark theme

- The theme button in the top corner cycles between *Auto* (follows the operating system), *Light* and *Dark*. The choice is remembered.
- Colors are declared only as CSS variables, and a test checks that both modes define every variable.
- The interface is English only. Its strings live in one table, `dlnet/ui/i18n/en.json`; `tests/test_ui.py` checks that every key the code uses exists, that every key is used, that no string is empty, and that no string is hard-coded in `app.js`. When you add new text to the interface, add a key to `en.json`.

## Estimating before you run: `dlnet plan`

The interface uses this command, but it can run on its own:

```bash
dlnet plan --data data/cifar10.npz --budget 10m --papers papers/
dlnet plan ... --json          # JSON (the interface and the MCP tool dlnet_plan read this form)
```

**How it works** (takes 1–3 minutes, no network is trained to convergence):
- Loads the data as `design` does and runs the classical baselines (the score to beat).
- Generates candidates with the same options and size limits.
- Measures **one training step** of 8 candidates spread from small to large and of each paper network. `design` also uses this same measurement to keep to the time budget.

**What it reports:**
- The number of candidates reaching each successive-halving round.
- Search time. With an epoch budget, time = number of epochs × measured seconds per epoch.
- Paper comparison time, counted on top of `--budget`.
- Which paper cards will be skipped, and why (different input size, error).
- The classical score to beat.

**It does not predict network scores.** The only score figures are the classical baseline, which is really measured, and the number the paper itself reports on its own data split.

## Security

- The interface listens only on `127.0.0.1`.
- Each start creates a random token embedded in the page. Every API call must send the token, so a page from another site cannot call it.
- The `Host` header must be this machine (against DNS rebinding). Calls from another origin are rejected.
- Downloaded files are shown as text and are never executed.
- Paths are always kept inside the workspace. Only the Workspace screen may browse folders on the machine, to choose a workspace.

- Importing files from the machine only copies **into** the workspace (data or paper cards); the Commands page runs through the CLI's own parser, not free-form command strings.
- A client configuration file is modified only when you click Connect / Disconnect, and there is always a first-time backup.

So the dashboard is a single-user tool on your own machine. Do not expose it to the network; to let an AI on another machine use DLNet, use `dlnet serve` with a token ([mcp-server.md](mcp-server.md)).
