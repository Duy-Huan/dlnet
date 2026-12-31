# Dashboard (`dlnet ui`)

The dashboard lets you use DLNet **through the interface alone**: pick a folder, import data, run every CLI command from a form, follow the log live, see every network you have designed, and manage the MCP server and AI clients (Claude Code, Codex, Antigravity). It reads and writes the same working directory as the CLI, so runs started in a terminal or by an AI show up here too. Every action shows the equivalent CLI command.

```bash
dlnet ui                                    # opens http://127.0.0.1:8780 in the browser
dlnet ui --workspace ~/research/hsi-paper   # open a specific workspace
dlnet ui --port 9000 --no-browser
```

The first time, without `--workspace`, DLNet creates `./dlnet-workspace`. From then on it opens the most recently used workspace (the list is stored in `~/.dlnet/ui.json`, readable only by you because it holds the MCP server token). In a container: see [install.md](install.md#run-in-a-container-podman--docker); the dashboard and the MCP server run together in the container.

## Journey: from a dataset to a design you can trust

- **New design** checks the form as you type (budget as for `--budget`: `90s`, `10m`, `1h30m`, `400ep`; 1-10 baselines; an unused run name with letters, digits, `.`, `-`, `_`). The budget has four named presets (Quick look 5 m, Balanced 10 m, Thorough 1 h, Reproducible 400 epochs) and a custom field. The target of a CSV says why it was chosen (name or "last column, check it") with sample values; the task (classification / regression) can be changed. A stale answer for a file you left is dropped. **Run** stays disabled while the data is checked or unreadable; a start error stays on the page. The command is under "Show the command"; papers are under Advanced. "Start again with these settings" on a failed run opens this form filled from the run's command (`#/start/new?from=<run>`).
- **A running design** shows a progress bar (rung i of n), the candidates, elapsed time, the time left of a wall-clock budget and the best of the last three rungs, read from the job log. Only that area is redrawn on each poll (every 10 s, slower while nothing changes, stopped when the run ends).
- **Results** and **Jobs** list the work of every DLNet process on the workspace: also a design that an AI client started through the MCP server, with its progress and log. The Jobs page lists the newest 200 jobs and every unfinished one.
- **A failed, lost or cancelled run** shows a card with the reason (last log line), the last 15 log lines, "Log" and "Start again with these settings"; the Runs list shows the reason in one line.
- **A finished run** opens with **Why #1** (from `dlnet_explain`, fetched once): the gap of ranks 2 and 3 to #1 against the noise, whether they are in the same indistinguishable group, parameter / FLOPs order and the verdict. The leaderboard header names the metric and its direction (higher is better), has a FLOPs column, tags `≈ #1` for designs within the noise of rank 1, marks classical and paper rows with a tag and says "single run" when a design was trained once. The ± is the same quantity on every page: the larger of the spread over the runs and the sampling error of the validation set (the tip and the legend say which one it is). "vs top-1" is this row minus #1 on the validation samples both share, with its 95 % interval; "—" means there is nothing to compare. Under the verdict stand all **warnings** of the run (too few epochs, candidates that did not fit the budget, ...). When the best network is below the best simple method by more than the noise, the verdict says that it is worse.
- **Compare**: tick 2-4 designs in a run's leaderboard or in Results > Models and press **Compare (n)**: a dialog (`dlnet_compare`) shows rank, family, validation with noise, test, parameters, FLOPs, epochs, runs and trained weights side by side; ★ marks the best of a row and "≈ best" a gap within the noise. The checkbox does not open the row.
- An empty workspace shows the First run card on Home (checks, data, run; see below); the AI / MCP counters are in Settings.
- **Polish**: column headers of the leaderboard explain Params / FLOPs / Val / Test / "vs top-1" (Holm) in a tooltip that also opens on keyboard focus; Runs and Models show 200 rows and a "Show more" button; a skeleton shows while a page loads; chart colours follow the theme. Pages poll only while something runs (Lab, Jobs and AI & MCP slow down when idle; the navigation badge uses one `/api/state` request, every 5 s while a job runs and every 20 s otherwise). On a phone, tables stack as cards and the navigation fits one row.
- **Check for updates** (Settings > System): the button calls `POST /api/update/check` only when pressed; the server runs `dlnet update --check --json` and shows installed / latest / how DLNet was installed, and when an update exists the command to run (`dlnet update --yes`; `dlnet update` where pip, pipx, uv or a container owns the install: it prints that tool's command). A failed check (no network, no matching release) shows the reason.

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

The dashboard has a top bar: **Home | Projects | Editor | Toolbox | Examples | Results** on the left, and on the right the **Chat** toggle, the **Jobs** indicator (a badge with the running count) and the **Settings** gear (a green dot means the MCP server is running). The tabs under the bar list the pages of the current section. One primary action per screen; the advanced options sit under "More options". Keyboard: `Alt+1`..`Alt+6` open the six sections, `Alt+S` Settings, `Alt+J` the Jobs popover, `Alt+C` the Chat dock, `Esc` closes either.

| Section | Pages (hash) | What it is for |
|---|---|---|
| **Home** | Home `#/home`, More options (the full design form) `#/home/new` | drop data, pick target and budget, press Design; the latest runs |
| **Home** (first run) | `#/home` | on an empty workspace a First run card: checks, data (sample, file or folder of pictures, with what DLNet understood of it), run with the proposed budget (`/api/start*`, code in `dlnet/start_flow.py` and `dlnet/start.py`); `#/home?firstrun=1` shows it again |
| **Projects** | `#/projects`, New `#/projects/new`, Git & Sync `#/projects/git`, Experiments `#/projects/experiments`, Worktrees `#/projects/worktrees`, GitHub `#/projects/github`, Health `#/projects/health`, Files `#/projects/files` | project repositories, git, GitHub, the workspace files |
| **Editor** | `#/editor` | VS Code Server in the page (`dlnet ide`) |
| **Toolbox** | Functions `#/toolbox`, Trials `#/toolbox/trials`, Jobs `#/toolbox/jobs`, Commands `#/toolbox/commands/<command>` | training, sweeps, Google Colab, logs, every CLI command |
| **Examples** | `#/examples`, `#/examples?tab=mine`, results `#/examples?results=<folder>` | the example gallery, your opened examples, Run all, benchmark tables |
| **Results** | Runs `#/results`, Run detail `#/results/run/<name>`, Models `#/results/models`, Model detail `#/results/model/<run>/<package>`, Benchmarks `#/results/benchmarks`, Paper `#/results/paper/<suite or benchmark>` (table as LaTeX or CSV, figure, what is open before the claim) | what DLNet designed |
| **Settings** | General `#/settings`, AI & MCP `#/settings/ai`, System `#/settings/system`, Workspace `#/settings/workspace` | theme, workspace, agents and the MCP server, this computer |

The **Editor** page embeds an optional local VS Code Server (`dlnet ide`, loopback only, exact `frame-src` CSP, token kept in the workspace). `code-server` has its own login page: the Editor page shows the password it asks for (hidden until you press **Show**, or **Copy** it); it is never part of a URL, a log or the output of a command, `dlnet ide url` only names the file that holds it (`jobs/ide.token`). The **Chat dock** opens on the right of every page; it says how to start `dlnet chat` in a terminal for the open workspace (the conversation itself is there) and links to the AI clients page. The **Jobs popover** lists the running jobs first, then the latest ones, and links to the full list.

Hashes of every earlier layout redirect to the pages above, so old links keep working: the five sections of v2.2-v2.8 (`#/start`, `#/start/new`, `#/start/workspace`, `#/designs`, `#/designs/run/<name>`, `#/designs/models`, `#/designs/model/...`, `#/lab`, `#/lab/jobs`, `#/lab/commands`, `#/files`, `#/connect`, `#/connect/system`) and the nine-page layout before (`#/overview`, `#/runs`, `#/run/<name>`, `#/models`, `#/model/...`, `#/jobs`, `#/commands`, `#/ai`, `#/system`, `#/new`, `#/workspace`). A hash that matches no page shows a "not found" page with links to Home, Results and Toolbox.

### Home and Settings

1. **Home** (replaces the old Overview): a drop zone (or "Choose data..."), the target column of a CSV (guessed, you can change it), the budget presets and **Design**; "More options" opens the full form below. Examples are a placeholder card until the Examples page exists; "Continue" lists the latest runs. The older Overview, kept here for reference, showed six KPI cards, each with a status pill (text plus an icon, never colour alone): runs, designed networks, running jobs, failed jobs, the MCP server and the active AI clients; the active jobs, the latest results, the three AI clients and their most recent tool calls. It refreshes itself every few seconds. Empty areas say what to do next (New design, Add data, Connect an AI).
2. **New design**: choose the input (or import from the machine) and the ground truth (a hyperspectral image needs a `.mat` label file; when the cube comes without labels, DLNet tries the label file of the same name, for example `PaviaU_gt.mat` for `PaviaU.mat`, and reads the data again whenever you choose another; super-resolution needs no labels: set `--plugin` to `hsi_sr` in the advanced options), the output name (set automatically if left empty), the budget, the number of baselines, and the papers to compare. The **Advanced options** section has every remaining option of `dlnet design`, read from the CLI; whichever option you set, the dashboard runs the CLI command with exactly that option. The estimate gets the same options, and names those it cannot take into account (for example `--evolve`). **Estimate first** runs `dlnet plan` (below).
3. **Workspace**: the current folder, the recent ones, a folder picker and "create a workspace". Opening another workspace stops the jobs the dashboard and its MCP server started in the old one (the page lists the unfinished ones and asks first) and the editor started there; a running MCP server starts again on the new workspace with the same port and token.

### Results

4. **Runs**: every folder in `runs/` with top-1, val (± deviation), test, time and status; there is a search box. Open one to see details, also while the run is starting (breadcrumb: Results › name; the verdict banner and the ranking come first, then the tabs Diagram, Curves, Confusion, Report and Code of the top-1; Confusion is there for classification only; Curves and Confusion say they are not stored in a design package yet and link to Trials):
   - the Top-K table, the best classical baseline and each paper (last column: Δ test against top-1 together with the Holm-corrected p-value);
   - the block diagram of top-1, the main files, download the whole run as a `.zip`;
   - the command that was run, the LaTeX table, the log;
   - **Open folder** (in the machine's file manager), **Stop** while it is still running, **Move to trash** (moves to `runs/_trash/`, nothing is deleted).
5. **Models**: every network proposed by the runs (one row per Top-K package) with a thumbnail diagram, network family, number of parameters, FLOPs, val, test; search, filter by run, sort. Open a network (breadcrumb: Designs › Runs › run › network):
   - the block diagram, the architecture as a zoo spec, the package files, and `report.md`, `model.py` (pure PyTorch), `config.yaml`, `train.py`, `predict.py` viewable right on the page;
   - **Full training…** and **Predict…**: choose data in the workspace (or import from the machine) and run `dlnet_train` / `dlnet_predict` as a job;
   - **Pure PyTorch** (`dlnet standalone`), download `.zip`, open folder.

### Toolbox

5a. **Functions** (`#/toolbox`, `#/toolbox?fn=plot.roc_curve`): a browser of the domain functions (`dlnet.toolbox`, domain `hsi`), the neural blocks of the module zoo (domain `nn`, shown as `nn.<op>`, generated from the zoo registry: about 260 entries, a search opens every domain that has a match) and the plot functions (`dlnet.toolbox.plot`, domain `plot`, shown as `plot.<name>`). A keyboard-reachable tree by domain (Up/Down move, Right/Left open and close a domain, Enter picks), a search box (names, summaries, docstrings, examples, citations) and a detail pane with the summary, signature, citation, docstring and example. **Copy as code** puts the example on the clipboard; an `nn` block also shows its kinds, the licence of its source, the cross-check status, the size of a small instance and its parameters with **Copy the vendor command** (`dlnet vendor add nn.<op>`) and **Copy the vendored code**, or says why it cannot be copied into a project; for a plot it is a runnable snippet with its sample data. A plot also has a live preview: the real plot function draws its sample data, the server sanitises the SVG (no script, style, foreign content, event handler or external reference) and the page parses it as XML and inserts the nodes, never as HTML; colours follow the light/dark theme. Read-only routes: `GET /api/toolbox` (`?domain=`, `?q=`), `/api/toolbox/fn?name=`, `/api/toolbox/preview?name=`, `/api/toolbox/run_plot?run=&name=`. The Results tabs reuse the same plot functions: **Ranking** (`ranking_bars` from the leaderboard) and **Confusion** (`confusion_matrix`, drawn when the run folder holds a `confusion.json` with `y_true`, `y_pred` and optional `labels`; otherwise the old hint).

6. **Trials** (`#/toolbox/trials`): every real training of the designed networks (each one is a folder `trials/<id>/`, also readable with `dlnet trials` and the MCP tool `dlnet_trials`...). The list is filterable by status and updates live; the detail of one training has loss / validation curves per epoch, a table of the hyperparameters used compared with the designed ones that were found, the analysis report, and the buttons **Stop, Resume** (from a checkpoint), **Clone, Use weights** (copied into the package for prediction), **Delete**. **New training…** picks the network, data, target column and epochs / seed / lr / wd / batch / device / numeric precision; tick two or more runs and then **Compare** to overlay the curves and place the hyperparameters side by side. A training or a sweep on Colab first shows which files are uploaded to Google and the estimated compute units, and starts only after **Upload and start**. The same page holds the **Google Colab** card (login, compute units, sessions, thresholds) and the **Sweeps** card (hyperparameter grids over local and Colab backends).
7. **Jobs and logs**: every job of the workspace, including jobs started by AI through the MCP server or by another DLNet process, labeled with the source (dashboard, AI client, other process). Filter by running / failed / source. The log of a running job scrolls live (scroll up to stop following), download the log, see the command, **Stop** the job. A job started by AI is stopped through the very MCP server that ran it; a job from another process must be stopped in that process. A screen reader is told when the selected job changes state (a polite live region), not on every log line.
8. **Commands**: every CLI command (`design`, `plan`, `paper`, `notebook`, `standalone`, `latex`, `unfold`, `gan`, `selfcheck`, `zoo`) as a form with each option, **taken directly from the CLI's argument parser** (`dlnet/cli_schema.py`): add an option to the CLI and the form has it immediately, with no interface change (`tests/test_dashboard.py` checks this for every command). A command runs only if it is valid according to the CLI's own parser; it runs as a job in the workspace and opens the log page. Three commands have no form: `ui` (the dashboard itself), `serve` (managed by Settings > AI & MCP), `run-script` (runs any Python file; training and prediction are on the Models page).

### Examples

**Built-in** lists the packaged examples (`dlnet example list`) grouped by field; a card shows the title, the task, the data and the CPU run time, with **Open** and **Details** (the README). **Open** asks for a folder outside DLNet and the dashboard workspace, a project name, whether to `git init` (branch `dev`), and GitHub: none, create a repository named after the folder, or link `owner/name`. The dialog names the visibility in a sentence (public is the default, private on request); nothing is pushed. The folder must be an absolute path (or start with `~`) and the name only letters, digits, `.`, `_` and `-`; the server refuses anything else with `E-ARGS-INVALID`. A collapsed block, **Prefer Jupyter Lab? Copy the command line**, shows the same open as one `dlnet example open <id> --to <folder> ... --jupyter` line to copy into a terminal: it is only text, the dashboard never starts Jupyter (no route or job for it; `pip install jupyterlab` is needed on your side). Opening calls the same flow as `dlnet example open`, then offers **Open in Editor** (`#/editor?folder=<folder>`; the Editor page opens that folder in VS Code Server).

**My examples** lists the folders opened here (kept in `<workspace>/examples/opened.json`, paths only) and the examples registered in the workspace. **Run** executes `python example.py` in the folder as a job; **Run all** runs every folder in one job (`dlnet.example_runall`). The page follows the job log by byte offset (the same `/api/job/log` as Toolbox > Jobs) and links to it. **Results** renders `results.json`: metric, seeds, designed mean ± deviation, and one row per baseline (mean, difference, Holm-corrected p, verdict), plus the checks against `expected.json`. Only folders in My examples can be run or read through the API.

### Projects

Projects are ordinary git repositories on this machine, registered in `~/.dlnet/projects.json` (`dlnet project open` / **Open folder**, or the wizard). The pages work on the *current project* (`?p=<path>`, else the last one used) and call `/api/projects/*`, which only serve registered projects. The same safety rules as the CLI apply (`dlnet/gitops`): there is **no force push and no delete of a remote repository or branch** in the dashboard; a push that is behind is refused; the first push is blocked by the project check unless a reason is given; reverting changes, dropping a stash and deleting a (merged) branch ask for confirmation; removing a worktree with changes needs its name typed; creating a GitHub repository and making one public or private need the visibility typed back, and the dialog names it. A project that is not a git repository yet shows what each page would contain and the commands that start version control.

- **Projects** (`#/projects`): name, path, branch, changed files, GitHub link, sync state (up to date, commits to push, behind, diverged); **New project** and **Open folder**.
- **New project** (`#/projects/new`): name and parent folder, empty or template, git init (first commit on `main`, work on `dev`), agent memory (`AGENTS.md`, `.agents/`), Git LFS patterns, GitHub none / public / private. The template **Thesis project: hyperspectral super-resolution** asks for your scene, the name of its array and the scale, and creates the same project as `dlnet project new --template hsi-sr` ([user-guide.md](user-guide.md#start-a-thesis-project-hyperspectral-super-resolution---template-hsi-sr)). If GitHub fails the local project is kept and the error is shown.
- **Git & Sync** (`#/projects/git`): the commit graph (lanes, merges, tags, HEAD, a dashed row for uncommitted changes; click a commit for its files and diff), changes with checkboxes (**Commit**, **Commit and push**, **Push (n)**, **Pull**), branch switcher (uncommitted work is stashed on request), the live diff of a file with **Revert hunk** / **Revert file**, conflict choices per hunk while a merge is open (one side as a whole for a binary file or a file one side deleted; **Commit** takes the ticked files only), versions (tags; going back makes a new commit) and stash.
- **Experiments**: the table of the project's experiments (state, agent, runs, best metric with the number of seeds, the provisional verdict in the words of `dlnet exp status`, MLflow link when configured) and its buttons. **Validate** runs the merge gate as a job (the project's tests run inside: the page shows the log, **Cancel the job** stops it) and then lists every step with its reason and fix. **Merge** is enabled only after a passing validation of this very commit and this very main; its dialog shows the merge commit message and, for a tie or a result below the best on main, which accept is needed and why (never pre-ticked, the reason is required). **Update from main** lists conflicts with their files and says what to do (nothing is resolved for you). **Close** needs a reason and says what happens to the runs (`runs/archive/<ID>`), the branch (`dlnet/archive/<ID>`) and the log row. Requests of agents that were refused `merge` or `close` wait above the table with **Allow** / **Deny**.
- **Worktrees**, **GitHub** (issues, pull requests and releases are read-only; needs your own `gh` sign-in) and **Health** (`dlnet project check`: secrets, large files, misplaced data, LFS hints, `.gitignore` gaps).

9. **Files**: the workspace file tree, drag and drop to upload (data into `data/`, `.yaml` into `papers/`), or **Import from this computer…**: browse any folder on the machine and copy files into the workspace (large data does not need to go through the browser). Click a file to see what DLNet recognizes it as (image, hyperspectral image, table...), its size, the number of classes; text files show their content. An empty workspace offers the import button.

### Settings

10. **AI & MCP** (below): the registration commands, the MCP server, the AI clients, sessions and recent tool calls.
11. **System**: DLNet and PyTorch versions, device (CPU / CUDA / MPS), number of threads, the catalog of 221 zoo modules with search and filtering by input kind, and the **Self-check** button (`dlnet selfcheck`).

The DLNet skills (`dlnet skills`, the MCP tool `dlnet_skills`) have no page of their own: the AI agent reads them through MCP, and the Chat of v2.7.0 puts the skills that fit a message in front of the agent's turn (`dlnet.skills.context_for`). `dlnet skills install claude|codex|agy` copies them where those clients look.

### Keyboard, screen readers, small screens

- A **Skip to content** link is the first stop of the Tab key. On every change of page, focus moves to the main area and the page title is announced; the browser tab title follows the page.
- Table rows are real links (the first cell), so Tab / Enter / middle-click work; a click anywhere on the row also opens it. Dialogs are `role="dialog"`: focus moves in, Tab stays inside, Esc closes, and focus returns to the button that opened it.
- Status is always text **and** an icon (✓ done, ↻ running, ✕ failed, ○ stopped...), never only a colour.
- Problems are explained, not dumped: an expired session token shows a banner with **Reload** (the server was restarted), a stopped server shows a banner with **Retry**, and a server error shows a short message with a **Technical details** disclosure. Every empty list says what to do next.
- Under 640px wide, tables collapse to stacked cards (each value carries its column name), the navigation scrolls sideways, and the header keeps the **New design** button.

## AI & MCP page (Settings > AI & MCP): registering DLNet and managing the MCP server and clients

**Register DLNet in an agent toolbox.** The top card lists the exact commands, each with a Copy button; paste one into the agent's MCP configuration:

| Way | Command | Note |
|---|---|---|
| Stdio through npx | `npx -y @winxkin/dlnet` | launcher package `@winxkin/dlnet` on npm; if npx cannot start it use the next line |
| Stdio through the CLI | `dlnet mcp --stdio` | the agent starts DLNet itself and talks over stdin/stdout; needs `dlnet` on its PATH |
| HTTP | the server URL plus `Authorization: Bearer <token>` | the token is hidden on screen until you press Show; Copy always copies the real one |
| Podman | `podman run --rm --init -p 127.0.0.1:8781:8781 --userns=keep-id:uid=1000,gid=1000 -v ./work:/workspace:Z -e DLNET_TOKEN=<token> dlnet serve --host 0.0.0.0 --workspace /workspace` | only the MCP server, in a container |

The stdio entries are the transport of the native stdio feature and the npm launcher; the dashboard only shows the commands.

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
| Claude Code | `$CLAUDE_CONFIG_DIR/.claude.json` (default `~/.claude.json`; user scope) | `mcpServers.dlnet = {type: "http", url, headers}` |
| Codex CLI | `$CODEX_HOME/config.toml` (default `~/.codex`) | `[mcp_servers.dlnet]` with `url` and `http_headers` |
| Antigravity | `~/.gemini/config/mcp_config.json` (older versions: `~/.gemini/antigravity/mcp_config.json`) | `mcpServers.dlnet = {serverUrl, headers}` |

A client is recognized by the `clientInfo` it sends when it connects, or by its User-Agent. **Honesty about verification**: Codex's keys come from the Codex source code (`codex-rs/config/src/mcp_types.rs`), the Antigravity path comes from the Antigravity documentation; writing and removing the configuration is tested with fake files, but has not been run with these three programs themselves.

In a container, the client's configuration lives on the host machine so the dashboard cannot write it: the card shows a command to copy and run on the host, and the state comes from the server's activity.

## Chat sessions

Chats with Claude Code, Codex or agy (v2.7.0) are plain files under `<workspace>/chats/<id>/` (`meta.json`, `messages.jsonl`, `events.jsonl`, `attachments/`), the same ones `dlnet chat` writes in a terminal, so a chat started in either place continues in the other. A running message appends its events (`text`, `tool_call`, `tool_result`, `usage`, `error`, `done`) to `events.jsonl`; a page reads them by byte offset, the same way it follows a job log, and shows the tool calls of the agent as cards. The permission of a chat defaults to `ask` (read-only DLNet tools): see [user-guide.md](user-guide.md#chat-with-an-agent-dlnet-chat). `chats/` is write-protected and every `meta.json` private for the agent's own DLNet tools, like `jobs/dashboard.json`.
## Chat: models, usage limits and handoff

The chat session of v2.7.0 (an agent that calls DLNet's MCP tools) is built from separate packages; this part is the library under the model picker, the usage panel and **Continue in...** (`dlnet/chat/models.py`, `usage.py`, `handoff.py`). The HTTP routes and the page use these functions.

- **Model list** (`ModelPool.get_models(refresh=False)`): per provider the first source that answers wins: the provider API when `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` is set (`live`), the agent CLI (`codex debug models`, `agy models`; Claude Code has no model-list command) (`cli`), `<chat config>/models.json` such as `{"claude": ["id", {"id": "x", "label": "X"}]}` (`config`), then a built-in list (`offline`). Each entry has `id`, `label`, `provider`, `tier`, `best_for`, `source`, `context_window`, `efforts`; `providers.<name>` says which source was used, how many models and a `note` with why a better source was skipped (for example `agy models failed: Error: Please sign in...`). The answer is cached for 300 s; a cached answer has `cached: true` and `age_seconds`; `refresh=True` asks again.
- **Usage limits** (`UsageTracker.snapshot(refresh=False)`): Codex through `codex app-server` (`account/rateLimits/read`), agy through `agy usage --json`, Claude from the `rate_limit_event` of its own stream and from a session-only `--settings` statusLine command that writes `<chat config>/status/usage_claude.json` (`claude_statusline_settings`; `~/.claude/settings.json` is never read or written). Each window has `label` (5-hour, 7-day), `used_percent`, `resets_at`. A value the agent does not report is `null` and shown as unknown, never 0%; Claude's numbers exist only after a turn ran in DLNet. Results are cached 30 s (Claude is read from its file every time).
- **Tokens of a session** (`turn_tokens`, `accumulate_tokens`): input, cache read/write and output tokens of a turn from the stream, the context tokens of the latest request and `context_percent` of the model's context window (`null` when the window is unknown).
- **Continue on another provider or model** (`handoff.fork_session`): the new session starts with the handoff as its first prompt: workspace, run names, the latest leaderboard (task, metric, top models, whether it beats the reference), summary, pinned files, goal and the last 6 turns. **Compact** (`handoff.compact_session`) stores a summary (written by a model call when one is given, composed from the goal and the last turns otherwise) and a divider; messages before it leave the handoff. `handoff.session_from_store(meta, messages, extras)` maps the chat store's `meta.json` and `messages.jsonl` records to the session shape these functions take (the store keeps no goal or summary: the first user message stands in for the goal unless `extras` gives one).

## Light/dark theme

- The theme button in the top corner cycles between *Auto* (follows the operating system), *Light* and *Dark*. The choice is remembered.
- Colors are declared only as CSS variables, and a test checks that both modes define every variable.
- The interface is English only. Its strings live in one table, `dlnet/ui/i18n/en.json`; `tests/test_ui.py` checks, across every module under `dlnet/ui/js/`, that every key the code uses exists, that every key is used, and that no string is empty. When you add new text to the interface, add a key to `en.json`.

## How the page is built

Plain ES modules, **no build step** and no network access beyond this machine: `dlnet/ui/index.html` loads `js/main.js`, which imports `router.js` (hash routing, redirects, focus and title), `api.js` (every request; failures become friendly errors), `components.js` (modal, tables, empty states, breadcrumbs), `core.js` (state, string table, DOM helper `h()`, `put()`, formatters) and one file per page under `js/pages/`. Data is put on the page with `textContent` only, never as HTML. The files are listed in `pyproject.toml` (`package-data`), and a test fails if one is missing.

## How the page is built

Plain ES modules, **no build step** and no network access beyond this machine: `dlnet/ui/index.html` loads `js/main.js`, which imports `router.js` (hash routing, redirects, focus and title), `api.js` (every request; failures become friendly errors), `components.js` (modal, tables, empty states, breadcrumbs), `core.js` (state, string table, DOM helper `h()`, `put()`, formatters) and one file per page under `js/pages/`. Data is put on the page with `textContent` only, never as HTML. The files are listed in `pyproject.toml` (`package-data`), and a test fails if one is missing.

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
