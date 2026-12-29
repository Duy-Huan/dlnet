# DLNet MCP server (`dlnet serve`)

DLNet can run as an **MCP service over HTTP**: you tell an AI (Claude Code, Codex CLI, Google Antigravity, or any MCP client) to use DLNet to analyze data, generate deep learning networks, train, evaluate, predict and read results. The server runs on the machine that has the data / GPU; the client is on the same machine or another one.

Two transports, one protocol, the same tools, workspace sandbox and background jobs: **stdio** (`dlnet mcp --stdio`: the AI client starts DLNet itself, no port, no token; section 2) and **Streamable HTTP** (`dlnet serve`: one server for many clients, local or remote). It uses only the Python standard library; no MCP SDK needs to be installed.

## 1. Running the server

```bash
# on your own machine (only this machine can reach it, no token needed)
python -m dlnet serve --workspace ~/dlnet-workspace

# to allow other machines in: a token is required
export DLNET_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m dlnet serve --host 0.0.0.0 --port 8781 --workspace /data/dlnet-workspace
```

The server prints the MCP address (`http://<host>:8781/mcp`) and a sample connect command. `dlnet mcp` without `--stdio` or an action (`register`, `unregister`, `list`) is another name for `dlnet serve`.

| Option | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8781` | listening address. A non-loopback address **requires** a token, otherwise the server refuses to start |
| `--workspace` | `$DLNET_WORKSPACE`, else `dlnet-workspace` | working directory: `data/` (data, paper cards), `runs/` (results), `jobs/` (state and logs) |
| `--token`, `--token-file`, `DLNET_TOKEN`, `--generate-token` | none | the bearer token clients must send |
| `--max-jobs` | 1 | number of jobs running at once (others are queued). Raise it when the machine has several GPUs / CPUs |
| `--max-budget` | `12h` | the largest time budget a single `design` may request |
| `--wait` | 45 | seconds a tool waits for a job before returning a `job_id` (see section 4) |
| `--allow-fetch` | off | enable the `dlnet_fetch` tool (downloads a public https URL into `data/`) |
| `--no-sandbox` | off | accept paths outside the workspace (only when every client is trusted) |
| `--allow-origin`, `--allow-host`, `--public-url` | | clients running in a browser; server behind a reverse proxy |
| `--certfile`, `--keyfile` | | serve https directly (or put a reverse proxy with TLS in front) |
| `--max-upload-gb` | 8 | limit for a single file upload |

## 2. Connecting a client

### 2.1 stdio: no port, no token

`dlnet mcp --stdio [--workspace DIR]` serves MCP on stdin / stdout: one JSON-RPC message per line, UTF-8, the client starts the process and closes its stdin to stop it. The workspace is `--workspace`, else the environment variable `DLNET_WORKSPACE`, else `dlnet-workspace` in the working directory. The options of section 1 that make sense without a network (`--max-jobs`, `--max-budget`, `--wait`, `--allow-fetch`, `--no-sandbox`) apply; `--host`, `--port`, `--token` and the TLS options do not. Nothing but protocol messages is written to stdout (a stray print, a library or a training job writes to stderr instead), so the log is on stderr. Progress notifications and cancellation work as over HTTP; a call that outlives the client's pipe is cancelled (a background job it started keeps running and keeps its result in the workspace). SIGTERM stops the server like Ctrl-C on every transport: it stops the jobs it started and exits 0 (`[mcp] stopping` on stderr).

Register it with one command, or by hand:

```bash
dlnet mcp register claude --workspace ~/dlnet-workspace      # also: codex, antigravity, cursor, vscode, gemini, claude-desktop
dlnet mcp list                                               # which clients have a DLNet entry
dlnet mcp unregister claude

claude mcp add dlnet -- dlnet mcp --stdio                    # Claude Code, by hand
codex mcp add dlnet -- dlnet mcp --stdio                     # Codex CLI, by hand
podman run -i --rm -v dlnet-ws:/workspace:Z ghcr.io/duy-huan/dlnet mcp --stdio --workspace /workspace   # in the container
```

`register` writes the user-level file of the client (a copy of the file is kept as `<file>.dlnet-backup`; nothing else in it changes) with the full path of the `dlnet` program (clients often have a short `PATH`) and an absolute workspace (`--workspace`, else `DLNET_WORKSPACE`, else `~/dlnet-workspace`). Add `--url http://host:8781/mcp` (and `--token` / `DLNET_TOKEN`) to register a running `dlnet serve` instead. Restart the client afterwards.

| Client | File | Entry |
|---|---|---|
| Claude Code | `$CLAUDE_CONFIG_DIR/.claude.json` (default `~/.claude.json`) | `mcpServers.dlnet = {"type": "stdio", "command": ..., "args": [...]}` |
| Codex CLI | `$CODEX_HOME/config.toml` (`~/.codex`) | `[mcp_servers.dlnet]` `command`, `args` |
| Google Antigravity | `~/.gemini/config/mcp_config.json` | `mcpServers.dlnet = {"command", "args"}` |
| Cursor | `~/.cursor/mcp.json` | `mcpServers.dlnet = {"command", "args"}` |
| VS Code | `<user config>/Code/User/mcp.json` | `servers.dlnet = {"type": "stdio", "command", "args"}` |
| Gemini CLI | `~/.gemini/settings.json` | `mcpServers.dlnet = {"command", "args"}` (remote: `httpUrl`) |
| Claude Desktop | `claude_desktop_config.json` | `mcpServers.dlnet = {"command", "args"}` (stdio only) |

JSON files must be plain JSON (VS Code's `mcp.json` may not contain comments when DLNet edits it); a file that does not parse is reported and left alone, and the Codex `config.toml` is read with a TOML parser and only written when the result parses. The dashboard's AI page uses the same code for its Connect buttons (HTTP entries). Level of verification: the file formats follow each client's documentation and are tested against files in a temporary home; none was run with the real client.

### 2.2 Streamable HTTP

Since v2.10.0 the server listens on `127.0.0.1:8781` (the dashboard on 8780); 8765 and 8766 are no longer used because LeafGit holds 8765. A busy port is reported with the program that holds it, and DLNet never picks another port itself: give `--port`. A saved MCP port of 8765 becomes 8781 with one notice line, and `dlnet mcp register <client>` rewrites only the `dlnet` entry of an HTTP client configuration that points to `127.0.0.1:8765` (the token is kept); other entries stay as they are.

The easiest way: open the **AI** page of the dashboard (`dlnet ui`) and click **Connect** on the client's card; DLNet writes the `dlnet` entry into that client's configuration (with a backup) and shows the connection state. To do it by hand, follow the sections below. Antigravity 2.0: `~/.gemini/config/mcp_config.json`, entry `mcpServers.dlnet = {"serverUrl": ..., "headers": {"Authorization": "Bearer ..."}}` (older versions: `~/.gemini/antigravity/mcp_config.json`).

Replace the URL and token with your own. For a loopback-only server without a token, drop the header part.

**Claude Code**

```bash
claude mcp add --transport http dlnet http://127.0.0.1:8781/mcp --header "Authorization: Bearer $DLNET_TOKEN"
```

or `.mcp.json` at the project root (environment variables are substituted when read):

```json
{"mcpServers": {"dlnet": {"type": "http", "url": "http://127.0.0.1:8781/mcp",
                          "headers": {"Authorization": "Bearer ${DLNET_TOKEN}"}}}}
```

**Codex CLI**

```bash
codex mcp add dlnet --url http://127.0.0.1:8781/mcp --bearer-token-env-var DLNET_TOKEN
```

or `~/.codex/config.toml`:

```toml
[mcp_servers.dlnet]
url = "http://127.0.0.1:8781/mcp"
bearer_token_env_var = "DLNET_TOKEN"
```

**Google Antigravity** (Agent panel → MCP Servers → Manage MCP Servers → View raw config, the file `mcp_config.json`):

```json
{"mcpServers": {"dlnet": {"serverUrl": "http://127.0.0.1:8781/mcp",
                          "headers": {"Authorization": "Bearer <token>"}}}}
```

**npm launcher (`npx -y @winxkin/dlnet`)**: stdio transport, no separate HTTP server needed. The npm package `@winxkin/dlnet` (folder `packaging/npm`) is only a small Node launcher: it uses `dlnet` from PATH (`dlnet mcp --stdio`); if that is missing, Podman (or Docker) runs the image `ghcr.io/duy-huan/dlnet:<version>`; if neither exists it prints an error with install links. Needs Node 18+. Options: `--workspace DIR` (default `$DLNET_WORKSPACE` or the current folder), `--image`, `--engine podman|docker`, and `--url URL --token T` to bridge stdio to a running HTTP server (for example the server of `dlnet ui`). The command `dlnet mcp --stdio` is provided by the stdio feature of DLNet. Update the launcher with `dlnet update --via npm` (runs `npm i -g @winxkin/dlnet@latest`; `npx -y` already fetches the latest). `dlnet uninstall` removes the `dlnet` entries this page's clients hold; an `npx @winxkin/dlnet` entry you named differently is reported, not removed.

```bash
claude mcp add dlnet -- npx -y @winxkin/dlnet
claude mcp add dlnet -- npx -y @winxkin/dlnet --workspace ~/dlnet-workspace
codex mcp add dlnet -- npx -y @winxkin/dlnet
```

Cursor (`~/.cursor/mcp.json`) and clients that use `mcpServers`:

```json
{"mcpServers": {"dlnet": {"command": "npx", "args": ["-y", "@winxkin/dlnet"]}}}
```

VS Code (`.vscode/mcp.json`, the key is `servers`):

```json
{"servers": {"dlnet": {"type": "stdio", "command": "npx", "args": ["-y", "@winxkin/dlnet"]}}}
```

Bridge to an HTTP server that is already running (for clients that only support stdio): `{"command": "npx", "args": ["-y", "@winxkin/dlnet", "--url", "http://127.0.0.1:8781/mcp", "--token", "<token>"]}`. When registered with Podman, the workspace is mounted at `/workspace` in the container; the first run pulls the image, so it can be slow.

**Other clients**: any client that supports the "Streamable HTTP" transport works; the endpoint is `/mcp`, authenticated with the header `Authorization: Bearer <token>`.

Level of verification (honest): the server is tested with the **official MCP Python SDK** as the client for both protocol generations (CI job `mcp-sdk`, `scripts/verify_mcp.py`). The Claude Code syntax comes from Claude Code's documentation, the Codex configuration keys come from the Codex source (`codex-rs/config/src/mcp_types.rs`, `codex-rs/cli/src/mcp_cmd.rs`). The Antigravity configuration is written in its known format, has **not** been checked against official documentation and has not been run with a real Antigravity.

## 3. Tools

Every path is **relative to the workspace** (`data/iris.csv`, `runs/exp1/top1_cnn`). Paths that escape it (`..`, absolute, symlink) are rejected.

| Tool | What it does |
|---|---|
| `dlnet_info` | version, device (GPU / CPU), workspace layout, limits, the order in which to use the tools |
| `dlnet_files`, `dlnet_read_file`, `dlnet_write_file` | list files, read text files (report.md, model.py, logs), write files (CSV, paper cards): ≤ 5 MB per call, a bigger file in pieces with `offset` / `append` (section 5). `dlnet_read_file` streams the file, so a large log or CSV is fine |
| `dlnet_fetch` | download a public https URL into `data/` (only when `--allow-fetch` is on; internal addresses are rejected) |
| `dlnet_trials`, `dlnet_trial`, `dlnet_trial_curve`, `dlnet_trial_report`, `dlnet_trial_compare`, `dlnet_trial_control` | real training runs (trials): list, detail, curve, report, compare, stop / resume / clone / use weights; see [lab.md](lab.md) |
| `dlnet_env`, `dlnet_colab_usage` | the machine's GPU and PyTorch build; Google Colab compute units, sessions and warnings |
| `dlnet_mlflow` | `status` (is MLflow set, does the server answer; no secrets) and `sync` (record finished trials not yet on the user's MLflow server, safe to repeat); errors `E-MLFLOW-UNREACHABLE`, `E-MLFLOW-AUTH` |
| `dlnet_sweep` | hyperparameter sweep of the Top-K (plan, start, show, rank, cancel, promote), running local + Colab in parallel |
| `dlnet_study` | take a design apart (v2.15.0): ablation with paired statistics (plan, start, show, export, cancel, list) and the motifs of the best stored designs (motifs); trained as ordinary trials with the recipe, split and seeds of the original; a difference inside the noise is "not distinguishable" |
| `dlnet_novelty` | is this network known already (v2.16.0): the nearest designs of the library, paper cards, stored runs and a meta store with two tree edit distances kept apart, op and op-pair overlap, the edit script in words, the ops and op pairs not seen in the checked sources, the sources with sizes and dates, and what was not checked (the literature never is); writes only `novelty/index.json` |
| `dlnet_profile` | load data: plugin, profile, data card |
| `dlnet_candidates` | the seed pool DLNet will search, with the spec of each candidate |
| `dlnet_zoo`, `dlnet_check_spec` | module catalog, **paged** (`offset`, `limit`; `more` / `next_offset` say whether to ask again); static check of an architecture written by the AI (parameter count, shapes, SVG block diagram, left out above 100 kB) |
| `dlnet_design` | run `dlnet design`: search, train, evaluate the Top-K; accepts `extra_specs` (the AI's architectures) and `papers` (paper cards) to compare under the same protocol |
| `dlnet_plan` | (v1.7) estimate a `design` run in advance with the same parameters: candidates per round, seconds per epoch, search time and paper comparison, the classical score to beat, which paper cards will be skipped; does not predict scores |
| `dlnet_job`, `dlnet_jobs`, `dlnet_cancel` | status, log, result of a job (`offset` returns `log_page` from that byte; pass its `next_offset` to follow a long log); list; cancel |
| `dlnet_leaderboard`, `dlnet_package` | the result of one run; the detail of one baseline package |
| `dlnet_compare`, `dlnet_explain` | packages side by side (family, parameters, FLOPs, validation ± noise, test, trained, verdict) and the facts behind one package's rank (gap to its neighbours against the noise, same indistinguishable group or not, cost order, the verdict for rank 1); both read `leaderboard.json`, nothing is estimated again |
| `dlnet_train` | fully train a package (the package's `train.py`), returns the validation and test scores and the parameter count (from the trial's `result.json`, written by `train.py`) |
| `dlnet_predict` | predict on new data with a trained package |
| `dlnet_export` | save the trained network of a package as `model.onnx` (needs `onnx`, `onnxscript`), `model.ts` (TorchScript) or `model.pt2` (`torch.export`), using a few rows of data as the example input; a job |
| `dlnet_paper` | check / build a package from a paper card |
| `dlnet_skills` | the DLNet skills (how to use these tools well): the list with descriptions, triggers and tools, or one skill by `name`; read-only. The same files are the resources `dlnet://skills/<name>` (after the run resources in `resources/list`); install them into a client with `dlnet skills install` |
| `dlnet_toolbox` | the classical domain functions of `dlnet.toolbox` (`list`, `search`, `describe`; optional `domain`): name, summary, paper citation, signature, docstring and example; read-only, it never runs a function |
| `dlnet_experiment` | the experiment cycle of a research project: `list` (table with runs, best metric and seeds, provisional verdict), `status`, `start`, `update` (conflicts listed, never resolved), `commit`, `check` (before a training: the project's tests and `project check`, no verdict; a job), `train` (a job), `validate` (the merge gate; a job, poll with `dlnet_job`), `merge`, `close`. `merge` and `close` change `main`: the tool carries `destructiveHint` and refuses them unless the caller has permission `full` (stdio inside a `dlnet chat` turn); over HTTP the caller has no level, so the refusal (error id `E-CONFIRM`) writes a request the user allows on the Projects page of the dashboard, after which the same call goes through once. Experiment branches are never pushed |
| `dlnet_example` | example notebooks (`list`, `show`, `copy`, `import`, `check`, `run`, `status`, `results`, `register`): inspect built-in and workspace examples, copy one into the workspace, import `.m`/`.mlx`/`.py`/`.ipynb` or pasted text, lint structure and split leakage, execute as a background job, collect `results.json` against `expected.json` ranges, and register checked workspace examples (no `open --jupyter`: an MCP server never starts an interactive Jupyter server; use the CLI) |
| `dlnet_archive`, `dlnet_delete_run` | compress a run or a package into a zip for download; delete a run folder (refused while one of its jobs is running) |

Every tool has an `outputSchema` (the fields clients can rely on) and returns `structuredContent` next to the text.

**Resources.** `resources/list` and `resources/read` serve the files an agent reads most: `dlnet://runs/<run>/leaderboard.md` and, for each package, `dlnet://runs/<run>/<package>/report.md`, `model.py` and `architecture.svg` (text, cut at 200,000 characters; only these file names under `runs/`). The server advertises the `resources` capability.

There are also three sample prompts (`design_baselines`, `propose_architecture`, `compare_with_papers`) that the client shows as ready-made commands.

Errors caused by wrong parameters (missing path, unknown parameter, budget over the limit) are returned as **tool errors** (`isError: true`) with a hint on how to fix them, so the AI can correct itself and call again. An **unexpected** failure inside a tool (a bug) is also a tool error (`isError: true`, text `internal error in the tool (<ExceptionType>: ...)`), and any other failure of the server while answering a request is a JSON-RPC `-32603` error: the client always gets a reply, on stdio and HTTP.

**Limits.** `--max-budget` bounds wall-clock budgets (`10m`, `2h`); epoch budgets (`400ep`, and `epochs` of `dlnet_train`, trials and sweeps) are capped at 5000 epochs, or at the server's own limit when `--max-budget` is given in epochs. A run `name` is reserved while a job holds it: a second `dlnet_design` with the same name is refused, not queued.

**Leaderboard honesty fields.** `dlnet_leaderboard` rows carry `val_mean`, `val_std`, `val_noise`, `noise_source`, `group`, `roles`, `n_runs`, `n_splits`, `test`, `test_std`, and `val_adjusted` (the score behind the order) when the models did not all run on the same splits. A model with a single run has no spread: `val_std` / `test_std` are `null` and `single_run` is `true` (compare / explain write "single run", never "± 0"). Models in the same `group` are not distinguishable within the noise. A finished job whose result could not be read has `ok: false` and a `result_error`.

## 4. Background jobs

`dlnet_design`, `dlnet_plan`, `dlnet_train`, `dlnet_predict`, `dlnet_paper` run as **jobs**: a child process, at most `--max-jobs` at once, the rest queued. A tool waits for the job at most `wait` seconds:

- if the job finishes while waiting: the tool returns the result right away (leaderboard, scores, ...);
- if not: the tool returns `job_id` and `status`; the AI calls `dlnet_job` (which also has `wait`) until it finishes.

This way a 2-hour `design` never exceeds the client's tool-call time limit. Set `wait` below that limit (default 45 seconds). When the client sends a progress token, the server answers with an SSE stream carrying progress notifications (the latest log line) before the result.

Cancelling a call (the client cancels or closes the connection) only stops the **waiting**; the job keeps running and its result stays in the workspace. To stop the job, call `dlnet_cancel`. If the server shuts down midway, running jobs are reported as `lost` at the next start, and a job process that is still running is stopped then. `dlnet_delete_run` also refuses a run that a job of another server on the same workspace still writes to.

## 5. Large files

`dlnet_write_file` writes at most 5 MB per call, but a larger file can be sent in pieces over MCP alone: the first call has `offset` 0, each next call has `offset` = the `next_offset` returned (or `append: true`); a piece out of order is refused, so the file is never silently corrupted (limit 2 GB, only under `data/`). Over plain HTTP, with the same token, it is one request:

```bash
curl -H "Authorization: Bearer $DLNET_TOKEN" -T train.npz http://host:8781/files/data/train.npz        # upload
curl -H "Authorization: Bearer $DLNET_TOKEN" -O http://host:8781/files/runs/exp1/top1_cnn.zip          # download
```

`GET /healthz` (no token needed) returns `{"status": "ok", "version": ...}` for monitoring.

## 6. Security

### Threat model (read this before exposing the server)

**Whoever holds the token can run designs on the machine.** The tools start model searches, training and prediction (`train.py`, `predict.py` and the generated model code) as ordinary processes with the server user's rights; they can use all the CPU/GPU, RAM and disk of the machine, read and write everything inside the workspace, fetch URLs (`dlnet_fetch`, only if started with `--allow-fetch`) and, with `confirm_upload`, send datasets to Google Colab. The checks below make it hard to turn that into arbitrary code execution, but they are checks in one program, not a security boundary, so plan as if the token were close to shell access for that user. Treat it like an SSH key: give it only to clients you trust, never put it on a command line (`--token` prints a warning; use `--token-file` or `DLNET_TOKEN`), and use https (reverse proxy or `--certfile`) on any untrusted network. There is no OAuth and no per-tool permission yet.

**Run the server in a container** (`podman run ...`, see the install guide) when anything other than your own AI client can reach it. The official image runs as the non-root user `dlnet` (uid 1000) and sees only `/workspace` and `/colab`. Without a container, the server runs with all the rights of the user who started it.

### What the checks do

- By default it listens only on `127.0.0.1`. Listening on another address without a token: the server refuses to start.
- The token is compared in constant time; a wrong or missing one returns `401`. After 10 wrong tokens from one address within 60 seconds that address gets `429` with `Retry-After` (even with the right token) until the window passes. Behind a reverse proxy or a published container port all clients can share one address, so the limit then applies to all of them together.
- At most 128 connections are open at once (more get `503`; the listen queue holds 128 too, so a burst of clients is queued, never reset), and a connection that sends nothing for 30 seconds is closed.
- The `Origin` header is checked on every request (against DNS rebinding): an unknown origin returns `403`; when running on loopback, an unknown `Host` header also returns `403`.
- The file API is a **path sandbox**: every path is kept inside the workspace, and the folders DLNet writes itself (`jobs/`, `runs/`, `trials/`, `sweeps/`, `studies/`, `benchmarks/`, `models/`, `chats/`, `novelty/`, `packs/`, `lab/`) and the MLflow settings `mlflow.json` cannot be written through it, so a client cannot plant a `train.py` into a package. Hidden files and folders are closed too, because they hold what runs by itself: `.env` (the torch build of the container), the hooks of `.git` and `.claude`, the registry of the experiments. Open are `.agents/`, `.gitignore`, `.gitattributes` and the worktree of an experiment (`.dlnet/worktrees/E012/...`): its code is written by the agent, and `dlnet_experiment` train and validate run it. The tokens (`jobs/dashboard.json`, `jobs/ide.json`, `jobs/ide.token`, `mlflow.json`, `chats/*/meta.json`) cannot be read: `dlnet_archive` leaves them out, and the tools that return a named file's text (`dlnet_example` `import`, `dlnet_paper`) refuse them. `dlnet_archive` replaces an existing `<folder>.zip` only when DLNet wrote it (its archives carry a zip comment); any other file of that name is refused, also an archive made by 2.19.1 or older: move or remove it first.
- **Running an example under the sandbox.** `dlnet_example(action="run")` under `--sandbox` never executes the client-writable copy in place. The server recognises the shipped example the folder is a byte-for-byte copy of, runs a fresh copy of the packaged files it makes itself in a place no client can write, and puts the results into the example folder when the job ends (a file of the example you edited meanwhile is kept; a result that cannot be written is named in the job's error). A planted importable file (a `.pyc`, a `.so`, a package folder, `conftest.py`) is therefore never on the path of the run, there is no gap between the check and the run, and an unmodified example can be run again after it has produced output. A client-modified example is refused. Without `--sandbox` the example runs in place as before.
- **Package manifest.** `dlnet design` writes `MANIFEST.sha256.json` into every package (SHA-256 of `config.yaml` and every Python file except `tests/`). `dlnet_train`, `dlnet_predict`, trials and sweeps check it first and refuse a package whose code was changed, added to or removed after the export. Packages exported by an older DLNet have no manifest and are refused: run `python -m dlnet.manifest seal <package>` after reading the code, or set `DLNET_ALLOW_UNSEALED=1`.
- `backend: colab` (`dlnet_train`), `backends` with colab (`dlnet_sweep` start) and cloning a Colab trial (`dlnet_trial_control` `clone`) need `confirm_upload: true`; without it nothing is uploaded and the call returns the compute-unit estimate, so the person can agree first. Resuming a Colab trial is refused (a Colab session ends with the trial; clone it instead).
- Paper cards with an `official:` repository are never cloned by DLNet itself. The generated `model.py` clones only with `DLNET_ALLOW_OFFICIAL_CLONE=1`, only from https, only at the full 40-character commit sha, and checks the result. That code then runs in your process.

### What the checks do NOT cover

- The sandbox limits file **paths**, not what a started process does. It is not an operating-system sandbox: no seccomp, no network isolation, no memory or disk limits beyond the job count and `--max-budget`. The scripts of a package run with the server user's full rights, and a package the server itself exported is trusted by the manifest.
- The manifest detects changes; it is not a signature. Anyone who can write the manifest as well as the code (the server's user, a shell on the machine) can re-seal a package.
- The `Origin`/`Host` checks protect a loopback server against web pages, not against other programs on the same machine.
- Training data and weights are read with `numpy` and `torch`; a malicious `.npz`/`.pt` file from an untrusted source is a risk of its own. Use data you trust.

## 7. Protocol

Written to the MCP specification, Streamable HTTP transport, supporting two generations side by side:

| Generation | Version | How it works |
|---|---|---|
| Old (with sessions) | 2025-03-26, 2025-06-18, 2025-11-25 | `initialize` handshake, the server issues an `MCP-Session-Id`; a missing id returns 400, an unknown id returns 404; `DELETE /mcp` ends the session |
| New (sessionless) | 2026-07-28 | no handshake; each request carries the version in `_meta` and the headers `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` (must match the request body, otherwise 400 `HeaderMismatch`); `server/discover` announces version and capabilities; every result has a `resultType` |

An unsupported version returns 400 with `UnsupportedProtocolVersionError` and the list of supported versions. Not done (all optional parts of the specification): resumable SSE streams (`Last-Event-ID`), `subscriptions/listen` (the tool list does not change while the server runs), server-to-client requests (sampling, elicitation), OAuth.

## 8. Monitoring activity: `GET /status`

The server records which clients have connected (name from `clientInfo`, or User-Agent), the open sessions (session ids are not printed) and the 200 most recent tool calls (tool, client, seconds, success or error; parameters are not stored). `GET /status` (needs the token like `/mcp`) returns the same plus the running jobs, and is the source of the AI page in the dashboard. The data lives in memory only and is lost when the server stops. Jobs run by AI are written to the workspace's `jobs/`, so the dashboard (and any server sharing the workspace) sees them and can filter by source.
