# DLNet 2.19.1 Bug Hunt Report: `a4-ui` (Dashboard, chat and IDE)

- Commit audited: `92a8715` (`origin/dev`, v2.19.1)
- Scope: `dlnet/ui_*.py`, `dlnet/ui/` (JavaScript, CSS, `en.json`), `dlnet/chat/`, `dlnet/ide.py`, `dlnet/start.py`, `dlnet/start_flow.py`, `dlnet/cli_schema.py`
- Failing test suite: `qa/reports/2.19.1/hunt/test_a4-ui.py` (removed after the fixes; its cases are now in `tests/test_regression.py`)
- Pytest run (`python -m pytest -v --tb=no qa/reports/2.19.1/hunt/test_a4-ui.py` inside `localhost/dlnet-dev`):
  `======================== 18 failed, 1 warning in 7.24s =========================`
- Findings: 0 critical, 9 high, 7 medium, 2 low (18 total)

---

## a4-ui-01: Examples Open dialog "Browse" button destroys the open modal and permanently hijacks Tab across the dashboard
Severity: high
Affected: `dlnet/ui/js/pages/examples.js` (`openDialog`), line 84; `dlnet/ui/js/components.js` (`dialog`), lines 101-127
Impact: Clicking "Browse" to pick a destination folder inside the "Open example" dialog destroys the Open Example form so the user can never complete opening the example. Worse, the destroyed dialog's capture-phase `keydown` listener is never removed; because its detached box has zero visible focusables, every subsequent `Tab` keypress anywhere in the dashboard is swallowed (`preventDefault()`), permanently breaking keyboard navigation until a full page reload.
Reproduction:
Start `dlnet ui`, navigate to `#/examples` in `docker.io/chromedp/headless-shell`, click "Open" on any example card, click "Browse" inside the modal, then click "Use this folder" (or Cancel), and dispatch a `Tab` `KeyboardEvent` on `document`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_01_examples_browse_does_not_overwrite_open_dialog_or_leak_keydown`.
Actual:
```
Open dialog title: Open Tabular Sample Classification
After clicking Browse, modal title: Pick a folder
After picking folder: modal.hidden = True modal.children = 0 Tab key hijacked after close = True
```
Expected: Picking a folder fills `#ex-dest` and returns focus to the still-open "Open example" dialog, and closing a modal always removes its `keydown` listener so `Tab` navigation works normally afterwards.
Root cause: `#modal` is a single shared DOM container (`index.html:40`). `components.js:dialog()` unconditionally runs `m.replaceChildren(box)` without saving or restoring an already-open dialog, and `close()` unconditionally hides `#modal` and clears its children. Because `openDialog()`'s `close()` is never called when `pickPath()` overwrites `#modal`, `openDialog()`'s `document.addEventListener("keydown", keys, true)` stays registered forever and intercepts `Tab` (`if (!f.length) { e.preventDefault(); box.focus(); return; }`).
Suggested fix: Make `dialog()` maintain a modal stack (pushing the active `{ box, keys, opener, onClose }` entry when a nested modal opens, detaching its `keydown` listener while suspended, and restoring the previous box + listener when the child closes). Also guard `keys` with `if (!box.isConnected) { document.removeEventListener("keydown", keys, true); return; }`.

## a4-ui-02: Dashboard "New Trial" and "New Sweep" on Google Colab omit `confirm_upload: true`, starting nothing while reporting success
Severity: high
Affected: `dlnet/ui/js/pages/lab.js` (`newDialog`), lines 146-151; `dlnet/ui/js/pages/lab_sweeps.js` (`newDialog`), lines 84-92
Impact: When a user logged into Google Colab starts a new trial or a new sweep on Colab from the Training Lab page, the modal closes and displays a success toast ("Trial started" / "Sweep started"), while the server actually starts nothing and creates zero trials or sweeps.
Reproduction:
Call `mcp_tools.Service.call` with the exact payloads sent by `lab.js:146` (`dlnet_train`) and `lab_sweeps.js:86` (`dlnet_sweep`):
```python
svc.call(
    "dlnet_train",
    {
        "package": "runs/r1/top1_mlp",
        "data": "data/x.csv",
        "target": "y",
        "promote": False,
        "backend": "colab",
        "gpu": "T4",
        "wait": 0,
    },
)
svc.call(
    "dlnet_sweep",
    {
        "action": "start",
        "packages": ["runs/r1/top1_mlp"],
        "data": "data/x.csv",
        "target": "y",
        "space": "lr=0.01",
        "mode": "grid",
        "n": 8,
        "seeds": 1,
        "backends": ["colab"],
        "gpu": "T4",
        "hours_each": 0.25,
        "local_slots": 1,
        "promote_best": False,
    },
)
```
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_02_colab_trial_and_sweep_ui_sends_upload_confirmation`.
Actual:
```
lab.js dlnet_train Colab response: {'status': 'confirmation_required', 'started': False, 'uploads': 'data/x.csv', ..., 'message': "backend colab uploads 'data/x.csv' to Google Colab and spends compute units; nothing was started. Ask the person, then call again with confirm_upload=true"}
trials created: []
lab_sweeps.js dlnet_sweep Colab response: {'status': 'confirmation_required', 'started': False, 'uploads': 'data/x.csv', ..., 'message': "backend colab uploads 'data/x.csv' to Google Colab and spends compute units; nothing was started. Ask the person, then call again with confirm_upload=true"}
sweeps created: []
```
Expected: Selecting Colab and confirming upload in the UI starts the Colab trial or sweep (or shows the upload cost estimate and asks for confirmation before re-submitting with `confirm_upload: true`), and never displays a "started" toast when `started === false`.
Root cause: `dlnet/mcp_tools_lab.py` (`tool_train:19`, `tool_sweep:125`) returns HTTP 200 with `{"status": "confirmation_required", "started": False}` unless `confirm_upload is True`. Neither `lab.js` nor `lab_sweeps.js` sends `confirm_upload: true` or checks `r.status === "confirmation_required"`.
Suggested fix: In both `lab.js` and `lab_sweeps.js`, when Colab is selected, either include an explicit upload-consent confirmation step (or checkbox next to `t("colab.privacy")`) and pass `confirm_upload: true`, and handle `r.status === "confirmation_required"` explicitly instead of toasting success.

## a4-ui-03: `dlnet/chat/runner.py` hangs indefinitely and ignores `cancel_turn()` when an agent CLI leaves a grandchild holding stdout/stderr open
Severity: high
Affected: `dlnet/chat/runner.py` (`Turn._kill`, lines 651-658; `Turn._attempt`, lines 702-728)
Impact: If an agent CLI spawns a helper child process (for example a background command or MCP stdio helper) that inherits stdout/stderr and outlives the main CLI process, the chat turn hangs forever even after the main CLI exits (`code 0`). Neither `cancel_turn()` (Ctrl-C / Stop button) nor the turn timeout (`_expire()`) can unblock the turn or terminate the leaked process group, leaving the chat permanently busy (`ChatBusy`) and the child process leaked.
Reproduction:
Run `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_03_chat_cancel_kills_surviving_grandchild_holding_pipes` with a fake `claude` binary that spawns a sleeping child process, prints a `result` event, and exits 0.
Actual:
```
7a main proc poll: 0 grandchild pid: 27 turn finished before cancel: False
7a finished after cancel_turn: False
AssertionError: cancel_turn() left the turn hung and grandchild alive
```
Expected: `cancel_turn()` (and timeout `_expire()`) kills the entire process group `proc.pid` unconditionally so any surviving helper/grandchild is terminated and `turn.wait()` returns promptly, as documented in `runner.py` ("a process group per turn so a cancel stops the helpers too").
Root cause: `Turn._kill()` guards `os.killpg(proc.pid, signal.SIGKILL)` with `if proc is not None and proc.poll() is None:`. Once the leader process has exited (`proc.poll() == 0`), `_kill()` becomes a no-op even though other members of process group `proc.pid` are still running and keeping the pipes open.
Suggested fix: Remove the `and proc.poll() is None` check on POSIX when killing the process group (guarding only `if proc is not None` and suppressing `ProcessLookupError`/`OSError`, and clearing `self._proc = None` under `self._lock` in `finally` after `proc.wait()` so a recycled PID cannot be signalled later). Also kill the process group in `_attempt()`'s `finally` when `_cancel` or `_expired` is set (or after the leader exits if cleanup is desired).

## a4-ui-04: Claude chat `deny_rules()` allows `Grep` to read private secret files and allows `Edit`/`Write` in hidden executable folders
Severity: high
Affected: `dlnet/chat/runner.py` (`deny_rules`, lines 486-494; `_claude_permission`, lines 508-522)
Impact: In `approve_safe` and `accept_edits` permission modes, Claude is granted its built-in `Grep` tool (`--tools Read,Grep,Glob`) without `Grep(...)` deny rules for `Workspace.PRIVATE`, allowing the agent to read secret tokens in `jobs/dashboard.json`, `jobs/ide.token`, `jobs/ide.json`, `mlflow.json`, and `chats/*/meta.json`. In `accept_edits`, `deny_rules()` also omits hidden folders (`.git/**`, `.claude/**`, `.env/**`, `.dlnet/**`) that `Workspace.write_protected()` blocks specifically because they hold executable hooks, settings, and Python environments.
Reproduction:
```python
from dlnet.chat import runner, mcp_wiring

w = mcp_wiring.Wiring(
    "claude",
    args=["--mcp-config", "/tmp/m.json"],
    allowed_tools=["mcp__dlnet__dlnet_info"],
    wired=True,
)
argv = runner.build_commands(
    "claude",
    "hi",
    session_uid="0" * 32,
    model=None,
    permission="accept_edits",
    effort=None,
    native_id="",
    wiring=w,
)[0]
print(argv[argv.index("--tools") + 1])
print(argv[argv.index("--disallowedTools") + 1])
```
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_04_claude_deny_rules_block_grep_on_private_files_and_hidden_writes`.
Actual:
```
tools: Read,Grep,Glob,Edit,Write
disallowedTools: Edit(jobs/**),Write(jobs/**),...,Read(jobs/dashboard.json),Read(jobs/ide.json),Read(jobs/ide.token),Read(mlflow.json),Read(chats/*/meta.json)
has Grep in tools?: True | denies Grep on jobs/ide.token?: False
denies Edit/Write on .git/**?: False | .claude/**?: False
```
Expected: Per `dlnet/chat/permissions.py` lines 34-37 and `doc/user-guide.md` line 562 ("Below `full` the agent's own file tools get the limits the DLNet tools already have"), Claude's built-in tools must not be able to read `Workspace.PRIVATE` files via `Read` OR `Grep`, nor edit/write hidden executable folders protected by `Workspace.write_protected()`.
Root cause: `deny_rules()` only generates `Read({path})` for `permissions.PRIVATE_FILES` (forgetting `Grep({path})`), and only iterates `permissions.PROTECTED_FOLDERS` (`Workspace.WRITE_PROTECTED`), omitting the hidden-folder rules enforced by `Workspace.write_protected()` (`dlnet/service.py:152-157`).
Suggested fix: Add `Grep({path})` alongside `Read({path})` for every entry in `permissions.PRIVATE_FILES`, and add `Edit`/`Write` deny rules for hidden folders (at minimum `.git/**`, `.claude/**`, `.env/**`, `.dlnet/**`, or `.*` except `Workspace.HIDDEN_OPEN` and experiment worktrees).

## a4-ui-05: `dlnet/cli_schema.py` breaks completely on `argparse.BooleanOptionalAction` (`dlnet mlflow --model/--no-model`)
Severity: high
Affected: `dlnet/cli_schema.py` (`_kind`, lines 37-46; `_option`, lines 54-63; `argv`, lines 109-135)
Impact: On the Commands page (`#/toolbox/commands/mlflow`), the `--model / --no-model` option of `dlnet mlflow set` is rendered as a text input labelled `--no-model`. Any value entered fails with `ServiceError: argument --model/--no-model: ignored explicit argument '...'`, while `False` omits the flag completely. Users cannot pass either `--model` or `--no-model` through `cli_schema.argv()` or the dashboard Commands form.
Reproduction:
```python
from dlnet import cli_schema

print(
    next(
        o
        for c in cli_schema.commands()
        if c["name"] == "mlflow"
        for o in c["options"]
        if o["dest"] == "model"
    )
)
cli_schema.argv("mlflow", {"action": "set", "model": True})
```
And in headless Chrome at `#/toolbox/commands/mlflow`, inspect the rendered field for `model`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_05_cli_schema_supports_boolean_optional_action_mlflow_model`.
Actual:
```
schema option: {'dest': 'model', 'flag': '--no-model', 'positional': False, 'kind': 'str', ...}
val=True  -> ERROR: argument --model/--no-model: ignored explicit argument 'True'
val=False -> ['mlflow', 'set']
headless Chrome field: {'label': '--no-model', 'inputType': 'text', 'tag': 'INPUT'}
```
Expected: `dlnet/cli_schema.py` docstring states every CLI option works automatically as a dashboard form and `argv()` produces a valid command line for `dlnet mlflow set --model` and `dlnet mlflow set --no-model`.
Root cause: `_kind()` only checks `isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction))`, missing `argparse.BooleanOptionalAction`. It falls through to `"str"`, `_option()` picks the longest string (`"--no-model"`), and `argv()` skips `False` and formats `True`/strings as `--no-model=<value>`.
Suggested fix: Recognize `argparse.BooleanOptionalAction` in `_kind()` (for example as a tri-state `"bool_opt"` or `"choices": ["true", "false"]` / `neg_flag: "--no-model"` with `flag: "--model"`), render it as a select (default / yes / no) in `forms.js`, and emit `a.option_strings[0]` for `True` and `a.option_strings[1]` for `False` in `cli_schema.argv()`. Also check `_StoreFalseAction` in `argv()` (currently emits `a.option_strings[0]` on `True` instead of `False` if any CLI command adds one).

## a4-ui-06: `forms.js` `parseCommand()` drops every `--flag=value` option on "Start again with these settings" (and `run.js` `optionOf()` drops live ETA)
Severity: high
Affected: `dlnet/ui/js/forms.js` (`parseCommand`), lines 110-123; `dlnet/ui/js/pages/run.js` (`optionOf`), lines 61-64
Impact: Whenever a design run was launched via `POST /api/command` (either from the New Design page with any advanced option set, or from the Commands page), its recorded `argv` uses `--flag=value` syntax. Clicking "Start again with these settings" (`#/home/new?from=<run>`) silently discards EVERY option (`data`, `gt`, `target`, `budget`, `topk`, `seed`, and all advanced options) and resets the form to defaults. Similarly, `run.js:optionOf(run.command, "--budget")` returns `null` for `--budget=5m`, hiding the live ETA on running jobs.
Reproduction:
Create a failed run `r1` with `argv` produced by `cli_schema.argv("design", {"data": "data/normal.csv", "target": "y", "budget": "5m", "topk": 2, "out": "runs/r1", "seed": 42})`, open `#/home/new?from=r1` in `docker.io/chromedp/headless-shell`, and inspect the loaded form fields and command preview.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_06_forms_parse_command_and_run_option_of_handle_flag_equals_value`.
Actual:
```
Loaded from r1 (expected data=data/normal.csv, budget=5m, topk=2, seed=42):
{'data': 'data/iris.csv', 'budgetBtn': 'Balanced10m', 'topk': '3',
 'cmd': "dlnet design \\\n  --data data/iris.csv \\\n  --out runs/iris-1229-0121 \\\n  --budget 10m \\\n  --topk 3 ..."}
```
Expected: "Start again with these settings" pre-fills `data/normal.csv`, `target=y`, `budget=5m`, `topk=2`, and `seed=42`, and `run.js` displays the remaining ETA from `--budget=5m`.
Root cause: `dlnet/cli_schema.py:133` emits `f"{a.option_strings[-1]}={items[0]}"` (e.g. `"--budget=5m"`), whereas `forms.js:115` looks up `byFlag.get(args[i])` verbatim without splitting on `=`, and `run.js:62` looks up `argv.indexOf("--budget")` verbatim.
Suggested fix: In `forms.js:parseCommand()`, if `args[i]` contains `=`, split at the first `=` into `[flag, val]` and match `byFlag.get(flag)` (handling repeated append flags by pushing to an array). In `run.js:optionOf()`, check both `argv[i] === flag` (return `argv[i + 1]`) and `argv[i].startsWith(flag + "=")` (return `argv[i].slice(flag.length + 1)`).

## a4-ui-07: Switching workspace in `App.open()` leaks the previous workspace's IDE server and leaves the MCP server serving the old workspace
Severity: high
Affected: `dlnet/ui_app.py` (`App.open`), lines 37-53; `dlnet/ui_server.py` (`run`), lines 351-356
Impact: If the user starts the local IDE server or MCP server in workspace `ws1` and then switches workspaces to `ws2` via Settings -> Workspace (`POST /api/workspace`), `ws1`'s IDE server is never stopped and remains running even after `dlnet ui` exits cleanly (because shutdown calls `ide.stop(ws2)` instead of `ws1`). Meanwhile, `self.mcp` continues running `dlnet serve --workspace ws1`, so AI clients connected to the dashboard's MCP server silently read/write `ws1` while the dashboard displays `ws2`.
Reproduction:
Start `ide` and `mcp` on `ws1`, call `app.open(ws2)`, run the shutdown check (`if app._ide_started: app.ide_stop()`), check `ide.status(ws1)["running"]`, and call `app.mcp.call("dlnet_files", {"folder": "data"})`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_07_workspace_switch_stops_previous_ide_and_mcp_servers`.
Actual:
```
8 started IDE on ws1, pid: 32
8 switched to ws2, ide_status(ws2) running: False _ide_started: True
8 ws1 IDE STILL running after switch + ide_stop: True 32
After switching to ws2, running MCP still serves: ['data/only_in_ws1.csv']
```
Expected: Switching workspace stops (or restarts on the new workspace) any running MCP server and stops any IDE server started by the dashboard on the previous workspace, resetting `_ide_started` so shutdown never targets the wrong workspace.
Root cause: `App.open()` closes `self.svc` and creates a new `mcp_tools.Service(str(path))`, but never touches `self.mcp` or `self._ide_started` / `ide.stop(old_root)`.
Suggested fix: In `App.open()` (inside `self.lock`), when switching from an existing `self.svc`, stop the old workspace's IDE server if `self._ide_started` (and reset `self._ide_started = False`), and if `self.mcp.running()`, stop it (or restart it against the new workspace path with its current settings).

## a4-ui-08: Concurrent `ide.start()` calls race on fixed `.tmp` files and orphan a duplicate IDE server process
Severity: high
Affected: `dlnet/ide.py` (`start`, lines 257-320; `_write_private`, lines 77-86)
Impact: Two concurrent `POST /api/ide/start` requests (for example, a double-click on Start IDE or two open browser tabs) both see `_is_running(_load_state(root)) == False`. If they enter `_write_private()` together, they collide on the fixed `ide.token.tmp` filename with `FileNotFoundError` (the exact sibling pattern fixed in `ui_state.py` by BUG-119). If staggered by ~100ms while the first server is booting, BOTH spawn `openvscode-server` processes and the second overwrites `jobs/ide.json`, permanently orphaning the first server process so `dlnet ide stop` cannot stop it.
Reproduction:
Run two concurrent threads calling `ide.start(ws, port=0, timeout=5.0)` against a fake `openvscode-server` with a 0.3s startup delay, then call `ide.stop(ws)` and check which spawned PIDs are still alive.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_08_ide_start_concurrent_calls_do_not_orphan_process`.
Actual:
```
# Simultaneous start:
errs: ["[Errno 2] No such file or directory: '.../ws/jobs/ide.token.tmp' -> '.../ws/jobs/ide.token'"]
# Staggered 100ms start:
spawned: [22, 23] res: 2 errs: []
orphaned alive PIDs after ide.stop(): [22]
```
Expected: Concurrent `ide.start()` calls are serialized (like `McpProcess._lock` added in BUG-119) so only one IDE server process is spawned, and `_write_private()` uses a unique per-write temp filename.
Root cause: `ide.py` has no lock around `start()`/`stop()` and `_write_private()` uses a fixed `path.name + ".tmp"` name with `unlink()` + `O_EXCL`.
Suggested fix: Add a module-level `threading.RLock()` (or per-workspace file lock) guarding `start()` and `stop()`, and update `_write_private()` to use a unique temp name `f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"` (same fix as `ui_state.save_state()` in BUG-119). Also check sibling `_atomic_write()` in `dlnet/ui_examples.py:157` which still uses a fixed `path.name + ".tmp"` name.

## a4-ui-09: `start_flow.run()` double-click / concurrency race submits two simultaneous first-run design jobs
Severity: high
Affected: `dlnet/start_flow.py` (`run`), lines 56-84
Impact: Two concurrent `POST /api/start/run` requests (double-click or two open tabs) both pass the `E-FIRST-RUN-BUSY` check and both submit full `dlnet design` jobs into the workspace queue, violating the explicit one-at-a-time invariant in `start_flow.run()`.
Reproduction:
Launch two concurrent threads calling `start_flow.run(app, {"data": "data/x.csv", "target": "y", "budget": "5s"})` while both enter `start.health()`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_09_start_flow_run_concurrent_double_click_starts_only_one_job`.
Actual:
```
AssertionError: expected 1 started job and 1 E-FIRST-RUN-BUSY error, got 2 jobs and errors=[]
```
Expected: The first request starts one first-run job and the second fails with `ServiceError(..., error_id="E-FIRST-RUN-BUSY")`, as documented by the comment `# another tab, or a reload: one at a time` on line 61.
Root cause: `start_flow.run()` checks `_latest(app)` without holding a lock, then runs `start.health()` (`doctor.run_checks`, which takes hundreds of milliseconds) and `_plan()` before calling `app.svc.jobs.submit(...)`.
Suggested fix: Guard the check-and-submit sequence in `start_flow.run()` with a lock (e.g. a per-`App` or module `threading.Lock`), or run `start.health()` first and re-check `_latest(app)` under a lock immediately before `ws.run_dir()` + `jobs.submit()`.

## a4-ui-10: `ide.py` never exposes the random `code-server` password in `status()`, `url()`, or the dashboard Editor page
Severity: medium
Affected: `dlnet/ide.py` (`_build_url`, lines 155-160; `status`, lines 217-237); `dlnet/ui/js/pages/editor.js`, lines 13-92
Impact: When `code-server` (rather than `openvscode-server`) is installed on `PATH`, `dlnet ide start` generates a random password in `jobs/ide.token` and passes it to `code-server` via `PASSWORD=...` (`--auth password`). However, `_build_url()` omits the token for `code-server`, `status(include_token=True)` does not include a `password`/`token` field, `Workspace.PRIVATE` blocks reading `jobs/ide.token` via `/files/` or MCP, and `editor.js` embeds `st.url` in an `<iframe>`. The user is greeted by `code-server`'s password login screen with no way to retrieve the password from the dashboard or `dlnet ide url`.
Reproduction:
Start a fake `code-server` via `ide.start(ws, port=0)` and inspect `ide.status(ws, include_token=True)` and `ide.url(ws)`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_10_code_server_status_or_url_exposes_password_for_login`.
Actual:
```
status(include_token=True): {'running': True, ..., 'kind': 'code-server', 'url': 'http://127.0.0.1:36889/?folder=/tmp/.../ws', ...}
url(): http://127.0.0.1:36889/?folder=/tmp/.../ws
token present in status or url?: False
```
Expected: Since `code-server` is a first-class supported server in `dlnet/ide.py`, `doc/architecture.md:65`, and `en.json:207`, `status(include_token=True)` (and `editor.js` when `st.kind === "code-server"`, plus `dlnet ide url`) must give the authenticated user a way to view/copy the generated password (just like the AI/MCP page does with its Show/Copy token controls).
Root cause: `_build_url()` only puts the token into the query string for `openvscode-server` (`?tkn=...`) and returns a tokenless URL for `code-server`, while `status()` returns only `url` and never exposes the token separately.
Suggested fix: Include `"token": tok` (or `"password": tok` when `kind == "code-server"`) in `status(..., include_token=True)` and show a masked Show/Copy password control in `editor.js` (and print a note in `dlnet ide url` / `status` for `code-server`).

## a4-ui-11: `chat/runner.py` `_tokens()` double-counts cached tokens for Codex/agy and drops cache-creation tokens for Claude
Severity: medium
Affected: `dlnet/chat/runner.py` (`_tokens`, lines 139-160; `ClaudeParser._final`, line 319; `CodexParser.feed`, line 354; `AgyParser.finish`, line 456)
Impact: Every `usage` event written to `<workspace>/chats/<uid>/events.jsonl` reports an inflated `context_tokens` for Codex and agy (up to 2x actual context size when prompts are heavily cached) and an under-counted `context_tokens` for Claude (missing all `cache_creation_input_tokens`, which can be tens of thousands of tokens on a fresh cache turn).
Reproduction:
Feed a Codex `turn.completed` event (`input_tokens=1000, cached_input_tokens=800`) and a Claude `result` event (`input_tokens=100, cache_read_input_tokens=500, cache_creation_input_tokens=400`) to `runner.CodexParser`/`ClaudeParser` and compare with `dlnet.chat.usage.turn_tokens()`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_11_chat_runner_token_counts_match_usage_module`.
Actual:
```
Codex runner usage event:  [{'type': 'usage', 'input_tokens': 1000, 'cache_read_tokens': 800, 'output_tokens': 100, 'context_tokens': 1800}]
Codex usage.turn_tokens:   {'input_tokens': 1000, 'cache_read_tokens': 800, ..., 'context_tokens': 1000}
Claude runner usage event: [{'type': 'usage', 'input_tokens': 100, 'cache_read_tokens': 500, 'output_tokens': 50, 'context_tokens': 600}]
Claude usage.turn_tokens:  {'input_tokens': 100, 'cache_read_tokens': 500, 'cache_write_tokens': 400, ..., 'context_tokens': 1000}
```
Expected: `runner.py` `usage` events match `dlnet/chat/usage.py` (which explicitly documents on line 794 that Codex and agy already count cached tokens inside `input_tokens`, verified by `tests/test_chat_usage.py::test_codex_tokens_do_not_double_count_cache`, and on line 755 that Claude context is `input_tokens + cache_read_input_tokens + cache_creation_input_tokens`).
Root cause: `runner._tokens()` uses a single provider-agnostic formula `context_tokens = inp + cache` for all three providers and ignores `cache_creation_input_tokens`.
Suggested fix: Pass the provider (or `cache_included_in_input: bool`) to `_tokens()`: for Codex/agy set `context_tokens = inp` (and preserve `cache_read_tokens = cache`); for Claude read `cache_write = int(usage.get("cache_creation_input_tokens") or 0)`, include `cache_write_tokens`, and set `context_tokens = inp + cache + cache_write`. Update the corresponding fixture assertions in `tests/test_chat_runner.py`.

## a4-ui-12: `chat/runner.py` `Turn._close()` leaks the session permanently in `_ACTIVE` when a chat is deleted mid-turn
Severity: medium
Affected: `dlnet/chat/runner.py` (`Turn.run`, lines 809-823; `Turn._close`, lines 825-852)
Impact: If a chat session is deleted (`store.delete(uid)`) while a turn is running, the turn's background thread crashes with an unhandled `ChatNotFound` exception inside `_close()` before removing `self.uid` from `_ACTIVE`. `runner.active_turn(uid)` remains permanently populated with the dead `Turn` object for the lifetime of the process.
Reproduction:
Start a turn with a fake `claude` binary sleeping 0.3s, call `store.delete(session.uid)` once started, wait for `turn.wait(3.0)`, and check `runner.active_turn(session.uid)`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_12_chat_runner_clears_active_turn_when_session_deleted_mid_turn`.
Actual:
```
Exception in thread chat-f2fdeddf961f:
...
dlnet.chat.store.ChatNotFound: no chat 'c36adecdf33e442993b38de3bc37f00b'
7b active_turn after deleted session turn ends: <dlnet.chat.runner.Turn object at 0x7fdace9edbb0>
```
Expected: Deleting a chat while a turn is running does not crash the background thread or leak the `Turn` in `_ACTIVE`; `active_turn(uid)` is `None` once the turn ends.
Root cause: In `Turn.run()`, `self._close(out)` runs outside the `try ... except Exception` block, and inside `_close()`, `store.add_message()`, `store.set_native_session()`, and `self._emit()` execute BEFORE `del _ACTIVE[self.uid]` (line 840) with no `try ... finally` or `contextlib.suppress(ChatNotFound)`.
Suggested fix: Wrap `_close()`'s store writes in `with contextlib.suppress(ChatNotFound):` and remove `self.uid` from `_ACTIVE` inside a `finally:` block in `Turn.run()` (right alongside `self._finished.set()`).

## a4-ui-13: `ChatStore.fork()` copies message attachment references without copying the attachment files
Severity: medium
Affected: `dlnet/chat/store.py` (`ChatStore.fork`), lines 231-252
Impact: Forking any chat that contains attached files copies the `attachments` paths (`["attachments/notes.txt"]`) into the forked chat's `messages.jsonl`, but leaves `<fork_uid>/attachments/` empty. Any attempt to open, read, or re-send those attachments from the forked chat fails with `ChatError: no attachment 'attachments/notes.txt'`.
Reproduction:
```python
store = ChatStore(ws)
s1 = store.create(title="orig")
att = store.save_attachment(s1.uid, "notes.txt", b"hello")
store.add_message(s1.uid, "user", "see attached", attachments=[att])
s2 = store.fork(s1.uid)
store.attachment_path(s2.uid, store.messages(s2.uid)[0]["attachments"][0])
```
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_13_chat_store_fork_copies_attachment_files`.
Actual:
```
forked msg attachments: ['attachments/notes.txt']
forked attachment BROKEN: ChatError no attachment 'attachments/notes.txt'
```
Expected: Every attachment referenced by a message in the forked chat exists under `<fork_uid>/attachments/` and is readable via `store.attachment_path(fork.uid, rel)`.
Root cause: `ChatStore.fork()` creates `<new>/attachments/` (via `_write_meta`) and copies lines from `messages.jsonl`, but never copies the referenced files from `<src>/attachments/` to `<new>/attachments/`.
Suggested fix: In `ChatStore.fork()`, copy each file referenced in `message.get("attachments")` (verified via `self.attachment_path(uid, rel)`) into `self._dir(new.uid) / rel` with `shutil.copy2` (keeping mode `0o600`).

## a4-ui-14: `ui_server.py` `Handler.do_PUT()` crashes with unhandled tracebacks and leaves orphan `.part` files on truncated uploads
Severity: medium
Affected: `dlnet/ui_server.py` (`Handler.do_PUT`), lines 187-230
Impact:
1. A non-numeric `Content-Length` header raises an unhandled `ValueError` in `do_PUT()`, printing a traceback to stderr and dropping the TCP connection with no HTTP response (`b""`).
2. Uploading over an existing directory path (e.g. `PUT /files/data/adir` with `X-Overwrite: 1`) raises an unhandled `IsADirectoryError` on `tmp.replace(dest)`, dropping the connection with no response and leaving `data/adir.part` behind.
3. A truncated/aborted upload raises `ServiceError("upload cut short")` without unlinking `tmp`, leaving an orphan `<name>.part` file in `data/` or `papers/` (which then shows up in workspace file listings).
Reproduction:
Send raw HTTP `PUT` requests against `ui_server.make_server(...)` with `Content-Length: notanumber`, `PUT /files/data/adir` (`X-Overwrite: 1`), and a truncated `Content-Length: 100` body.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_14_ui_put_handles_bad_content_length_dir_overwrite_and_cleans_part`.
Actual:
```
ValueError: invalid literal for int() with base 10: 'notanumber' -> resp: b''
IsADirectoryError: [Errno 21] Is a directory: '.../data/adir.part' -> '.../data/adir' -> resp: b''
1c truncated resp: b'HTTP/1.1 400 Bad Request...' part exists: True
```
Expected: Bad `Content-Length` and directory targets return a clean HTTP 400 JSON error (just like `_api()` catches `ValueError` and `OSError`), and any failed/truncated upload cleans up its `.part` file (just like sibling `ui_app.App.import_file()`, lines 284-286, which runs `tmp.unlink(missing_ok=True)` in `except BaseException`).
Root cause: `do_PUT()` only catches `service.ServiceError` (not `ValueError` or `OSError`), never checks `dest.is_dir()`, and has no `try ... except BaseException: tmp.unlink(missing_ok=True)` cleanup around writing/replacing `tmp` (and also uses a fixed `.part` filename instead of a unique temp name).
Suggested fix: Catch `(service.ServiceError, ValueError, OSError)` in `do_PUT()`, reject `dest.is_dir()` with `E-PATH-REFUSED`, use a unique temp filename (`.{dest.name}.{secrets.token_hex(4)}.part`), and unlink `tmp` in an `except BaseException:` block.

## a4-ui-15: `forms.js` `cliLine()` generates invalid command lines for all 7 `_AppendAction` CLI options
Severity: medium
Affected: `dlnet/cli_schema.py` (`_option`, lines 54-63); `dlnet/ui/js/forms.js` (`cliLine`, lines 42-53)
Impact: On the Commands page, for all 7 repeatable (`action="append"`) options across the CLI (`project --set`, `exp --accept`, `sweep --package`, `pack --data`, `benchmark --model`, `benchmark --model-arg`, `benchmark --against`), typing multiple space-separated entries displays and copies an invalid command line (`dlnet benchmark --model-arg lr=0.01 dim=16`). Pasting that command into a terminal fails with `argparse` error `unrecognized arguments: dim=16`.
Reproduction:
Navigate to `#/toolbox/commands/benchmark` in `docker.io/chromedp/headless-shell`, enter `lr=0.01 dim=16` in the `--model-arg` input, and read the `<pre class="code">` preview.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_15_cli_schema_distinguishes_append_actions_for_cli_line_preview`.
Actual:
```
benchmark preview with 2 model-args: 'dlnet benchmark \\\n  --model-arg lr=0.01 dim=16'
```
Expected: The command preview matches what `cli_schema.argv()` produces (`dlnet benchmark --model-arg=lr=0.01 --model-arg=dim=16` or `--model-arg lr=0.01 --model-arg dim=16`) so copying the command works in a terminal.
Root cause: `cli_schema._kind()` maps both `nargs="+"/"*"` and `argparse._AppendAction` to `"list"`, and `_option()` does not expose an `append: True` flag. Consequently `forms.js:cliLine()` cannot distinguish them and always emits `[o.flag, ...values]`.
Suggested fix: Include `"append": isinstance(a, argparse._AppendAction)` in `cli_schema._option()`, and in `forms.js:cliLine()`, when `o.append` is true, emit `for (const x of arr) argv.push(o.flag + "=" + x)` (or `argv.push(o.flag, x)`).

## a4-ui-16: `App.run_detail()` crashes with HTTP 400 on a run with malformed `leaderboard.json` even though `App.runs()` handles it gracefully
Severity: medium
Affected: `dlnet/ui_app.py` (`App.run_detail`), lines 85-98
Impact: If a run folder contains a truncated or corrupt `leaderboard.json` (for example after an interrupted write or out-of-disk crash), `App.runs()` lists the run normally on `#/results`, but clicking the run calls `GET /api/run/<name>` -> `App.run_detail()` -> unhandled `json.JSONDecodeError` -> HTTP 400 "Something went wrong". The user cannot open the run detail page to inspect its log, view its files, or move it to trash.
Reproduction:
Create `runs/corrupt_run/leaderboard.json` containing `"{truncated json"`, call `app.runs()` (succeeds), then call `app.run_detail("corrupt_run")`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_16_run_detail_handles_malformed_leaderboard_like_runs_list`.
Actual:
```
runs(): ['corrupt_run']
run_detail CRASH: JSONDecodeError Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
```
Expected: `App.run_detail()` suppresses `(OSError, ValueError)` when reading `leaderboard.json` (leaving `res["board"] = None`), matching sibling `App.runs()` (line 74) and `App.models()` (line 244), so the run page still renders its status, log, files, and Trash button.
Root cause: `App.run_detail()` line 91 calls `json.loads((d / "leaderboard.json").read_text(encoding="utf-8"))` without error handling, unlike `App.runs()` and `App.models()`.
Suggested fix: Wrap reading `leaderboard.json` (and `results.tex`) in `App.run_detail()` in `with contextlib.suppress(OSError, ValueError):` (and guard `isinstance(board, dict) and board.get("top_k")`, since `run.js:272` accesses `b.top_k[0]` whenever `d.board` is truthy).

## a4-ui-17: `dlnet/chat/cli.py` `_claim()` prints a misleading `ask`-only warning when resuming an experiment chat with `accept_edits` permission
Severity: low
Affected: `dlnet/chat/cli.py` (`_claim`, lines 176-198; `_send`, lines 155-173)
Impact: When a user resumes an existing chat session saved with `permission="accept_edits"` pinned to an experiment (`dlnet chat --session <uid> --exp E001 --message "..."`) without repeating `--permission accept_edits` on the command line, DLNet prints `note: the permission 'ask' only reads E001; --permission accept_edits lets the agent edit, commit, train and validate there (never merge)` even though the turn actually runs with `accept_edits`.
Reproduction:
Create a session with `permission="accept_edits"` in `ChatStore`, then call `chat_cli._claim(SimpleNamespace(project=ws, exp="E001"), session.uid, {})` with `claim_agent` returning `{"role": "writer"}`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_17_chat_cli_claim_checks_session_permission_when_flag_omitted`.
Actual:
```
session.permission = accept_edits | _claim stderr: 'note: the permission `ask` only reads E001; `--permission accept_edits` lets the agent edit, commit, train and validate there (never merge)\n'
```
Expected: No `ask`-only warning is printed when the effective permission of the turn (`settings.get("permission") or store.get(uid).permission`) is not `"ask"`.
Root cause: `_claim()` only inspects `settings.get("permission", permissions.DEFAULT)` (the CLI flags dict) instead of the session's stored permission.
Suggested fix: Pass `store` (or the effective `permission = settings.get("permission") or store.get(uid).permission`) into `_claim()` and check `effective_permission == "ask"`.

## a4-ui-18: `toolbox.js` keyboard focus jumps back to the selected function whenever the user toggles another domain
Severity: low
Affected: `dlnet/ui/js/pages/toolbox.js` (`tree` line 32; `load` lines 113-122)
Impact: While navigating the Toolbox function tree (`#/toolbox`) with the keyboard or mouse, once any function (e.g. `hsi.ace`) is selected, collapsing or expanding a different domain header (e.g. `plot` via `ArrowLeft` / `ArrowRight` / `Enter` / click) unconditionally steals focus back to the selected function (`hsi.ace`), breaking keyboard tree navigation.
Reproduction:
Open `#/toolbox` in `docker.io/chromedp/headless-shell`, select `hsi.ace`, focus `[role=treeitem][data-dom="plot"]`, click it to collapse, and inspect `document.activeElement`.
Also covered by `qa/reports/2.19.1/hunt/test_a4-ui.py::test_a4_ui_18_toolbox_tree_toggle_keeps_focus_on_toggled_domain`.
Actual:
```
Toolbox focus after toggling plot domain: {'selectedName': 'hsi.ace', 'focusedAfterToggle': 'hsi.ace'}
```
Expected: Expanding or collapsing a domain header keeps focus on that domain header `[data-dom="plot"]` per WAI-ARIA TreeView behavior.
Root cause: Clicking a domain header calls `pick(null)` -> `load(true)`, which unconditionally focuses `side.querySelector(".on") || side.querySelector('[tabindex="0"]')` instead of remembering which domain header was toggled.
Suggested fix: Pass the focused selector (e.g. `[data-dom="${dom.name}"]` when toggling a domain, `[data-fn="${name}"]` when selecting a function) into `load(focusSel)` so focus stays on the toggled domain header (and update `tabIndex = 0` on that header).

---

## Checked and fine

- **v2.19.0 -> v2.19.1 diff review**:
  - **BUG-102 (`dlnet/ui_server.py` `Handler.do_PUT`)**: Verified against `PUT /files/data/%2e%2e/jobs/pwn`, `PUT /files/data/..%2fmodels/pwn.py`, `PUT /files/data/sub/..`, and symlinks inside `data/` pointing outside (`data/link.py -> ../runs/escape.py`): all return HTTP 400 and create no files outside `data/`/`papers/`. (Found separate `do_PUT` error-handling and `.part` cleanup bugs -> `a4-ui-14`.)
  - **BUG-119 (`dlnet/ui_state.py`, `dlnet/ui_mcp.py`)**: Verified `save_state()` unique temp file and `McpProcess._lock` + `wait()` after `kill()`. Found sibling unfixed concurrency races in `dlnet/ide.py` (`a4-ui-08`), `dlnet/start_flow.py` (`a4-ui-09`), and fixed `.tmp` in `dlnet/ui_examples.py:_atomic_write()`.
- **HTTP security (`dlnet/ui_server.py`, `dlnet/ui_routes.py`)**:
  - Verified missing UI token, wrong `Host` header, cross-origin `Origin` header, `//api/state`, `/static/../../pyproject.toml`, `/static/%2e%2e/...`, `GET /files/jobs/dashboard.json`, symlinks in `data/` pointing to `Workspace.PRIVATE`, and `GET /api/lab/colab/login` (POST-only). All properly refused with 400/401/403/404.
  - Verified `GET /files/...` sets `Content-Security-Policy: sandbox` and `X-Content-Type-Options: nosniff`.
- **XSS and SVG sanitization (`dlnet/ui/js/`, `dlnet/ui_toolbox.py`)**:
  - Audited all JS files for `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `Function`: none present; all text goes through `document.createTextNode` via `h()`.
  - Loaded a CSV containing `<img src=x onerror=window.__xss=1>` as a column name and crawled all 25 dashboard routes in `docker.io/chromedp/headless-shell`: `window.__xss` remained `false` and zero uncaught JS exceptions occurred across all 25 routes.
  - Tested `ui_toolbox.sanitize_svg()` against `<script>`, `onload`, `<a href="javascript:...">`, `xlink:href="javascript:..."`, HTML-entity-encoded `&#x6a;avascript:`, `<set>`, and `url(http://...)`: all stripped cleanly.
  - Verified `dlnet/exp/summary.py:_mlflow()` restricts `cell` URLs to `http://` and `https://`, and `lab.js:75` checks `/^https?:\/\//`.
- **i18n (`dlnet/ui/i18n/en.json` vs `dlnet/ui/js/`)**:
  - Verified every static `t("...")` key and dynamic key family (`tool.*` for all `mcp_tools.TOOLS`, `kind.*` for all registered plugins, `cmd.where.*` for all `cli_schema.MANAGED`) exists in `en.json`.
- **Start flow persistence across restart (`dlnet/start_flow.py`)**:
  - Verified `start_flow.state(app)` recovers persisted first-run jobs after restarting `App` on the same workspace because `JobManager` reloads disk jobs into `jobs.jobs`.
- **`chat/usage.py` `read_codex_usage()`**:
  - Tested 5 consecutive calls against a fake `codex app-server` binary; returned clean `status: "ok"` snapshots without crashing or leaking the child process.
- **`dlnet/chat/runner.py` `_codex_permission` / `_agy_permission` for `approve_safe`**:
  - Noted that `approve_safe` passes `--sandbox workspace-write` (Codex) and `--mode accept-edits` (agy), which is broader than `permissions.builtin_edits("approve_safe") is False`, but both mappings are explicitly asserted in `tests/test_chat_runner.py` (lines 150, 186) and Codex's `workspace-write` sandbox is explicitly noted in `doc/user-guide.md:562`; therefore not reported as an unintended bug.

## Not reproduced

- **Cancelled chat turn launching a second retry attempt**: In `dlnet/chat/runner.py:752-765`, `Turn._execute()` does not check `self._cancel.is_set()` between attempt 1 (`--resume`) and attempt 2 (fresh) when attempt 1's output contains `"No conversation found"`. However, in `_attempt()`, `if self._cancel.is_set(): self._kill()` immediately kills attempt 2 before the fake CLI even initializes, so no duplicate work was observed in practice.
- **Router async navigation race (`dlnet/ui/js/router.js`)**: `route()` lacks a navigation generation counter, so theoretically a slow route view finishing after a fast route switch could overwrite `#view`; not reproduced under normal local loopback latency.
- **Untracked `setTimeout(reload, 1500)` in `dlnet/ui/js/pages/project_exp.js:51`**: After an experiment merge completes, `setTimeout(reload, 1500)` is not registered in `S.timers` and does not check `S.view === "projects/experiments"`; plausible page overwrite if the user navigates away within 1.5s, but not exercised live against a full git project merge in headless Chrome.

## Not covered

- Windows-specific code paths (`os.startfile` in `ui_app.reveal()`, `os.name != "posix"` branches in `ide.py` and `chat/runner.py`, Windows path separators in `pickPath()`).
- Real third-party binaries (`openvscode-server`, `code-server`, `claude`, `codex`, `agy`, `gh`, `colab`) — tested with local fake binaries and scripted servers per protocol.
- Full end-to-end Google Colab OAuth flow and real MLflow server sync.

---

## Fix phase (2026-12-29)

All 18 findings are fixed as BUG-256 (a4-ui-01) to BUG-273 (a4-ui-18), see `qa/reports/2.19.1/bugs/`. The regression tests are `test_bug_256_*` to `test_bug_273_*` in `tests/test_regression.py`: 29 cases, all red on the code of `3c30328`, all green after the fixes.

### Corrections to the findings above

- **a4-ui-04 (BUG-259)**: the `Grep` part is wrong. A `Read(...)` deny rule of Claude Code covers Grep and Glob too (Claude Code 2.1.358 run against a scripted API without network: "Permission to read ... has been denied"). No `Grep` rule was added. What was open: writing `.env/`, `.venv/`, `.codex/` and `.dlnet/registry`; and, with the project as working folder, reading `jobs/ide.token` of the workspace by its absolute path.
- **"Checked and fine", `approve_safe` of codex and agy**: this contradicted the user guide ("read files") and `permissions.builtin_edits`, so it is fixed with BUG-259. The two old tests that asserted it were changed.
- **a4-ui-11 (BUG-266)**: for agy the fixture's `total_tokens` shows that cached tokens can lie outside `input_tokens`; the total now decides. The context of a claude turn is its last request; the finding only added the missing cache tokens.

### Driven in a real browser

`docker.io/chromedp/headless-shell`, the dashboard and the driver shared one network namespace without network access. Google Colab was stubbed as signed in and the start of a trial was recorded, not run. The code-server state was stubbed as well.

| Bug | Steps | Before | After |
|---|---|---|---|
| 256 | Open example, type a name, Browse, go to a folder, "This folder", 12 x Tab, Esc, 4 x Tab | form gone, Tab stuck on the page | form back with name and folder, folder in the shown command, focus on Browse, Tab stays inside, Esc closes, Tab moves on the page |
| 257 | New training, Google Colab, Start training; Cancel; again, "Upload and start" | "Training started", 0 trials | dialog with both uploads and the cost; Cancel: 0 trials and the form stays; yes: 1 trial, `confirm_upload` only in the second request |
| 260 | Commands, `mlflow`, choose `--no-model` | no such choice | `dlnet mlflow --no-model` |
| 261 | "Start again with these settings" for a run with 15 options, compare every option of the new command | 10 of 15 lost or changed | 0 lost or changed |
| 265 | Editor page with code-server running | no password | hidden, Show, hidden again; not in the address |
| 270 | preview of two `--model-arg` values | `--model-arg depth=2 width=8` | `--model-arg=depth=2 --model-arg=width=8` |
| 273 | Enter twice on each of three domains | focus jumps to the first domain | focus stays; one tab stop |

### Behaviour to know

- **Jobs and a workspace switch (BUG-262)**: unchanged, a switch cancels the unfinished jobs the dashboard started, and the jobs of its MCP server end with the restart of that server. New: the page lists them and asks first. A job of another program (a terminal) is not touched.
- **codex and agy (BUG-259)** have no rules per file: at `ask` they change nothing but can read files, and at `accept_edits` the limits for Claude Code do not apply to them. The user guide says so now. The `plan` mode of agy was not run with the real agy (it needs an account).

### Seen, not changed

- **Clone** of an existing Colab trial (`dlnet_trial_control`) uploads again without asking; that is decided in the MCP tools, outside this area.
- `dlnet/ide.py` trusts the pid in a left-over `ide.json`; after a reboot it can belong to another program.
- The items under "Not reproduced" are as they were.
