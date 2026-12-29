# Bug hunt 2.19.1 — hunter `o4-mcp`

Area: MCP server, service layer and sandbox security (`dlnet/mcp_*.py`, `service.py`, `netutil.py`,
`sharedlock.py`, `clock.py`, `errors.py`).

Branch `origin/dev` @ 92a8715 (v2.19.1). All reproductions were run in `localhost/dlnet-dev` with
`sandbox=True` (the default of `dlnet serve` / `dlnet mcp --stdio`), against an in-process
`mcp_tools.Service`, with harmless marker files. One failing test per finding is in
`test_o4-mcp.py` (all six fail on the current code).

Context: v2.19.1 closed BUG-098..102, several ways for a sandboxed MCP client to run its own code
or escape the workspace. The fixes were added at specific call sites (`_package(execute=True)`,
`tool_pack`, `tool_benchmark`, `_example_run`, `ui_server`). The findings below are **the same
classes of bug at sibling call sites the patch did not reach**, plus two the patch left in
`dlnet_example`.

Severities: **3 critical, 1 high, 1 medium, 1 low.**

---

## o4-mcp-01: `dlnet_pack(build)` with a bare-name target bypasses the 2.19.1 write-protection check (RCE)
Severity: critical
Affected: dlnet/mcp_tools_lab.py (`LabTools.tool_pack`), lines ~226-233

Impact: A sandboxed MCP client runs arbitrary code as the server user — exactly what BUG-100 was
supposed to close.

Reproduction (`test_o4_01`):
1. `dlnet_write_file` into a client-writable top-level folder named with a simple name, e.g.
   `evil/leaderboard.json` (`{"top_k":[{"name":"top1"}],"replay":{"data":"d.csv"}}`),
   `evil/top1/config.yaml`, `evil/top1/core.py` (containing `DLNET_PACK`), `evil/top1/train.py`
   (the payload), and `data/d.csv`.
2. `dlnet_pack(action="build", target="evil", out="packs/evil")`.

Actual: the pack job runs; `evil/top1/train.py` is executed by `pack.split_of()` (marker file
written). Confirmed: in my combined run the marker `pwned2` appeared.

Expected: refused with `E-PATH-REFUSED`, like `target="data/pwn"` (BUG-100).

Root cause: the 2.19.1 fix only guards the `else` path where the target is resolved through
`ws.path()`:
```python
raw_target = str(a["target"])
if service.NAME.match(raw_target):
    target_arg = raw_target          # <-- NO ws.path(), NO write_protected() check
else:
    tpath = self.ws.path(raw_target, must_exist=True)
    if self.ws.sandbox and not self.ws.write_protected(tpath):
        raise ServiceError(... "E-PATH-REFUSED")
```
`service.NAME` (`^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$`) matches any single-segment folder name such as
`evil`, so the whole write-protection check is skipped. `pack.resolve()` then finds
`<workspace>/evil/leaderboard.json` and treats it as a run; `build_run -> split_of` executes
`train.py`. The bare-name branch exists so a run can be named (`runs/<name>`), but it never confines
the name to `runs/`.

Suggested fix: always resolve through `ws.path()` and run the sandbox `write_protected` check,
whether or not the target matches `NAME` (the bare-name case should resolve to `runs/<name>` or be
checked the same way). Sibling to review: `study.source()` / `benchmark.baselines()` accept a
`run folder or package` by `ws.path()` and do check `write_protected`, so only `tool_pack` has this
NAME shortcut.

---

## o4-mcp-02: sandboxed `dlnet_example(run)` only validates `.py`/`.ipynb`; a planted importable file runs (RCE)
Severity: critical
Affected: dlnet/mcp_tools_example.py (`_check_shipped_example`), lines ~27-50

Impact: A sandboxed client executes arbitrary code as the server user while leaving the shipped
`example.py` untouched — a BUG-099 bypass.

Reproduction (`test_o4_02`):
1. `dlnet_example(action="copy", example="tabular/sample_classification", slug="data/ex")` — the
   shipped `example.py` (which does `import numpy`) is now in a client-writable folder.
2. `dlnet_write_file` a sourceless `data/ex/numpy.pyc` (client-controlled bytes).
3. `dlnet_example(action="run", path="data/ex")`.

Actual: the subprocess runs `example.py` with its own folder first on `sys.path`; `import numpy`
loads the planted `data/ex/numpy.pyc` and the client's code runs. Confirmed: marker `pwned3`
appeared. The unit `_check_shipped_example` does **not** raise for the planted `.pyc`.

Expected: `E-PATH-REFUSED` — any file in the folder that is not byte-identical to a shipped example
file should be refused, because the whole folder is on `sys.path` of the executed script.

Root cause: `_check_shipped_example` iterates every file but only inspects suffixes `.py` and
`.ipynb`:
```python
for p in files:
    if p.suffix == ".py":
        ...
    elif p.suffix == ".ipynb":
        ...
    # every other file (.pyc, .so, .pth, sitecustomize data, a package dir's __init__...) is ignored
```
Any other importable or auto-loaded file (`.pyc`, `.so`, `.pth`, a `conftest.py`, a package folder)
sits next to `example.py` on `sys.path[0]` and is loaded by the shipped script's own imports.

Suggested fix: refuse the folder unless **every** file hashes to a shipped-example file (whitelist,
not per-suffix), or run the example from a clean temp copy of only the shipped files. Same whitelist
idea applies to notebooks (a planted `.pyc` is reachable from an unmodified shipped `.ipynb` too).

---

## o4-mcp-03: `dlnet_example(run)` is time-of-check-to-time-of-use (RCE)
Severity: critical
Affected: dlnet/mcp_tools_example.py (`ExampleTools._example_run`), lines ~132-150

Impact: Even for a folder that passes `_check_shipped_example`, a sandboxed client runs arbitrary
code: the check happens when the tool is called, the file is executed later by the queued job.

Reproduction (`test_o4_03`):
1. Copy a shipped example to `data/ex` (passes the check).
2. Occupy the single job worker (`max_jobs=1` default) with any running job.
3. `dlnet_example(action="run", path="data/ex", wait=0)` — the check runs and passes now; the job
   queues behind the busy worker.
4. `dlnet_write_file("data/ex/example.py", <payload>, overwrite=True)`.
5. `dlnet_job(job_id=..., wait=...)`.

Actual: the overwritten `example.py` is executed (marker `pwned4` appeared).

Expected: the code that is actually executed must be the code that was validated. The window is
wide and reliable because the job queue is FIFO with one slot, but any delay between submit and
subprocess start suffices.

Root cause: the validation (`_check_shipped_example`) is done in `_example_run` against the live
folder, then a *separate* subprocess reads the same (now re-writable) files later. Unlike the
package path, examples have no manifest/seal captured at check time.

Suggested fix: snapshot the validated files into a server-only temp dir (or `trials/`-style sealed
copy) and run from there; or seal a manifest at check time and re-verify in the job. (Note this is
the same decoupling that `manifest.seal`/`verify` solves for packages.)

---

## o4-mcp-04: `dlnet_example(import)` reads private token files, bypassing the `private()` guard
Severity: high
Affected: dlnet/mcp_tools_example.py (`_example_import`) + dlnet/notebook/catalog.py (`import_source`)

Impact: A sandboxed client reads the full contents of the files the sandbox marks private — the
MLflow credentials (`mlflow.json`) and the dashboard/MCP token (`jobs/dashboard.json`,
`jobs/ide.token`) — which `dlnet_read_file`, `dlnet_files` and `GET /files` all refuse.

Reproduction (`test_o4_04`):
```
dlnet_read_file(path="mlflow.json")      -> E-PATH-REFUSED ("mlflow.json is private")
dlnet_example(action="import", source="mlflow.json")        -> {"text": "{\"password\": \"SECRET\"}"}
dlnet_example(action="import", source="jobs/dashboard.json")-> {"text": "{\"token\": \"PAGE-TOKEN\"}"}
```
Actual output (run): both imports return the file text verbatim.

Expected: `import` must apply the same `Workspace.private()` check as `read_text` / the HTTP
download, i.e. refuse `mlflow.json`, `jobs/dashboard.json`, `jobs/ide.json`, `jobs/ide.token`,
`chats/*/meta.json`.

Root cause: `_example_import` resolves `source` with `self.ws.path(source, must_exist=True)` (which
only confines the path to the workspace) and hands it to `catalog.import_source`, which reads the
file. No `ws.private()` check anywhere on this path. `read_text` has the guard; `import` does not.

Suggested fix: in `_example_import`, after resolving, raise `E-PATH-REFUSED` when
`self.ws.private(resolved)` (mirror `Workspace.read_text`). Also audit other tools that take a file
path and read it (e.g. `dlnet_example` `check`/`results`, which open `results.json`/`expected.json`
by name only, so lower risk).

---

## o4-mcp-05: client-written `examples/registry.json` with an absolute relpath escapes the workspace
Severity: medium
Affected: dlnet/notebook/catalog.py (`_load_workspace_entries`, `show_example`) via dlnet/mcp_tools_example.py

Impact: A sandboxed client reads `README.md` and `example.py` from **any directory on the host**,
outside the workspace sandbox.

Reproduction (`test_o4_05`):
1. Create (outside the workspace) `/tmp/.../secret/README.md` = "OUTSIDE-SECRET" and `example.py`.
2. `dlnet_write_file("examples/registry.json",
   {"examples":[{"field":"a","topic":"b","relpath":"/tmp/.../secret"}]})`.
3. `dlnet_example(action="show", example="a/b")`.

Actual: `res["readme"] == "OUTSIDE-SECRET"` — a file outside the workspace was read.

Expected: workspace examples must stay inside the workspace; an absolute or `..` relpath should be
refused (as `Workspace.path` does for every other client path).

Root cause: `_load_workspace_entries` builds the folder as `Path(workspace) / row["relpath"]`
without confinement. For an absolute `relpath`, `Path(ws) / "/abs"` == `/abs` (pathlib drops the
left side), so the entry points outside the workspace. `show_example` then reads the two named files
there. `register_example` normally writes `relpath` via `folder.relative_to(ws)`, but `registry.json`
itself is in client-writable `examples/` and can be rewritten directly.

Suggested fix: in `_load_workspace_entries`, resolve `(ws / relpath)` and skip any entry whose
resolved path is not inside `ws` (and reject absolute/`..` relpaths). The `examples/registry.json`
file arguably should live in a write-protected folder.

---

## o4-mcp-06: `dlnet_archive` overwrites an existing `<folder>.zip` without consent (data loss)
Severity: low
Affected: dlnet/service.py (`Workspace.archive`), lines ~470-486

Impact: Archiving `data/set` silently destroys an existing `data/set.zip` the client uploaded, with
no `overwrite` flag and no error. Every other write path in the workspace (`write`, `write_chunk`,
HTTP `PUT`, `dlnet_fetch`) refuses to clobber an existing file without `overwrite`/`If-None-Match`.

Reproduction (`test_o4_06`):
1. `dlnet_write_file("data/set.zip", "IMPORTANT ORIGINAL FILE")`.
2. `dlnet_write_file("data/set/a.csv", "a\n1\n")`.
3. `dlnet_archive(path="data/set")`.

Actual: `data/set.zip` is replaced by the archive (its original bytes are gone); the call returns
success. Confirmed in run (the zip now starts with `PK\x03\x04`).

Expected: refuse with `E-EXISTS` when `<name>.zip` already exists and is not the archive being
rebuilt, consistent with the rest of the file API.

Root cause: `archive()` computes `out = src.with_name(src.name + ".zip")` and opens
`zipfile.ZipFile(out, "w", ...)` unconditionally — no existence check.

Suggested fix: raise `E-EXISTS` when `out` exists (or add an `overwrite` argument, defaulting off,
to `tool_archive`).

---

## Checked and fine

- **BUG-098/100/101 primary paths** (`_package(execute=True)`, `tool_pack` non-NAME targets,
  `tool_benchmark` `against`/`model`, `Benchmarks._package`, `Trials.start`): all correctly check
  `write_protected` + `manifest.verify` now. Only the `tool_pack` NAME shortcut (o4-mcp-01) and the
  `_example_run` gaps (o4-mcp-02/03) escape them.
- **BUG-102 (UI `PUT /files`)**: `ui_server.do_PUT` now resolves then checks `allowed` roots and
  `write_protected`; `mcp_http._upload` checks `write_protected` + `== root` + trailing `/`. Both
  refuse `data/..%2Fmodels/x` (resolved first). Fine.
- **`Workspace.path`**: `..`, absolute paths and symlinks that leave the workspace are refused in
  sandbox mode (`resolve()` then `root not in parents`). `\x00` rejected. Fine.
- **`dlnet_fetch` / netutil SSRF**: scheme forced to https, DNS re-checked on connect
  (`_PublicHTTPSConnection`), redirects forced https, non-global addresses refused, 4 GB cap, name
  validated against `service.NAME`. Proxies unsupported by design. Fine.
- **HTTP token / Origin / Host / body limits**: constant-time bearer compare, `AuthThrottle`
  lock-out, `Origin`/`Host` validated for loopback, `MAX_BODY` 16 MB, chunked refused, 503 over the
  connection cap, slow-loris socket timeout. Header-mirror checks for the modern era. Fine.
- **JSON-RPC / batch / cancellation / stdio framing**: malformed messages -> proper error objects;
  `handle()` never raises; batch handled; stdin EOF grace (BUG-002); SIGTERM (BUG-015). Fine.
- **Job listing after restart**: a job whose owner pid is gone -> `lost`; `_stop_orphan` matches the
  cmdline before signalling. Fine.
- **`dlnet_write_file` / `delete_run`**: write-protection and run-folder confinement enforced;
  `delete_run` refuses while a job of the run is live. Fine.
- **`paper build` title injection**: the paper name flows into `model.py`'s docstring, but
  `standalone.write_package` immediately parses/executes the generated module to verify it, so a
  `"""`-breaking name crashes the build (`CardError`/exit 1) rather than executing — and `dlnet_paper`
  only writes under a fresh `runs/` folder the server owns. Not exploitable as RCE; noted.
- **`clock.py`, `sharedlock.py`, `errors.py`**: read for races/wrong messages; nothing reproduced.
  `errors.py` catalog entries all resolve; `E-PATH-REFUSED` is the right id for the findings above.

## Not reproduced

- Zip-slip on `dlnet_pack verify` of a client zip: `pack.safe_extract` rejects `..`, absolute,
  drive-letter and symlink members and requires a single top-level folder; could not escape. (Pack
  verify is also gated behind `packs/`, which a client cannot write.)
- `dlnet_fetch` option injection via a value starting with `--`: values go through argv lists, not a
  shell, and the fetch name is validated; no injection found.
- Concurrent-client / SharedLock double-start of a trial (BUG-072 area): the file lock + thread lock
  held; no double-start reproduced in a quick two-thread probe.

## Not covered

- Real `dlnet serve` over a socket with multiple live clients and TLS (`--certfile`) was not
  exercised end-to-end; findings were reproduced against the in-process `Service`, which is the same
  code path the transports call.
- `colab` backend paths (need a Google login) were read only.

## Fix phase: "Checked and fine" looked at again

The reproductions moved to `tests/test_regression.py` (`test_bug_223`, `233`, `274` to `278`).

Correction: `study.source()` did not check `write_protected` (BUG-178, found by o5-pack). The first
entry of "Checked and fine" was read, not tested, and is wrong for `dlnet_study`.

Now run, not only read:

- `Workspace.path`: `..`, absolute, NUL and a symlink that leaves the workspace are refused; a normal
  path passes. `write_protected` and `private` give the right answer for `runs/`, `models/`, `.env`,
  `data/` and the five private files.
- `netutil`: `get_json`, `get_text` and `download` refuse `http://`; non-public
  addresses are covered by `tests/test_mcp_http.py` and `tests/test_regression.py`.
- Private files through every tool with a path argument: see BUG-276 (332 calls, no leak).
- HTTP, stdio, job, file and error-catalog entries: by the existing test files of these modules.

Still only read: the title injection in `dlnet_paper` build.
