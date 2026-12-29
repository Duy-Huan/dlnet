# DLNet 2.19.1 bug hunt: `a6-install` (installation, environment, CLI and documented journeys)

- Branch `Duy-Huan/hunt-a6-install`, from `origin/dev` 92a8715 (v2.19.1).
- 17 findings: 0 critical, 1 high, 9 medium, 7 low. Two hunters: the first wrote 01-13, the second ran every test again, corrected severities and added 14-18. Number 06 is withdrawn (duplicate of BUG-291).
- The tests below moved to `tests/test_regression.py` (section "BUG-302..317") with the fixes; the hunt file `test_a6-install.py` is deleted.
- Tests: `qa/reports/2.19.1/hunt/test_a6-install.py`, run in `localhost/dlnet-dev`:

      23 failed in 11.15s

## a6-install-01: `dlnet-mcp` npm launcher and documented rootless Podman commands fail with `Permission denied` on `/workspace`
Severity: high
Affected: `packaging/npm/bin/dlnet-mcp.js` (`plan`, line 104), `README.md` (lines 18, 21), `Containerfile` (line 6), `doc/install.md` (lines 169, 189, 236)
Impact: Because `Containerfile` runs as non-root `USER 1000:1000`, any rootless Podman user who runs `npx -y @winxkin/dlnet` (Podman fallback) or copies the `podman run -v ./work:/workspace:Z ...` commands from `README.md` or `doc/install.md` gets `Permission denied` on a standard `0755` host workspace folder. For `dlnet-mcp`, `dlnet mcp --stdio` crashes on startup before the MCP `initialize` handshake and the user has no flag to inject `--userns`. For `dlnet design`, the container spends the entire search budget before failing at export time when creating `runs/`.
Reproduction:
```bash
TMPW=$(mktemp -d /tmp/hunt-a6-uid1000-XXXXXX) && chmod 0755 "$TMPW"
# Simulates Containerfile's USER 1000:1000 with the exact podman args built by dlnet-mcp.js (no --userns=keep-id)
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"test","version":"1"}}}\n' \
  | podman run -i --rm --user 1000:1000 -v "$W:/src:z" -v "$TMPW:/workspace:z" \
    -w /workspace -e HOME=/tmp -e PYTHONPATH=/src -e DLNET_WORKSPACE=/workspace \
    localhost/dlnet-dev python3 -m dlnet mcp --stdio

# Same container user without --userns=keep-id running the README design command:
podman run --rm --user 1000:1000 -v "$W:/src:z" -v "$TMPW:/workspace:z" \
  -w /workspace -e HOME=/tmp -e PYTHONPATH=/src \
  localhost/dlnet-dev python3 -m dlnet design --data data.csv --target y --budget 10ep --per-family 1 --zoo 1 --evolve 0 --topk 1 --out runs/a
```
Actual:
```text
# dlnet mcp --stdio (without --userns=keep-id:uid=1000,gid=1000):
dlnet: error: no permission for (/workspace/data): Permission denied
  next: Free space or choose another --out folder; nothing half-written is left behind. [E-DISK-WRITE]
EXIT=1

# dlnet design (without --userns=keep-id:uid=1000,gid=1000):
[search] rung 1 (4 ep): kept 1; best val=0.5000
[search] time budget reached; ranking with what is done
dlnet: error: no permission for (runs): Permission denied
  next: Free space or choose another --out folder; nothing half-written is left behind. [E-DISK-WRITE]
EXIT=1

# Adding --userns=keep-id:uid=1000,gid=1000 succeeds immediately:
[mcp] stdio server ready, workspace: /workspace
{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-11-25", ...}}
```
Confirmed by the second hunter with the real launcher and an image of the 2.19.1 source with the same `USER 1000:1000`:
```text
$ node packaging/npm/bin/dlnet-mcp.js --engine podman --image localhost/hunt-a6-install:img --workspace <0755 folder>
dlnet: error: no permission for (/workspace/data): Permission denied          launcher rc=1
$ podman run --rm -v ./work:/workspace:Z <img> design --data data.csv --target y --budget 30s --out runs/a
[search] rung 3 (30 ep): kept 6; best val=1.0000
dlnet: error: no permission for (runs): Permission denied
```
`doc/install.md` names the option only in its table of common errors and in the dashboard command.
Expected: Both `npx -y @winxkin/dlnet` (Podman mode) and the documented `podman run` commands work on a normal host directory, matching `scripts/test_container.py` line 111 and `doc/install.md` line 209 (`--userns=keep-id:uid=1000,gid=1000`).
Root cause: `Containerfile` was hardened to `USER 1000:1000` (and `doc/install.md` line 209 + `scripts/test_container.py` added `--userns=keep-id:uid=1000,gid=1000`), but `packaging/npm/bin/dlnet-mcp.js` (`plan()`) and the other `podman run` snippets in `README.md`, `Containerfile`, and `doc/install.md` were not updated. In rootless Podman, container UID 0 maps to the host user while container UID 1000 maps to a subordinate UID without write permission on `0755` host folders.
Suggested fix: In `packaging/npm/bin/dlnet-mcp.js`, add `"--userns=keep-id:uid=1000,gid=1000"` when `e === "podman"` on Linux (and update `packaging/npm/test/launcher.test.js` and `packaging/npm/README.md`). Add `--userns=keep-id:uid=1000,gid=1000` to the Linux rootless `podman run` commands in `README.md`, `Containerfile` header comments, and `doc/install.md` (§3 and §4).

## a6-install-02: `dlnet doctor` and `dlnet update` crash with unhandled tracebacks on HTML responses and interrupted HTTP streams (`IncompleteRead` / `BadStatusLine`)
Severity: medium
Affected: `dlnet/doctor.py` (`check_update`, lines 221–237), `dlnet/selfmanage.py` (`latest_release`, lines 242–264; `_download_and_apply`, lines 444–469), `dlnet/selfmanage_cli.py` (`run_update`, lines 85–99)
Impact:
1. If a captive portal, corporate proxy, or misconfigured mirror returns HTTP 200 HTML for `api.github.com`, `dlnet doctor` crashes with an unhandled `json.JSONDecodeError` traceback — aborting all remaining checks and violating `doctor.py`'s documented guarantee ("A check reports a problem, it never raises").
2. If the HTTP stream is interrupted mid-body (`http.client.IncompleteRead`) or returns a malformed status line (`http.client.BadStatusLine`), `dlnet doctor`, `dlnet update --check`, and `dlnet update --yes` (including interrupted chunked asset downloads) all crash with raw Python tracebacks. `latest_release()` also fails to fall back to `_latest_from_page()` when the API stream raises `IncompleteRead`.
Reproduction: Tested in `test_a6_install_02_doctor_and_update_handle_html_and_incomplete_http_streams` against a local loopback `http.server.HTTPServer` serving (a) HTTP 200 HTML, (b) truncated `Content-Length: 5000` JSON, (c) truncated chunked transfer encoding, and (d) `NOT_HTTP\r\n\r\n`.
Actual:
```text
doctor.check_update(html              ) RAISED JSONDecodeError: Expecting value: line 1 column 1 (char 0)
doctor.check_update(incomplete_json   ) RAISED IncompleteRead: IncompleteRead(21 bytes read, 4979 more expected)
update --check     (incomplete_json   ) RAISED IncompleteRead: IncompleteRead(21 bytes read, 4979 more expected)
doctor.check_update(incomplete_chunked) RAISED IncompleteRead: IncompleteRead(5 bytes read)
update --check     (incomplete_chunked) RAISED IncompleteRead: IncompleteRead(5 bytes read)
doctor.check_update(bad_status        ) RAISED BadStatusLine: NOT_HTTP
update --check     (bad_status        ) RAISED BadStatusLine: NOT_HTTP
update --yes       (incomplete_chunked) RAISED IncompleteRead: IncompleteRead(5 bytes read)
```
Expected: `doctor.check_update()` always returns a `warn` check with a fix hint and never raises; `dlnet update --check` / `--yes` exits 2 with a plain-English network error message ("the download stopped ... nothing was installed") and never prints a traceback; `latest_release()` falls back to `_latest_from_page()` when the API fails with `http.client.HTTPException`.
Root cause: `http.client.HTTPException` (parent of `IncompleteRead` and `BadStatusLine`) inherits from `Exception`, not `OSError`. Both `selfmanage.py` (`except OSError:`) and `selfmanage_cli.py` (`except (SelfManageError, OSError, ValueError, KeyError):`) and `doctor.py` (`except (OSError, SelfManageError):`) omit `http.client.HTTPException`, and `doctor.check_update()` additionally omits `ValueError` (`json.JSONDecodeError`).
Suggested fix: Catch `http.client.HTTPException` alongside `OSError` in `selfmanage.latest_release()`, `selfmanage._download_and_apply()`, `selfmanage.reason_of()`, `selfmanage_cli.run_update()`, and `doctor.check_update()`; also catch `ValueError` in `doctor.check_update()`.

## a6-install-03: `envsetup.setup()` leaves a stale `dlnet-env.json` marker active when re-installation or GPU verification fails (incomplete BUG-118 fix)
Severity: medium
Affected: `dlnet/envsetup.py` (`setup`, lines 361–382)
Impact: If `DLNET_ENV_DIR` already contains a `dlnet-env.json` marker from an earlier run and the user runs `dlnet env setup --wheel <tag>` (for example switching CUDA wheels after a driver update), `pip install --target <target> --upgrade` overwrites files in `target`. If `pip`, `probe_torch(target)`, or `_matmul(target)` then fails, `EnvError` is raised while the old `dlnet-env.json` remains in `target`, so `envsetup.activate()` keeps prepending the broken/unverified directory to `sys.path` on every subsequent DLNet invocation.
Reproduction: Run `test_a6_install_03_envsetup_unlinks_stale_marker_before_failed_reinstall` (pre-populate `DLNET_ENV_DIR/dlnet-env.json`, then call `envsetup.setup(wheel="cu134")` where `probe_torch()` reports `available=False`).
Actual:
```text
envsetup raised EnvError: torch 2.15.0+cu134 was installed but does not see the device (torch.cuda.is_available() is False)...
AssertionError: stale dlnet-env.json stayed active after failed re-setup
```
Expected: `dlnet-env.json` is unlinked before `pip install --target` mutates `target` (matching `dlnet/gpuenv.py` line 277: `marker.unlink(missing_ok=True)`), so a failed re-install or verification falls back cleanly to the base torch instead of activating a broken directory.
Root cause: The v2.19.1 fix for BUG-118 moved `(target / MARKER).write_text(...)` after `probe_torch()` and `_matmul()`, which prevents creating a marker on a fresh directory, but did not unlink a pre-existing marker before invoking `pip`.
Suggested fix: Call `(target / MARKER).unlink(missing_ok=True)` immediately before running `pip_cmd(pl, target)` in `dlnet/envsetup.py:setup()`.

## a6-install-04: `dlnet ui --port` and `dlnet serve --port` crash with unhandled `OverflowError` on out-of-range port numbers
Severity: medium
Affected: `dlnet/ports.py` (`in_use`, lines 22–26; `busy_message`, lines 60–67), `dlnet/ui_server.py` (`run`, line 319), `dlnet/mcp_http.py` (`run`, line 802)
Impact: Passing a negative port or a port above 65535 (e.g. `dlnet ui --port -1` or `dlnet serve --port 99999`) crashes with a raw `OverflowError` traceback and exit code 1 instead of a clean usage error (exit code 2).
Reproduction:
```bash
python3 -m dlnet ui --port 99999 --no-browser
python3 -m dlnet serve --port -1 --token t
```
Actual:
```text
  File "/src/dlnet/ui_server.py", line 319, in run
    if msg := ports.busy_message(args.port, "dlnet ui"):
  File "/src/dlnet/ports.py", line 63, in busy_message
    if not in_use(port):
  File "/src/dlnet/ports.py", line 26, in in_use
    return s.connect_ex(("127.0.0.1", port)) == 0
OverflowError: connect_ex(): port must be 0-65535.
```
Expected: A one-line usage error naming the valid port range (0–65535) and exit code 2, matching sibling command `dlnet ide start --port 99999` (which already handles this cleanly with exit code 2).
Root cause: `ui_server` and `mcp_http` define `--port` with `type=int` without range validation, and `ports.in_use()` passes `port` directly to `socket.connect_ex(("127.0.0.1", port))`.
Suggested fix: Add a `port_arg` argparse validator (checking `0 <= v <= 65535`) for `--port` in `ui_server.py`, `mcp_http.py`, `ide.py`, and `example_cli.py`, and guard `0 <= port <= 65535` in `ports.in_use()`.

## a6-install-05: Ctrl-C (`SIGINT`) during `dlnet selfcheck` or `dlnet doctor` returns bogus errors (exit 2 / exit 1) instead of exit 130
Severity: medium
Affected: `dlnet/cli.py` (`selfcheck`, lines 65–82), `dlnet/doctor.py` (`check_smoke`, lines 260–281)
Impact: Pressing Ctrl-C during the design phase of `dlnet selfcheck` prints a bogus `file not found: .../out/leaderboard.json [E-FILE-MISSING]` error and exits with code 2. Pressing Ctrl-C during the smoke check of `dlnet doctor` swallows `dlnet: interrupted` (because stderr is redirected) and prints `[fail] smoke design a 5 second design run failed (exit 130) / fix: run dlnet quickstart and read the error above / doctor: something needs fixing` with exit code 1.
Reproduction:
```bash
# Send SIGINT ~2.5s into `dlnet selfcheck` or `dlnet doctor --offline`
python3 -m dlnet selfcheck    # then press Ctrl-C
python3 -m dlnet doctor --offline  # then press Ctrl-C
```
Actual:
```text
# SIGINT selfcheck (rc=2):
dlnet: interrupted
dlnet: error: file not found: /tmp/tmp7l8rl840/out/leaderboard.json
  next: Check the path (relative to the current folder) and the spelling. [E-FILE-MISSING]

# SIGINT doctor --offline (rc=1):
[fail] smoke design   a 5 second design run failed (exit 130)
         fix: run `dlnet quickstart` and read the error above
doctor: something needs fixing (dlnet 2.19.1)
```
Expected: Both commands propagate Ctrl-C cleanly with `dlnet: interrupted` on stderr and exit code 130, matching `dlnet design`, `dlnet quickstart`, and `dlnet start` (BUG-005).
Root cause: `cli.main(["design", ...])` catches `KeyboardInterrupt` and returns `130` instead of re-raising. `selfcheck()` does not check `if rc != 0: return rc` before opening `out / "leaderboard.json"`, so it raises `FileNotFoundError`. `doctor.check_smoke()` redirects stderr to `io.StringIO()` and treats `rc == 130` as a normal smoke failure instead of raising `KeyboardInterrupt`.
Suggested fix: In `cli.py:selfcheck()`, return `rc` immediately when `rc == 130` (and treat any non-zero `rc` without crashing on a missing `leaderboard.json`). In `doctor.py:check_smoke()`, raise `KeyboardInterrupt` when `rc == 130` so the outer `cli.main()` prints `dlnet: interrupted` and exits 130.

## a6-install-07: `dlnet paper import` crashes with unhandled `JSONDecodeError` / `ValueError` tracebacks on malformed `--init-args` or `--dims`
Severity: medium
Affected: `dlnet/cli.py` (`_paper_import`, lines 110–112)
Impact: Passing invalid JSON to `--init-args` (e.g. `{bad`) or non-integer values to `--dims` (e.g. `a,b`) crashes `dlnet paper import` with raw Python tracebacks and exit code 1.
Reproduction:
```bash
python3 -m dlnet paper import --official-root /tmp --repo r --commit c --entry a.py:A --dims 3,8,8 --name N --out /tmp/c.yaml --classes 2 --init-args '{bad'
python3 -m dlnet paper import --official-root /tmp --repo r --commit c --entry a.py:A --dims a,b --name N --out /tmp/c.yaml --classes 2
```
Actual:
```text
# --init-args '{bad' (rc=1):
  File "/src/dlnet/cli.py", line 110, in _paper_import
    if json.loads(args.init_args):
json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)

# --dims a,b (rc=1):
  File "/src/dlnet/cli.py", line 112, in _paper_import
    dims = [int(x) for x in args.dims.split(",")]
ValueError: invalid literal for int() with base 10: 'a'
```
Expected: A one-line `CliError` with `error_id="E-OPTION-VALUE"` and exit code 2 (matching `doc/cli.md` exit code 2 for usage/input errors).
Root cause: `_paper_import()` parses `args.init_args` with `json.loads()` and `args.dims` with `int(x)` without catching `ValueError` / `JSONDecodeError` (and also parses `args.init_args` twice, without checking it is a JSON object).
Suggested fix: Wrap `json.loads(args.init_args)` (verifying `isinstance(..., dict)`) and `[int(x) for x in args.dims.split(",")]` (verifying positive ints) in `try/except ValueError` raising `CliError(..., EXIT_USAGE, error_id="E-OPTION-VALUE")`.

## a6-install-10: `gpuenv.state()` does not check `bin/` directory trust, so `dlnet doctor` and `dlnet env status` report GPU `ready` while `handover.maybe()` refuses it
Severity: medium
Affected: `dlnet/gpuenv.py` (`state`, lines 331–342), compared with `dlnet/handover.py` (`maybe`, lines 112–116)
Impact: If `~/.dlnet/gpu/bin` is world-writable or owned by another user, `handover.maybe()` refuses to hand over and prints `.../gpu/bin is writable by everybody: not using the GPU environment, running the bundled CPU program`. However, `gpuenv.state()` returns `"ready"`, so `dlnet env status` prints `ready: yes` and `dlnet doctor` prints `[ok] gpu environment ready`, giving contradictory diagnostics and hiding why commands run on CPU.
Reproduction: Run `test_a6_install_10_gpuenv_state_agrees_with_handover_on_world_writable_bin` (`chmod 0777 <DLNET_GPU_ENV>/bin`, then call `handover.maybe(["design"])` and `gpuenv.state()`).
Actual:
```text
handover.maybe stderr: 'dlnet: /tmp/.../gpu/bin is writable by everybody: not using the GPU environment, running the bundled CPU program'
gpuenv.state()['state']: 'ready'
```
Expected: `gpuenv.state()` checks the exact same trust boundary as `handover.maybe()` (`marker`, `python`, and `python.parent`) and reports `"broken"`, so `dlnet doctor` and `dlnet env status` agree with actual handover behavior.
Root cause: `handover.maybe()` line 112 checks `for path in (marker, python, python.parent): _untrusted(path)`, while `gpuenv.state()` line 337 checks only `trusted(vpy) or trusted(d / MARKER)` and omits `trusted(vpy.parent)`.
Suggested fix: Add `or trusted(vpy.parent)` to `gpuenv.state()` in `dlnet/gpuenv.py` line 337 (and also check `trusted(vpy.parent)` in `gpuenv.launcher()` if appropriate).

Worse case, reproduced: a GPU folder on a disk whose folders are all 0777 (the error message of `env setup` itself suggests "set DLNET_GPU_ENV to another disk"). `gpuenv.setup()` ends with success, and running it again repairs nothing:
```text
[env] ready: torch 2.15.0+cu134 on RTX in /tmp/c/gpu; dlnet now runs there ...
state= ready | handover: dlnet: /tmp/c/gpu/bin is writable by everybody: not using the GPU environment, running the bundled CPU program
```
So the user installs about 6 GB, is told it is ready, and every command runs on the CPU. `setup()` should check the same three paths before it reports `ready` (best before the download). The pip and probe steps were replaced by stubs here; the folder modes and the hand-over check are real.

## a6-install-14: `dlnet standalone <package>` makes DLNet refuse the package as modified
Severity: medium
Affected: `dlnet/standalone.py` (`write_package`, line 508, called by `convert`)
Impact: the documented command (user-guide section 8, `doc/cli.md`) rewrites `model.py` of a package and says it succeeded. After that `dlnet trials train`, `dlnet sweep run`, and everything else that calls `manifest.verify`, refuse the package.
Reproduction: `dlnet design --data data.csv --target y --budget 8s --out runs/b`, `dlnet trials train --package runs/b/top1_tr_resmlp ...` (works), `dlnet standalone runs/b/top1_tr_resmlp`, the same `trials train` again.
Actual:
```text
[standalone] runs/b/top1_tr_resmlp: model.py is plain PyTorch (identical to the searched network)      rc=0
dlnet trials: top1_tr_resmlp does not match its export manifest (model.py was modified): refusing to run it. Export the package again (dlnet design), or ...   rc=2
```
`sweep run` on the same package exits 1.
Expected: a package that DLNet itself converted stays usable.
Root cause: `convert` changes `model.py` and removes `zoo/`, but does not write `MANIFEST.sha256.json` again.
Suggested fix: in `convert`, call `manifest.verify(pkg)` before the change and `manifest.seal(pkg)` after it, only when a manifest exists (so a package that somebody else changed is not sealed by accident).

## a6-install-15: `dlnet uninstall --yes --json` and `dlnet update --yes --json` print text before the JSON
Severity: medium
Affected: `dlnet/selfmanage.py` (`run_visible`, used by `_run_all` and `_plan_tool_update`)
Impact: `--json` ("for scripts and AI") cannot be parsed whenever a package command really runs.
Reproduction: `dlnet uninstall --yes --json 2>/dev/null | head -4` in a container with a pip install.
Actual:
```text
Found existing installation: dlnet 2.19.1
Uninstalling dlnet-2.19.1:
  Successfully uninstalled dlnet-2.19.1
{
```
Expected: only JSON on stdout.
Root cause: the package manager inherits stdout.
Suggested fix: with `--json`, start the command with `stdout=sys.stderr`.

## a6-install-16: the documented Quadlet installation creates no `dlnet.service`
Severity: medium
Affected: `doc/install.md` line 222, `packaging/container/dlnet.container` header (lines 3-5)
Impact: whoever follows the systemd instructions gets "Unit dlnet.service not found".
Reproduction: copy the files the doc names and run the generator of podman 6.2.1 (Fedora container): `QUADLET_UNIT_DIRS=/q /usr/libexec/podman/quadlet -dryrun -user`.
Actual:
```text
quadlet-generator[36]: converting "dlnet.container": requested Quadlet source dlnet-colab.volume was not found
quadlet-generator[36]: processing encountered some errors
```
With `dlnet-colab.volume` copied as well, the service is generated.
Expected: the documented `cp` is enough.
Root cause: the unit got `Volume=dlnet-colab.volume:/colab:Z`, and the instructions were not updated. The unit header copies only `dlnet.container`, so it misses `dlnet-work.volume` too.
Suggested fix: copy `packaging/container/dlnet.container packaging/container/dlnet-*.volume` in both places.

## a6-install-08: `dlnet latex`, `dlnet notebook`, `dlnet standalone`, and `dlnet plot show` crash with unhandled `JSONDecodeError` tracebacks on corrupt run/package JSON
Severity: low
Affected: `dlnet/latex.py` (`write`, line 113), `dlnet/notebook/baselines.py` (`write`, line 466; `refresh_support`, line 543), `dlnet/standalone.py` (`convert`, line 519), `dlnet/toolbox/plot/run_data.py` (`load_run`, line 29)
Impact: If a run's `leaderboard.json` or a package's `config.yaml` is truncated or corrupted, `dlnet latex`, `dlnet notebook`, `dlnet standalone`, and `dlnet plot show` crash with raw `json.decoder.JSONDecodeError` tracebacks and exit code 1, whereas sibling commands (`dlnet novelty`, `dlnet study plan`) catch bad JSON and exit cleanly with code 2.
Reproduction:
```bash
mkdir -p /tmp/bad_run /tmp/bad_pkg
printf '{not valid json' > /tmp/bad_run/leaderboard.json
printf '{not valid json' > /tmp/bad_pkg/config.yaml
python3 -m dlnet latex /tmp/bad_run
python3 -m dlnet notebook /tmp/bad_run --data data.csv
python3 -m dlnet standalone /tmp/bad_pkg
python3 -m dlnet plot show ranking_bars --run /tmp/bad_run
```
Actual:
```text
  File "/src/dlnet/latex.py", line 113, in write
    board = json.loads(board_path.read_text(encoding="utf-8"))
json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)
```
(Same unhandled `JSONDecodeError` traceback in `notebook`, `standalone`, and `plot show`.)
Expected: A one-line error naming the unreadable file (`CliError`, exit code 2), matching `dlnet novelty` and `dlnet study plan`.
Root cause: Each of these four entry points calls `json.loads(...)` directly without catching `json.JSONDecodeError` / `ValueError` and converting it to `CliError`.
Suggested fix: Catch `(ValueError, KeyError)` when loading `leaderboard.json` / `config.yaml` in `latex.write()`, `notebook/baselines.py`, `standalone.convert()`, and `toolbox/plot/run_data.py`, raising `CliError` (exit 2) naming the corrupt file.

## a6-install-09: Piping long CLI output (`dlnet toolbox list | head -n 1`) crashes with an unhandled `BrokenPipeError` traceback
Severity: low
Affected: `dlnet/cli.py` (`main`, lines 553–593)
Impact: Piping a command whose stdout exceeds the OS pipe buffer (64 KiB on Linux — e.g. `dlnet toolbox list`, `dlnet zoo --json`) into `head`, `grep -q`, or `less` prints an unhandled `BrokenPipeError` Python traceback to stderr.
Reproduction:
```bash
bash -o pipefail -c 'python3 -m dlnet toolbox list | head -n 1'
```
Actual:
```text
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/src/dlnet/__main__.py", line 3, in <module>
    raise SystemExit(main())
  File "/src/dlnet/cli.py", line 556, in main
    ...
BrokenPipeError: [Errno 32] Broken pipe
```
Expected: Silent clean exit (no traceback on stderr), as standard Unix CLI tools behave when downstream closes the pipe.
Root cause: `cli.main()` catches `KeyboardInterrupt` and `DISK_ERRNOS` `OSError`s, but does not catch `BrokenPipeError` (nor flush/silence stdout before interpreter shutdown).
Suggested fix: Catch `BrokenPipeError` in `dlnet/cli.py:main()` (and flush `sys.stdout` inside the `try` block, redirecting `sys.stdout` to `os.devnull` on `BrokenPipeError` to suppress Python's shutdown `Exception ignored` warning, returning `141` or `0` cleanly).

## a6-install-11: `dlnet/skills/dlnet-hsi-super-resolution/SKILL.md` falsely states that HSI-SR fusion (`--task fusion`) is not built yet
Severity: low
Affected: `dlnet/skills/dlnet-hsi-super-resolution/SKILL.md` (lines 3, 36)
Impact: The shipped skill tells AI agents (Claude Code, Codex, Antigravity) both in its frontmatter `description` and in section 4: `"design does not search them: the fusion data protocol is not built. Do not claim a fusion result from a design run on a single cube."` Agents relying on this skill will refuse or misdirect users asking for LR-HSI + HR-MSI fusion designs, even though `dlnet design --plugin hsi_sr --task fusion --msi-bands 4` has been implemented since v2.6.0 and is documented in `README.md` (line 122) and `doc/user-guide.md` (lines 136, 146).
Reproduction:
```bash
# 1. Confirm the skill text claims fusion is unbuilt:
grep -n "not built" dlnet/skills/dlnet-hsi-super-resolution/SKILL.md
# 2. Confirm `dlnet design --plugin hsi_sr --task fusion` actually runs end-to-end:
python3 -m dlnet design --data cube.npz --plugin hsi_sr --task fusion --scale 2 --sr-patch 16 --msi-bands 4 --budget 10ep --per-family 1 --zoo 1 --evolve 0 --topk 1 --out fusion_run
```
Actual:
```text
# grep:
3:description: ... including that fusion data is not built yet.
36:4. **Fusion** ... **`design` does not search them: the fusion data protocol is not built.** Do not claim a fusion result from a design run on a single cube.

# dlnet design --plugin hsi_sr --task fusion:
rc=0, top_k: [('top1_fusion_attn', 12.62742)]
```
Expected: `SKILL.md` matches the v2.6.0+ implementation, `README.md`, and `doc/user-guide.md`, documenting `--task fusion`, `--msi-bands`, `--msi-response`, and the honest caveat that the MSI is simulated.
Root cause: `dlnet-hsi-super-resolution/SKILL.md` was written before `--task fusion` landed and was not updated when fusion was added. (`dlnet-pick-data-and-plugin/SKILL.md` line 37 similarly still says "the default pixel split leaks space" even though `--split auto` defaults to `block` when `--patch > 1` since v2.10.0.)
Suggested fix: Update `dlnet/skills/dlnet-hsi-super-resolution/SKILL.md` to describe `--task fusion` accurately (and update line 37 of `dlnet/skills/dlnet-pick-data-and-plugin/SKILL.md` to reflect `--split auto`).

## a6-install-12: `dlnet completion bash|zsh|fish` omits all flags (except `-h`) for `ui`, `serve`, and `mcp`
Severity: low
Affected: `dlnet/cli_tools.py` (`completion_script`, lines 191–211)
Impact: Shell tab-completion generated by `dlnet completion bash`, `dlnet completion zsh`, and `dlnet completion fish` completes only `-h` for `dlnet ui`, `dlnet serve`, and `dlnet mcp`, omitting all real flags (`--port`, `--workspace`, `--bind`, `--no-browser`, `--stdio`, `--token`, `--host`, `--url`, etc.).
Reproduction:
```bash
python3 -m dlnet completion bash | grep -E '^\s*(ui|serve|mcp)\)'
python3 -m dlnet completion zsh  | grep -E '^\s*(ui|serve|mcp)\)'
python3 -m dlnet completion fish | grep -E "__fish_seen_subcommand_from (ui|serve|mcp)'"
```
Actual:
```text
# bash:
    serve) opts="-h" ;;
    mcp) opts="-h" ;;
    ui) opts="-h" ;;
```
Expected: Tab-completion for `ui`, `serve`, and `mcp` includes every option defined on their parsers (`--port`, `--workspace`, `--stdio`, etc.).
Root cause: `cli_tools.completion_script()` reads from `cli_schema.commands()`, which intentionally omits `"options"` for `MANAGED` commands (`ui`, `serve`, `mcp`, `run-script`) so the dashboard does not draw generic forms for them.
Suggested fix: Have `completion_script()` read options directly from `cli.build_parser()` subparsers (or pass an `include_managed=True` flag to `cli_schema.commands()`), so shell completion covers every CLI command regardless of dashboard form policy.

Also seen: the bash function is registered with `complete -F _dlnet dlnet` without `-o default`, so `dlnet design --data da<TAB>` offers nothing although `data.csv` exists. Without the script bash completes the file name.

## a6-install-13: `dlnet uninstall --yes` reports `[done ] remove-empty-dir: ~/.dlnet` even when `~/.dlnet` is non-empty and still exists
Severity: low
Affected: `dlnet/selfmanage.py` (`uninstall`, lines 682–685)
Impact: When a user runs `dlnet uninstall --yes` without `--purge-env` while `~/.dlnet/env` or `~/.dlnet/gpu` exists, `~/.dlnet` is not empty and is not deleted, yet `uninstall()` marks `remove-empty-dir` as `done=True` and prints `[done ] remove-empty-dir: /home/<user>/.dlnet` (and `"done": true` in `--json`), misleading the user and scripts into believing `~/.dlnet` was removed.
Reproduction: Run `test_a6_install_13_uninstall_does_not_report_done_for_non_empty_dot_dlnet` (create `~/.dlnet/env/dlnet-env.json`, then run `selfmanage.uninstall(yes=True, keep_clients=True, purge_env=False)`).
Actual:
```text
step: [{'action': 'remove-empty-dir', 'target': '/tmp/.../home/.dlnet', 'done': True}]
(home / ".dlnet").exists() == True
```
Expected: Either omit `remove-empty-dir` / record it as a `note` ("not empty, kept") when `~/.dlnet` still contains files, or set `done=False` unless `home_dir.rmdir()` actually removed the directory.
Root cause: `selfmanage.py` lines 683–685 pass `lambda: home_dir.rmdir() if not any(home_dir.iterdir()) else None` to `steps.run()`. Because the `else None` branch returns without raising, `_Steps.run()` unconditionally sets `s["done"] = True`.
Suggested fix: In `_Steps.run()` or `uninstall()`, only record `done=True` when `home_dir` was actually removed (or check `not any(home_dir.iterdir())` after the earlier deletion steps and emit `steps.note("keep-dir", str(home_dir), note="not empty, kept")` otherwise).

This is the normal case for anybody who made a project: `~/.dlnet/projects.json` stays (seen in a real `dlnet ui` + `dlnet project new` + `dlnet uninstall --yes` run), and no line of the output mentions the file.

## a6-install-17: `dlnet env setup` in an environment without pip blames the wheel index
Severity: low
Affected: `dlnet/envsetup.py` (`setup`, the `--dry-run` check; `pip_cmd`)
Impact: environments of `uv venv` / `uv tool install` (an install kind DLNet supports) have no pip. The user is told that the index lacks the wheel and to try another `--wheel`, which can never help.
Reproduction: a venv made with `--without-pip`, a fake `nvidia-smi` that reports CUDA 13.5, `python -m dlnet env setup`.
Actual:
```text
dlnet env: the index https://download.pytorch.org/whl/cu134 does not offer torch==2.15.0 for this machine (/tmp/nopip/bin/python: No module named pip); try --wheel with another build
```
Expected: a message that pip is missing and how to get it (`python -m ensurepip`, or `uv pip install --target`).
Root cause: every non-zero exit of the check is read as "the index does not offer it".
Suggested fix: test for pip first. `uninstall` of the kind `pip` also runs `python -m pip` and fails there.

## a6-install-18: a cut download is reported as `sha256 mismatch`
Severity: low
Affected: `dlnet/netutil.py` (`download`), `dlnet/selfmanage.py` (`_download_and_apply`)
Impact: when the connection closes before `Content-Length` bytes arrived, the user reads a message that looks like a tampered release, not the intended "the download stopped ... run it again". Nothing is installed and the temporary folder is removed.
Reproduction: a loopback server that announces 300000 bytes and sends 100000, `dlnet update --yes`.
Actual: `dlnet update: sha256 mismatch for DLNet-9.9.9-linux-x64.rpm: expected 29927e27..., got d69e6898...` (rc 2)
Expected: the "download stopped" message that already exists for other network errors.
Root cause: `HTTPResponse.read(n)` returns the short data without an error, and `download` never compares `got` with `Content-Length`.
Suggested fix: compare them before the hash and raise an `OSError` that `reason_of` knows.

## Checked and fine

Items marked (2) were run by the second hunter; the others come from the first hunter and were not run again.

- (2) **Documented commands in a fresh container** (package installed with pip, small budgets): `design` for tabular, HSI block split, images and masks; `plan`, `latex`, `notebook`, `novelty`, `plot show`, `study plan|ablate|list|motifs`, `benchmark --template|check|run`, `pack` (run, study, benchmark), `pack verify`, `reproduce.py`, `sweep plan`, `trials train|list`, `run-script train.py`, `predict.py`, `--export model.pt2`, the package tests, `advise`, `--meta-store`, `unfold`, `gan`, `skills install|uninstall`, `mcp register`, `example list|open|data|check|run`, `vendor add|sync|check`, `project new`, `mlflow set|status|sync|off`, `update --check`, `uninstall`: no traceback. The only wrong results are the findings above. `pack verify` with exit 3 is the documented INCOMPLETE result.
- (2) **Update with a fake server**: wrong hash, missing checksum entry, older release: refused, nothing run, no temporary folder left; a good file runs `dnf upgrade -y <file>`.
- (2) **Uninstall with a running dashboard**: the server stops, its state file does not come back, the client entry is removed.
- (2) **deb and rpm scripts** with a dummy payload (Debian 12 `dpkg`, Fedora `dnf` with rpm 6.1): install, upgrade, remove; `/usr/bin/dlnet` survives the upgrade, goes away on removal, and no old file stays. Plain `rpm -i` refuses the unsigned package on rpm 6; `dnf`, the documented way, installs it.
- (2) **GPU, RTX 3060 in `ai-agents`**, temporary HOME: one tabular and one HSI design (`cuda`, bfloat16), then `train.py`, `dlnet run-script train.py`, the package tests and `predict.py` of each Top-1: all exit 0, no device or dtype error.
- **v2.19.1 BUG-117 (`dlnet/gpuenv.py`)**: Verified the fix for missing/dangling `bin/python` when `{"step": "venv"}` is in `done`; fresh rebuild and resume paths work cleanly. (Related trust discrepancy found as `a6-install-10`.)
- **v2.19.1 BUG-118 (`dlnet/envsetup.py`)**: Verified fresh-directory failure does not write `dlnet-env.json` and `_matmul() == False` raises `EnvError`. (Related stale-marker sibling bug found as `a6-install-03`.)
- **GPU execution on RTX 3060 in Toolbx `ai-agents` (released `dlnet 2.19.1` RPM + `/home/win/.dlnet/gpu`, isolated `HOME` / `DLNET_WORKSPACE` / `DLNET_NOVELTY_HOME` in `/tmp`)**:
  - `dlnet env status --json` and `dlnet doctor --no-smoke --offline`: reported `ready: true`, `torch 2.15.0+cu134`, `NVIDIA GeForce RTX 3060`, `doctor: all good (dlnet 2.19.1)`.
  - Tabular GPU design (`--device cuda --amp auto` [bfloat16], 82 candidates across all tabular families including `tabm_packed`, `ft_transformer`, `realmlp`, `moe_mlp`, `resmlp`, `tide_mlp`, `tt_resmlp`, `tr_resmlp`, `fm_mlp`, zoo): exit 0, `failed_candidates: None`, `failed_runs: None`, zero device/dtype errors.
  - Tabular GPU design (`--device cuda --amp fp16`, 10 candidates): exit 0, `failed_candidates: None`, `failed_runs: None`.
  - HSI GPU design (`--plugin hsi --split block --patch 7 --pca 16 --device cuda`, all 29 HSI families including 3D/5D-weight models `cnn3d`, `hybridsn`, `ssrn`, `ssftt`, `fahm`, `vmamba`, `vim_hsi`, `spectralformer`, `spectral_moe`, `mambahsi`, `mambahsi_plus`, `fno2d`, `afno2d`, `gfnet2d`, `ffc2d`, `fcanet2d`, `fourier_ss`, `spec_fft2d`, `tucker_cnn2d`, zoo) tested under BOTH `--amp bf16` and `--amp fp16`: exit 0, `failed_candidates: None`, `failed_runs: None`, zero device/dtype errors.
- **All 45 CLI subcommands with no arguments**: Checked every subcommand; all return clean usage/error messages (exit 2) or expected output (exit 0), with zero tracebacks.
- **`--json` validity across subcommands**: Checked `benchmark list`, `colab status`, `doctor`, `env scan|plan|status|setup --dry-run`, `example list`, `ide status`, `info`, `mlflow status`, `paper check`, `plot list`, `plugins`, `project list`, `skills list`, `start --json`, `study motifs`, `sweep list`, `toolbox list`, `trials list`, `uninstall --dry-run`, `vendor check`, `zoo`; stdout was valid JSON on every success (and clean stderr on failure).
- **Read-only directory handling (tested as non-root UID 65534 against `0555` root-owned directories)**: `design`, `plan --save`, `quickstart`, `start`, `latex`, `notebook`, `plot show --out`, `skills install --dest`, `example open --to`, `project new --dest`, `pack --out`, `paper build --out`, `mlflow set`, `trials train` all exited non-zero (1 or 2) with one-line `E-DISK-WRITE` / `E-PATH-REFUSED` errors and zero tracebacks.
- **Paths with spaces**: `dlnet start` and `dlnet quickstart` ran cleanly on paths with spaces (`my space folder/my data.csv`, `my out dir`), and all printed `next:` commands properly shell-quoted paths with spaces (`command_line()`).
- **SIGINT (Ctrl-C) during `dlnet design`**: Cleanly printed `dlnet: interrupted` and exited 130 (BUG-005 holds).
- **Documented journeys in `README.md` and `doc/user-guide.md`**: `unfold`, `gan`, `toolbox list|doc|search` (both `hsi` and `nn`), `benchmark --template tabular|image|hsi|series`, `example list|show|open|check`, `project new` (`bare` and `research --git`), `vendor add|check`, `plot list|show`, `advise`, `novelty`, `study plan`, `latex`, `notebook`, `design --plugin hsi_sr --task fusion` all worked as documented.
- **Linux RPM/DEB maintainer scripts (`packaging/linux/dlnet.spec.in`, `control`, `postinst`, `prerm`, `macos/postinstall`)**: Verified upgrade vs erase guards (`$1 = "0"` in RPM `%preun`, `remove|purge` in DEB `prerm`) properly preserve `/usr/bin/dlnet` on upgrade and remove it on erase without touching user home directories.
- **Shell syntax of `dlnet completion bash`**: Verified with `bash -n` (exit 0).
- **Version comparison & downgrade refusal (`selfmanage.compare` / `update`)**: Verified downgrade (`ahead`), equal (`current`), prerelease refusal, and SHA-256 mismatch cleanup work as documented.

## Not reproduced

- **Windows Inno Setup upgrade stale files (`packaging/windows/dlnet.iss`)**: `dlnet.iss` installs PyInstaller files into `{app}` with `ignoreversion recursesubdirs createallsubdirs` and has no `[InstallDelete]` section, so files removed between releases inside `{app}\_internal\` could remain after an in-place upgrade. Could not reproduce because no Windows host / Inno Setup compiler is available here.
- **Non-root `dlnet selfmanage` with missing `sudo` on RPM/DEB**: Already covered by BUG-010 and `test_selfmanage.py::test_bug_010_is_not_reproducible_on_the_current_code`.

## Not covered

- Real Windows installer (`DLNet-2.19.1-windows-x64-setup.exe`), Windows `unins000.exe`, PowerShell `scripts/setup_env.ps1`, and Windows `dlnet/handover.py:_run_windows` path (Linux host only).
- Real macOS `.pkg` postinstall and Apple MPS paths (Linux host only).
- Live network installs of `scripts/setup_env.sh`, PyPI/PyTorch wheel downloads, and install of the real rpm/deb in a fresh container (only the scripts with a dummy payload) (kept offline/local per bug-hunt protocol).
- Live Google Colab (`dlnet colab`) and real `claude`/`codex`/`agy` interactive `dlnet chat` turns.
- `image_reconstruction`, graph, interaction, `hsi_sr` and series commands of the user guide were not run by the second hunter.
