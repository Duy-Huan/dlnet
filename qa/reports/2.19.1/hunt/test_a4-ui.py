"""Failing reproduction tests for DLNet 2.19.1 bug hunt area `a4-ui` (Dashboard, chat and IDE).

Every test fails on commit 92a8715 (v2.19.1) because of the corresponding bug in
`qa/reports/2.19.1/hunt/a4-ui.md`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dlnet import cli_schema, ide, mcp_tools, start_flow, ui_app, ui_server
from dlnet.chat import cli as chat_cli
from dlnet.chat import mcp_wiring, runner, usage
from dlnet.chat.store import ChatStore
from dlnet.ui_state import mcp_settings

ROOT = Path(__file__).resolve().parents[4]
UI_JS = ROOT / "dlnet" / "ui" / "js"


def _write_fake_server(
    bin_dir: Path, name: str, pids_file: Path | None = None, delay: float = 0.0
) -> Path:
    script = bin_dir / name
    pid_log = (
        f'with open({str(pids_file)!r}, "a", encoding="utf-8") as fh:\n'
        f'    fh.write(f"{{os.getpid()}}\\n")\n'
        if pids_file is not None
        else ""
    )
    if name == "openvscode-server":
        port_expr = 'int(sys.argv[sys.argv.index("--port") + 1])'
    else:
        port_expr = 'int(sys.argv[sys.argv.index("--bind-addr") + 1].split(":")[1])'
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, socket, sys, time\n"
        f"{pid_log}"
        f"port = {port_expr}\n"
        f"time.sleep({delay})\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        's.bind(("127.0.0.1", port))\n'
        "s.listen(5)\n"
        "while True:\n"
        "    time.sleep(1)\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


# ---------------------------------------------------------------------------- High


def test_a4_ui_01_examples_browse_does_not_overwrite_open_dialog_or_leak_keydown():
    """Was: clicking Browse inside the Open Example modal calls pickPath() -> dialog(),
    overwriting the single #modal element, destroying the Open Example form and leaking
    a document-level keydown listener that permanently swallows Tab across the dashboard."""
    examples_src = (UI_JS / "pages" / "examples.js").read_text(encoding="utf-8")
    components_src = (UI_JS / "components.js").read_text(encoding="utf-8")
    dialog_fn = components_src[
        components_src.index("export function dialog") : components_src.index(
            "export function pickPath"
        )
    ]
    calls_pick_inside_dialog = (
        "pickPath(" in examples_src and "const close = dialog(" in examples_src
    )
    overwrites_single_modal = (
        "m.replaceChildren(box)" in dialog_fn and "m.replaceChildren();" in dialog_fn
    )
    assert not (calls_pick_inside_dialog and overwrites_single_modal), (
        "examples.js calls pickPath() inside openDialog() while components.js dialog() "
        "overwrites the single #modal with m.replaceChildren(box) and clears it on close, "
        "destroying openDialog and leaking its keydown focus-trap listener"
    )


def test_a4_ui_02_colab_trial_and_sweep_ui_sends_upload_confirmation(tmp_path):
    """Was: New Trial (lab.js) and New Sweep (lab_sweeps.js) on Google Colab omit
    confirm_upload=true, so dlnet_train/dlnet_sweep return confirmation_required and
    start nothing while the UI closes the modal and toasts 'started'."""
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    (ws / "data" / "x.csv").write_text("a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n", encoding="utf-8")
    pkg = ws / "runs" / "r1" / "top1_mlp"
    pkg.mkdir(parents=True)
    (pkg / "train.py").write_text('print("ok")\n', encoding="utf-8")
    (pkg / "model.py").write_text("x = 1\n", encoding="utf-8")
    (pkg / "config.yaml").write_text("family: mlp\ntask: classification\n", encoding="utf-8")

    # Confirm the backend refuses Colab start without confirm_upload=True.
    svc = mcp_tools.Service(str(ws))
    try:
        r_train = svc.call(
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
        r_sweep = svc.call(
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
    finally:
        svc.close()
    assert r_train["status"] == "confirmation_required" and r_train["started"] is False
    assert r_sweep["status"] == "confirmation_required" and r_sweep["started"] is False

    # The UI callers must therefore send confirm_upload or handle confirmation_required.
    lab_src = (UI_JS / "pages" / "lab.js").read_text(encoding="utf-8")
    sweeps_src = (UI_JS / "pages" / "lab_sweeps.js").read_text(encoding="utf-8")
    assert "confirm_upload" in lab_src or "confirmation_required" in lab_src, (
        "lab.js starts Colab dlnet_train without confirm_upload and ignores confirmation_required"
    )
    assert "confirm_upload" in sweeps_src or "confirmation_required" in sweeps_src, (
        "lab_sweeps.js starts Colab dlnet_sweep without confirm_upload and ignores confirmation_required"
    )


def test_a4_ui_03_chat_cancel_kills_surviving_grandchild_holding_pipes(tmp_path, monkeypatch):
    """Was: Turn._kill() checks proc.poll() is None before calling os.killpg(), so when
    an agent CLI exits while a grandchild still holds stdout/stderr open, the turn hangs
    forever and cancel_turn() fails to terminate the process group."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gp_file = tmp_path / "grandchild.pid"
    fake_cl = bin_dir / "claude"
    fake_cl.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        f'subprocess.Popen([sys.executable, "-c", "import os, time; '
        f"open({str(gp_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)\"])\n"
        'print(json.dumps({"type": "result", "result": "done"}), flush=True)\n'
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_cl.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    store = ChatStore(tmp_path / "ws")
    session = store.create(provider="claude")
    turn = runner.start_turn(store, session.uid, "hello", timeout=10)
    try:
        for _ in range(40):
            if gp_file.exists() and turn._proc is not None and turn._proc.poll() is not None:
                break
            time.sleep(0.05)
        assert gp_file.exists(), "fake claude did not spawn grandchild"
        assert turn._proc is not None and turn._proc.poll() == 0
        runner.cancel_turn(session.uid)
        assert turn.wait(1.5), "cancel_turn() left the turn hung and grandchild alive"
    finally:
        if gp_file.exists():
            with contextlib.suppress(OSError, ValueError):
                os.kill(int(gp_file.read_text(encoding="utf-8").strip()), signal.SIGKILL)
        turn.wait(2.0)


def test_a4_ui_04_claude_deny_rules_block_grep_on_private_files_and_hidden_writes():
    """Was: runner.deny_rules() omits Grep(<private>) even though Grep is enabled in
    approve_safe/accept_edits, allowing Claude to read jobs/ide.token and jobs/dashboard.json,
    and omits Edit/Write rules for hidden executable folders (.git, .claude, .env)."""
    wiring = mcp_wiring.Wiring(
        "claude",
        args=["--mcp-config", "/tmp/m.json"],
        allowed_tools=["mcp__dlnet__dlnet_info"],
        wired=True,
    )
    argv = runner.build_commands(
        "claude",
        "inspect workspace",
        session_uid="0" * 32,
        model=None,
        permission="accept_edits",
        effort=None,
        native_id="",
        wiring=wiring,
    )[0]
    tools = argv[argv.index("--tools") + 1].split(",")
    deny = set(argv[argv.index("--disallowedTools") + 1].split(","))
    assert "Grep" in tools
    assert "Grep(jobs/ide.token)" in deny
    assert "Grep(jobs/dashboard.json)" in deny
    assert "Write(.git/**)" in deny
    assert "Write(.claude/**)" in deny


def test_a4_ui_05_cli_schema_supports_boolean_optional_action_mlflow_model():
    """Was: cli_schema classifies argparse.BooleanOptionalAction (mlflow --model/--no-model)
    as kind='str' with flag='--no-model', so argv() crashes on True and drops False."""
    mlflow_cmd = next(c for c in cli_schema.commands() if c["name"] == "mlflow")
    model_opt = next(o for o in mlflow_cmd["options"] if o["dest"] == "model")
    assert model_opt["kind"] != "str", f"BooleanOptionalAction misclassified as {model_opt}"
    assert "--model" in cli_schema.argv("mlflow", {"action": "set", "model": True})
    assert "--no-model" in cli_schema.argv("mlflow", {"action": "set", "model": False})


def test_a4_ui_06_forms_parse_command_and_run_option_of_handle_flag_equals_value():
    """Was: cli_schema.argv() emits '--flag=value' (e.g. --budget=5m, --data=data/x.csv),
    but forms.js parseCommand() and run.js optionOf() only match space-separated '--flag value',
    silently losing all settings on 'Start again with these settings' and hiding live ETA."""
    argv = cli_schema.argv(
        "design",
        {"data": "data/normal.csv", "target": "y", "budget": "5m", "topk": 2, "seed": 42},
    )
    assert "--budget=5m" in argv and "--data=data/normal.csv" in argv
    forms_src = (UI_JS / "forms.js").read_text(encoding="utf-8")
    parse_fn = forms_src[forms_src.index("export function parseCommand") :]
    assert '"="' in parse_fn or "'='" in parse_fn, (
        "forms.js parseCommand() never splits '--flag=value' tokens on '='"
    )
    run_src = (UI_JS / "pages" / "run.js").read_text(encoding="utf-8")
    opt_fn = run_src[run_src.index("function optionOf") : run_src.index("function optionOf") + 250]
    assert '"="' in opt_fn or "'='" in opt_fn, (
        "run.js optionOf() never parses '--flag=value' tokens on '='"
    )


def test_a4_ui_07_workspace_switch_stops_previous_ide_and_mcp_servers(tmp_path, monkeypatch):
    """Was: App.open(ws2) does not stop the running IDE server or MCP server of ws1,
    leaving ws1's IDE leaked even after shutdown and ws1's MCP serving ws1 files on ws2."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_fake_server(bin_dir, "openvscode-server")
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    ws1, ws2 = tmp_path / "ws1", tmp_path / "ws2"
    (ws1 / "data").mkdir(parents=True)
    (ws2 / "data").mkdir(parents=True)
    (ws1 / "data" / "from_ws1.csv").write_text("a,y\n1,0\n", encoding="utf-8")
    (ws2 / "data" / "from_ws2.csv").write_text("a,y\n1,0\n", encoding="utf-8")

    app = ui_app.App(ws1, 8780)
    try:
        app.ide_start({})
        assert ide.status(ws1)["running"] is True
        cfg = {**mcp_settings(), "port": 18785}
        app.mcp.start(ws1, cfg)
        assert app.mcp.running() is True

        app.open(ws2)
        # Simulate ui_server.run() cleanup on shutdown
        if app._ide_started:
            app.ide_stop()

        assert ide.status(ws1)["running"] is False, "ws1 IDE server leaked across workspace switch"
        if app.mcp.running():
            files = [e["path"] for e in app.mcp.call("dlnet_files", {"folder": "data"})["entries"]]
            assert "data/from_ws1.csv" not in files, (
                f"MCP server still serves old workspace ws1 after switching to ws2: {files}"
            )
    finally:
        ide.stop(ws1)
        ide.stop(ws2)
        app.mcp.stop()
        app.svc.close()


def test_a4_ui_08_ide_start_concurrent_calls_do_not_orphan_process(tmp_path, monkeypatch):
    """Was: concurrent ide.start() calls have no lock, so both spawn openvscode-server
    and the second overwrites ide.json, permanently orphaning the first process."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pids_file = tmp_path / "spawned.pids"
    _write_fake_server(bin_dir, "openvscode-server", pids_file=pids_file, delay=0.3)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    ws = tmp_path / "ws"
    ws.mkdir()
    spawned: list[int] = []
    try:
        res: list[dict] = []
        errs: list[Exception] = []

        def launch(delay: float) -> None:
            time.sleep(delay)
            try:
                res.append(ide.start(ws, port=0, timeout=5.0))
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        t1 = threading.Thread(target=launch, args=(0.0,))
        t2 = threading.Thread(target=launch, args=(0.1,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        spawned = [int(x) for x in pids_file.read_text(encoding="utf-8").splitlines() if x.strip()]
        ide.stop(ws)
        time.sleep(0.2)
        alive = []
        for pid in spawned:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, os.WNOHANG)
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except ProcessLookupError:
                pass
        assert len(spawned) == 1 and not alive and not errs, (
            f"concurrent ide.start() spawned {spawned}, left orphaned PIDs {alive}, errs={errs}"
        )
    finally:
        ide.stop(ws)
        for pid in spawned:
            with contextlib.suppress(OSError):
                os.killpg(pid, signal.SIGKILL)


def test_a4_ui_09_start_flow_run_concurrent_double_click_starts_only_one_job(tmp_path, monkeypatch):
    """Was: start_flow.run() checks _latest(app) without a lock before running doctor
    checks, so a double-click submits two simultaneous first-run design jobs."""
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    (ws / "data" / "x.csv").write_text(
        "f1,f2,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n2,3,0\n4,5,1\n6,7,0\n8,9,1\n",
        encoding="utf-8",
    )
    app = ui_app.App(ws, 8780)
    results: list[dict] = []
    errors: list[Exception] = []
    real_health = start_flow.start.health
    entered = threading.Barrier(2, timeout=5)

    def slow_health():
        # Both requests pass `_latest(app)` and enter `start.health()` concurrently
        with contextlib.suppress(threading.BrokenBarrierError):
            entered.wait()
        return real_health()

    monkeypatch.setattr(start_flow.start, "health", slow_health)

    def submit() -> None:
        try:
            results.append(
                start_flow.run(app, {"data": "data/x.csv", "target": "y", "budget": "5s"})
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        t1 = threading.Thread(target=submit)
        t2 = threading.Thread(target=submit)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert (
            len(results) == 1
            and len(errors) == 1
            and getattr(errors[0], "error_id", None) == "E-FIRST-RUN-BUSY"
        ), (
            f"expected 1 started job and 1 E-FIRST-RUN-BUSY error, got {len(results)} jobs and errors={errors}"
        )
    finally:
        for r in results:
            with contextlib.suppress(Exception):
                app.cancel(r["job_id"])
        app.svc.close()


# ---------------------------------------------------------------------------- Medium


def test_a4_ui_10_code_server_status_or_url_exposes_password_for_login(tmp_path, monkeypatch):
    """Was: ide.start() sets a random PASSWORD for code-server in jobs/ide.token (blocked
    by Workspace.PRIVATE), and neither ide.status(include_token=True) nor ide.url() returns
    it, so dashboard users cannot log into code-server."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_fake_server(bin_dir, "code-server")
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    ws = tmp_path / "ws"
    ws.mkdir()
    try:
        st = ide.start(ws, port=0, timeout=5.0)
        token = ide.token_path(ws).read_text(encoding="utf-8").strip()
        assert token in json.dumps(st) or token in ide.url(ws), (
            f"code-server password is never exposed in status() or url(): {st}"
        )
    finally:
        ide.stop(ws)


def test_a4_ui_11_chat_runner_token_counts_match_usage_module():
    """Was: runner._tokens() double-counts cached_input_tokens for Codex (input_tokens
    already includes them) and drops cache_creation_input_tokens for Claude, contradicting
    dlnet/chat/usage.py."""
    codex_raw = {
        "type": "turn.completed",
        "usage": {"input_tokens": 1000, "cached_input_tokens": 800, "output_tokens": 100},
    }
    codex_runner_ev = runner.CodexParser().feed(json.dumps(codex_raw))[0]
    codex_usage = usage.turn_tokens("codex", [codex_raw])
    assert codex_usage is not None
    assert codex_runner_ev["context_tokens"] == codex_usage["context_tokens"]

    claude_raw = {
        "type": "result",
        "result": "ok",
        "usage": {
            "input_tokens": 100,
            "cache_read_input_tokens": 500,
            "cache_creation_input_tokens": 400,
            "output_tokens": 50,
        },
    }
    claude_runner_ev = runner.ClaudeParser().feed(json.dumps(claude_raw))[0]
    claude_usage = usage.turn_tokens("claude", [claude_raw])
    assert claude_usage is not None
    assert claude_runner_ev["context_tokens"] == claude_usage["context_tokens"]


def test_a4_ui_12_chat_runner_clears_active_turn_when_session_deleted_mid_turn(
    tmp_path, monkeypatch
):
    """Was: deleting a chat while a turn is running causes Turn._close() to raise
    ChatNotFound before deleting _ACTIVE[uid], leaking the Turn in _ACTIVE forever."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_cl = bin_dir / "claude"
    fake_cl.write_text(
        f"#!{sys.executable}\n"
        "import json, time\n"
        "time.sleep(0.3)\n"
        'print(json.dumps({"type": "result", "result": "hello"}), flush=True)\n',
        encoding="utf-8",
    )
    fake_cl.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))

    store = ChatStore(tmp_path / "ws")
    session = store.create(provider="claude")
    turn = runner.start_turn(store, session.uid, "hi", timeout=10)
    try:
        turn.wait_started(2.0)
        store.delete(session.uid)
        turn.wait(3.0)
        assert runner.active_turn(session.uid) is None, (
            "deleted session's Turn leaked permanently in runner._ACTIVE"
        )
    finally:
        with runner._REGISTRY:
            runner._ACTIVE.pop(session.uid, None)


def test_a4_ui_13_chat_store_fork_copies_attachment_files(tmp_path):
    """Was: ChatStore.fork() copies attachment references in messages.jsonl without
    copying the files under attachments/, breaking attachment_path() in the forked chat."""
    store = ChatStore(tmp_path / "ws")
    orig = store.create(title="original")
    rel = store.save_attachment(orig.uid, "notes.txt", b"important data")
    store.add_message(orig.uid, "user", "check this file", attachments=[rel])

    forked = store.fork(orig.uid)
    forked_msgs = store.messages(forked.uid)
    assert forked_msgs[0]["attachments"] == [rel]
    path = store.attachment_path(forked.uid, rel)
    assert path.read_bytes() == b"important data"


def test_a4_ui_14_ui_put_handles_bad_content_length_dir_overwrite_and_cleans_part(tmp_path):
    """Was: Handler.do_PUT() crashes with unhandled ValueError on non-numeric Content-Length,
    crashes with IsADirectoryError when overwriting a directory, and leaves orphan .part
    files after a truncated upload."""
    srv = ui_server.make_server(tmp_path / "ws", port=0)
    port = srv.server_address[1]
    tok = srv.app.token
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Non-numeric Content-Length should return 400 JSON, not drop the connection
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(
                f"PUT /files/data/test.csv HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"X-DLNet-Token: {tok}\r\n"
                f"Content-Length: notanumber\r\n\r\n".encode()
            )
            resp = s.recv(4096)
        assert resp.startswith(b"HTTP/1.1 400 "), f"bad Content-Length dropped connection: {resp!r}"

        # 2. Overwriting an existing directory should return 400 JSON, not crash
        (tmp_path / "ws" / "data" / "adir").mkdir(parents=True)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(
                f"PUT /files/data/adir HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"X-DLNet-Token: {tok}\r\n"
                f"X-Overwrite: 1\r\n"
                f"Content-Length: 3\r\n\r\nabc".encode()
            )
            resp2 = s.recv(4096)
        assert resp2.startswith(b"HTTP/1.1 400 "), f"dir overwrite crashed: {resp2!r}"

        # 3. Truncated upload must clean up its .part file
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(
                f"PUT /files/data/partial.csv HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"X-DLNet-Token: {tok}\r\n"
                f"Content-Length: 100\r\n\r\nabc".encode()
            )
            s.shutdown(socket.SHUT_WR)
            s.recv(4096)
        assert not (tmp_path / "ws" / "data" / "partial.csv.part").exists(), (
            "truncated upload left orphan partial.csv.part"
        )
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()


def test_a4_ui_15_cli_schema_distinguishes_append_actions_for_cli_line_preview():
    """Was: cli_schema emits kind='list' for _AppendAction (e.g. benchmark --model-arg)
    without marking it repeatable, so forms.js cliLine() renders '--model-arg a b'
    instead of '--model-arg a --model-arg b', which argparse rejects."""
    bench = next(c for c in cli_schema.commands() if c["name"] == "benchmark")
    model_arg = next(o for o in bench["options"] if o["dest"] == "model_arg")
    forms_src = (UI_JS / "forms.js").read_text(encoding="utf-8")
    cli_line_fn = forms_src[
        forms_src.index("export function cliLine") : forms_src.index("export function autoRunName")
    ]
    # Either schema marks append/repeatable options AND cliLine repeats o.flag for each element
    assert (model_arg.get("append") or model_arg.get("kind") == "append") and (
        "append" in cli_line_fn
    ), (
        f"AppendAction option {model_arg} is indistinguishable from nargs='+' and "
        "forms.js cliLine() never repeats o.flag per item"
    )


def test_a4_ui_16_run_detail_handles_malformed_leaderboard_like_runs_list(tmp_path):
    """Was: App.runs() suppresses malformed leaderboard.json and lists the run, but
    App.run_detail() raises JSONDecodeError (HTTP 400), breaking the run detail page."""
    app = ui_app.App(tmp_path / "ws", 8780)
    try:
        run_dir = app.ws.root / "runs" / "corrupt_run"
        run_dir.mkdir(parents=True)
        (run_dir / "leaderboard.json").write_text("{truncated json", encoding="utf-8")
        assert any(r["name"] == "corrupt_run" for r in app.runs())
        detail = app.run_detail("corrupt_run")
        assert detail["run"]["name"] == "corrupt_run" and detail["board"] is None
    finally:
        app.svc.close()


# ---------------------------------------------------------------------------- Low


def test_a4_ui_17_chat_cli_claim_checks_session_permission_when_flag_omitted(tmp_path):
    """Was: chat/cli.py _claim() checks settings.get('permission', 'ask') == 'ask' without
    reading the resumed session's saved permission, printing a misleading ask-only warning."""
    store = ChatStore(tmp_path / "ws")
    session = store.create(permission="accept_edits")
    args = SimpleNamespace(project=str(tmp_path / "ws"), exp="E001")
    buf = io.StringIO()
    with (
        patch("dlnet.chat.cli.exp.claim_agent", return_value={"role": "writer"}),
        patch("dlnet.chat.cli.exp.agent_env", return_value={"DLNET_EXP": "E001"}),
        contextlib.redirect_stderr(buf),
    ):
        chat_cli._claim(args, session.uid, {})
    assert "only reads" not in buf.getvalue(), (
        f"misleading ask-only note printed for accept_edits session: {buf.getvalue()!r}"
    )


def test_a4_ui_18_toolbox_tree_toggle_keeps_focus_on_toggled_domain():
    """Was: toggling a domain header in toolbox.js calls load(true) which unconditionally
    moves keyboard focus to side.querySelector('.on') (the selected function) instead of
    the domain button the user just expanded/collapsed."""
    src = (UI_JS / "pages" / "toolbox.js").read_text(encoding="utf-8")
    # Check that toggling a domain passes its domain identifier to restore focus on [data-dom=...]
    # rather than unconditionally calling pick(null) -> side.querySelector('.on').focus().
    assert not re.search(
        r'side\.querySelector\("\.on"\)\s*\|\|\s*side\.querySelector\(\'\[tabindex="0"\]\'\)',
        src,
    ), "toolbox.js unconditionally refocuses .on (the selected function) on domain toggle"
