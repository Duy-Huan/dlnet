"""Failing reproduction tests for bug-hunt worker `a6-install` (DLNet 2.19.1).

Each test corresponds to one finding in `qa/reports/2.19.1/hunt/a6-install.md` and fails on
v2.19.1 because of the bug described in its docstring.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from contextlib import redirect_stderr
from pathlib import Path

import pytest

from dlnet import (
    __version__,
    cli,
    cli_tools,
    doctor,
    envsetup,
    gpuenv,
    handover,
    netutil,
    selfmanage,
)
from dlnet.cli_util import CliError

ROOT = Path(__file__).resolve().parents[4]


def _make_csv(path: Path, rows: int = 60) -> Path:
    lines = ["a,b,y"] + [f"{i * 0.1:.2f},{i * 0.2:.2f},{i % 2}" for i in range(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a6_install_01_podman_launcher_and_docs_keep_uid_1000_on_bind_mounts():
    """Was: Containerfile runs as USER 1000:1000, but packaging/npm/bin/dlnet-mcp.js (and README /
    doc/install.md bind-mount podman commands) omit `--userns=keep-id:uid=1000,gid=1000`, so
    rootless Podman immediately fails with `Permission denied` on `/workspace`."""
    cf = (ROOT / "Containerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER 1000:1000$", cf, re.MULTILINE)
    launcher = (ROOT / "packaging" / "npm" / "bin" / "dlnet-mcp.js").read_text(encoding="utf-8")
    assert "--userns=keep-id:uid=1000,gid=1000" in launcher, (
        "dlnet-mcp.js mounts a host workspace for Podman without --userns=keep-id:uid=1000,gid=1000"
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for line in readme.splitlines():
        if "podman run" in line and "-v ./work:/workspace" in line:
            assert "--userns=keep-id:uid=1000,gid=1000" in line, f"README.md missing keep-id: {line}"


def test_a6_install_02_doctor_and_update_handle_html_and_incomplete_http_streams(
    monkeypatch, capsys
):
    """Was: `doctor.check_update()` crashes with `JSONDecodeError` on HTTP 200 HTML (captive
    portal), and both `doctor.check_update()` and `dlnet update` crash with unhandled
    `http.client.IncompleteRead` / `BadStatusLine` tracebacks when an HTTP stream drops mid-body."""

    class FlakyHandler(http.server.BaseHTTPRequestHandler):
        mode = "html"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if FlakyHandler.mode == "html":
                body = b"<html><body>Captive portal</body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif FlakyHandler.mode == "incomplete_json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "5000")
                self.end_headers()
                self.wfile.write(b'{"tag_name": "v9.9.9"')
                self.close_connection = True
            elif FlakyHandler.mode == "incomplete_chunked":
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nhello\r\n100\r\nshort")
                self.close_connection = True

    srv = http.server.HTTPServer(("127.0.0.1", 0), FlakyHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(
        netutil,
        "_open",
        lambda req, timeout: urllib.request.urlopen(f"http://127.0.0.1:{port}/x", timeout=timeout),
    )
    monkeypatch.setattr(
        selfmanage,
        "detect_install",
        lambda via=None: selfmanage._make("rpm", "/opt/dlnet", "test"),
    )
    try:
        FlakyHandler.mode = "html"
        checks = doctor.check_update()
        assert checks[0]["status"] == "warn" and checks[0]["fix"]

        FlakyHandler.mode = "incomplete_json"
        checks = doctor.check_update()
        assert checks[0]["status"] == "warn"
        assert cli.main(["update", "--check"]) == 2

        FlakyHandler.mode = "incomplete_chunked"
        monkeypatch.setattr(
            selfmanage,
            "check",
            lambda via=None: {
                "install": selfmanage._make("rpm", "/opt/dlnet", "test").to_dict(),
                "current": "2.19.1",
                "latest": "9.9.9",
                "status": "newer",
                "release": {
                    "version": "9.9.9",
                    "source": "github",
                    "assets": {
                        "DLNet-9.9.9-linux-x64.rpm": "https://example.com/a.rpm",
                        "SHA256SUMS-linux-x64.txt": "https://example.com/sums",
                    },
                },
            },
        )
        monkeypatch.setattr(
            netutil, "get_text", lambda url, timeout=15: ("a" * 64) + "  DLNet-9.9.9-linux-x64.rpm\n"
        )
        assert cli.main(["update", "--yes"]) == 2
        assert "nothing was installed" in capsys.readouterr().err
    finally:
        srv.shutdown()


def test_a6_install_03_envsetup_unlinks_stale_marker_before_failed_reinstall(tmp_path, monkeypatch):
    """Was: BUG-118 moved writing `dlnet-env.json` after verification, but `envsetup.setup()` does
    not remove an existing `dlnet-env.json` before overwriting `target` with `pip`, leaving the
    stale marker active when re-installation or GPU verification fails."""
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    marker = env_dir / envsetup.MARKER
    marker.write_text(json.dumps({"wheel": "cu126", "torch": "2.14.1"}), encoding="utf-8")
    monkeypatch.setenv("DLNET_ENV_DIR", str(env_dir))
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)

    def fake_run(cmd, timeout=30, env=None):
        if cmd[0] == "nvidia-smi":
            if len(cmd) > 1:
                return 0, "0, NVIDIA RTX 3060, 12288, 620.85\n"
            return 0, "| CUDA UMD Version: 13.5 |"
        if cmd[0] == "rocminfo":
            return 127, ""
        if "pip" in cmd:
            return 0, "ok"
        if "-c" in cmd and "import json,torch" in cmd[2]:
            return 0, json.dumps(
                {
                    "version": "2.15.0+cu134",
                    "cuda_build": "13.4",
                    "hip_build": None,
                    "available": False,
                    "devices": [],
                    "mps": False,
                }
            )
        return 0, "0.0"

    monkeypatch.setattr(envsetup, "_run", fake_run)
    with pytest.raises(envsetup.EnvError, match="does not see the device"):
        envsetup.setup(wheel="cu134", log=lambda m: None)
    assert not marker.exists(), "stale dlnet-env.json stayed active after failed re-setup"


@pytest.mark.parametrize(
    "argv",
    [
        ["ui", "--port", "-1", "--no-browser"],
        ["ui", "--port", "99999", "--no-browser"],
        ["serve", "--port", "-1", "--token", "t"],
        ["serve", "--port", "99999", "--token", "t"],
    ],
)
def test_a6_install_04_ui_and_serve_reject_out_of_range_ports_cleanly(argv, capsys):
    """Was: `dlnet ui --port` and `dlnet serve --port` pass out-of-range ports straight to
    `ports.in_use()` -> `socket.connect_ex()`, crashing with an unhandled `OverflowError`."""
    try:
        rc = cli.main(argv)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 2
    assert rc == 2
    assert "port" in capsys.readouterr().err.lower()


def test_a6_install_05_ctrl_c_during_selfcheck_and_doctor_returns_130(monkeypatch, tmp_path):
    """Was: `selfcheck()` and `doctor.check_smoke()` call `cli.main(['design', ...])`, which turns
    `KeyboardInterrupt` into return code 130; `selfcheck()` then crashes with `FileNotFoundError` on
    `leaderboard.json` (exit 2) and `doctor` reports a false `[fail] smoke design` (exit 1)."""
    from dlnet import design_run

    def interrupt(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "design", interrupt)
    monkeypatch.setattr(design_run, "design", interrupt)
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))

    rc_self = cli.main(["selfcheck"])
    assert rc_self == 130

    rc_doc = cli.main(["doctor", "--offline"])
    assert rc_doc == 130


def test_a6_install_06_design_rejects_bad_target_cost_and_corrupt_extra_specs_cleanly(
    tmp_path,
):
    """Was: `dlnet design --objective balanced --target-cost nope` crashes with an unhandled
    `ValueError` traceback, and a corrupt `--extra-specs` JSON file crashes with `JSONDecodeError`."""
    csv = _make_csv(tmp_path / "d.csv")
    with pytest.raises(CliError) as e1:
        cli.main(
            [
                "design",
                "-d",
                str(csv),
                "-t",
                "y",
                "--objective",
                "balanced",
                "--target-cost",
                "nope",
                "-b",
                "5s",
                "--per-family",
                "1",
                "--zoo",
                "1",
                "--evolve",
                "0",
                "-o",
                str(tmp_path / "o1"),
            ]
        )
    assert e1.value.code == 2

    bad_specs = tmp_path / "bad.json"
    bad_specs.write_text("{not json", encoding="utf-8")
    with pytest.raises(CliError) as e2:
        cli.main(
            [
                "design",
                "-d",
                str(csv),
                "-t",
                "y",
                "--extra-specs",
                str(bad_specs),
                "-b",
                "5s",
                "--per-family",
                "1",
                "--zoo",
                "1",
                "--evolve",
                "0",
                "-o",
                str(tmp_path / "o2"),
            ]
        )
    assert e2.value.code == 2


def test_a6_install_07_paper_import_rejects_bad_init_args_and_dims_cleanly(tmp_path):
    """Was: `dlnet paper import` crashes with unhandled `JSONDecodeError` on invalid `--init-args`
    and unhandled `ValueError` on non-integer `--dims`."""
    base = [
        "paper",
        "import",
        "--official-root",
        str(tmp_path),
        "--repo",
        "https://example.com/repo",
        "--commit",
        "deadbeef",
        "--entry",
        "m.py:Net",
        "--name",
        "Net",
        "--out",
        str(tmp_path / "card.yaml"),
        "--classes",
        "2",
    ]
    with pytest.raises(CliError) as e1:
        cli.main([*base, "--dims", "3,8,8", "--init-args", "{bad"])
    assert e1.value.code == 2

    with pytest.raises(CliError) as e2:
        cli.main([*base, "--dims", "a,b"])
    assert e2.value.code == 2


def test_a6_install_08_corrupt_run_and_package_json_are_cli_errors_not_tracebacks(tmp_path):
    """Was: `dlnet latex`, `dlnet notebook`, `dlnet standalone`, and `dlnet plot show` crash with
    raw `json.JSONDecodeError` tracebacks on corrupt `leaderboard.json` or `config.yaml`."""
    bad_run = tmp_path / "run"
    bad_run.mkdir()
    (bad_run / "leaderboard.json").write_text("{not valid json", encoding="utf-8")
    bad_pkg = tmp_path / "pkg"
    bad_pkg.mkdir()
    (bad_pkg / "config.yaml").write_text("{not valid json", encoding="utf-8")
    csv = _make_csv(tmp_path / "d.csv")

    for argv in (
        ["latex", str(bad_run)],
        ["notebook", str(bad_run), "--data", str(csv)],
        ["standalone", str(bad_pkg)],
        ["plot", "show", "ranking_bars", "--run", str(bad_run)],
    ):
        with pytest.raises(CliError) as e:
            cli.main(argv)
        assert e.value.code == 2, f"{argv} exited {e.value.code}"


def test_a6_install_09_broken_pipe_prints_no_traceback():
    """Was: piping long CLI output (`dlnet toolbox list | head -n 1`) crashes with an unhandled
    `BrokenPipeError` traceback on stderr."""
    p = subprocess.Popen(
        [sys.executable, "-m", "dlnet", "toolbox", "list"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.stdout is not None
    p.stdout.readline()
    p.stdout.close()
    err = p.stderr.read() if p.stderr else ""
    p.wait(timeout=30)
    assert "Traceback" not in err and "BrokenPipeError" not in err


def test_a6_install_10_gpuenv_state_agrees_with_handover_on_world_writable_bin(
    tmp_path, monkeypatch
):
    """Was: `gpuenv.state()` ignores `bin/` permissions while `handover.maybe()` rejects a
    world-writable `bin/` directory, so `doctor` / `env status` claim `ready` while handover fails."""
    gdir = tmp_path / "gpu"
    (gdir / "bin").mkdir(parents=True)
    vpy = gdir / "bin" / "python"
    vpy.write_text("#!/bin/sh\n", encoding="utf-8")
    vpy.chmod(0o755)
    (gdir / gpuenv.MARKER).write_text(
        json.dumps({"dlnet": __version__, "torch": "2.15.0+cu134"}), encoding="utf-8"
    )
    (gdir / "bin").chmod(0o777)
    monkeypatch.setenv("DLNET_GPU_ENV", str(gdir))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    try:
        buf = io.StringIO()
        with redirect_stderr(buf):
            handover.maybe(["design"])
        assert "writable by everybody" in buf.getvalue()
        assert gpuenv.state()["state"] == "broken"
    finally:
        (gdir / "bin").chmod(0o755)


def test_a6_install_11_hsi_sr_skill_does_not_claim_fusion_is_unbuilt():
    """Was: `dlnet/skills/dlnet-hsi-super-resolution/SKILL.md` tells AI agents that `--task fusion`
    is not built yet, contradicting the working `hsi_sr` fusion implementation and README/user-guide."""
    ap = cli.build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    task_act = next(a for a in sub.choices["design"]._actions if a.dest == "task")
    assert "fusion" in (task_act.choices or ())
    text = (ROOT / "dlnet" / "skills" / "dlnet-hsi-super-resolution" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert "fusion data is not built yet" not in text.lower()
    assert "fusion data protocol is not built" not in text.lower()


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_a6_install_12_completion_includes_flags_for_ui_serve_and_mcp(shell):
    """Was: `dlnet completion bash|zsh|fish` generates from `cli_schema.commands()`, which omits
    `options` for `MANAGED` commands (`ui`, `serve`, `mcp`), so their completion only offers `-h`."""
    script = cli_tools.completion_script(shell)
    flag = "-l port" if shell == "fish" else "--port"
    stdio_flag = "-l stdio" if shell == "fish" else "--stdio"
    for cmd, expected in (("ui", flag), ("serve", flag), ("mcp", stdio_flag)):
        if shell == "fish":
            lines = [ln for ln in script.splitlines() if f"from {cmd}'" in ln]
            joined = "\n".join(lines)
        else:
            joined = next(ln for ln in script.splitlines() if f" {cmd})" in ln)
        assert expected in joined, f"{shell} completion for `dlnet {cmd}` missing {expected}: {joined}"


def test_a6_install_13_uninstall_does_not_report_done_for_non_empty_dot_dlnet(tmp_path, monkeypatch):
    """Was: `selfmanage.uninstall(yes=True)` marks `remove-empty-dir` as `done=True` even when
    `~/.dlnet` is non-empty (e.g., kept `env/`) and was not removed."""
    home = tmp_path / "home"
    (home / ".dlnet" / "env").mkdir(parents=True)
    (home / ".dlnet" / "env" / selfmanage.ENV_MARKER).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("DLNET_ENV_DIR", raising=False)
    monkeypatch.delenv("DLNET_GPU_ENV", raising=False)
    monkeypatch.delenv("DLNET_UI_STATE", raising=False)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: 0)
    monkeypatch.setattr(
        selfmanage, "detect_install", lambda via=None: selfmanage._make("pip", "/p", "test")
    )

    out = selfmanage.uninstall(yes=True, keep_clients=True, purge_env=False)
    assert (home / ".dlnet").exists()
    rem = [s for s in out["steps"] if s["action"] == "remove-empty-dir"]
    assert not any(s["done"] for s in rem), f"reported done=True although ~/.dlnet still exists: {rem}"
