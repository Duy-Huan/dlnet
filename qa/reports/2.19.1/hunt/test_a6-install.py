"""Failing reproduction tests for bug-hunt worker `a6-install` (DLNet 2.19.1).

Each test corresponds to one finding in `qa/reports/2.19.1/hunt/a6-install.md` and fails on
v2.19.1 because of the bug described in its docstring.
"""

from __future__ import annotations

import http.server
import io
import json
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
            assert "--userns=keep-id:uid=1000,gid=1000" in line, (
                f"README.md missing keep-id: {line}"
            )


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
            netutil,
            "get_text",
            lambda url, timeout=15: ("a" * 64) + "  DLNet-9.9.9-linux-x64.rpm\n",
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
        assert gpuenv.state()["state"] != "ready"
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
        assert expected in joined, (
            f"{shell} completion for `dlnet {cmd}` missing {expected}: {joined}"
        )


def test_a6_install_13_uninstall_does_not_report_done_for_non_empty_dot_dlnet(
    tmp_path, monkeypatch
):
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
    assert not any(s["done"] for s in rem), (
        f"reported done=True although ~/.dlnet still exists: {rem}"
    )


def test_a6_install_14_standalone_keeps_the_package_usable(tmp_path):
    """Was: `dlnet standalone <package>` rewrites model.py but not MANIFEST.sha256.json, so trials,
    sweeps and the MCP tools then refuse the package as modified."""
    from dlnet import manifest

    csv = _make_csv(tmp_path / "d.csv")
    argv = ["design", "-d", str(csv), "-t", "y", "-b", "20ep", "-k", "1", "--per-family", "1"]
    assert cli.main([*argv, "--zoo", "1", "--evolve", "0", "-o", str(tmp_path / "o")]) == 0
    pkg = next((tmp_path / "o").glob("top1_*"))
    manifest.verify(pkg)  # sealed by the export
    assert cli.main(["standalone", str(pkg)]) == 0
    try:
        manifest.verify(pkg)
    except ValueError as e:
        pytest.fail(f"dlnet refuses the package its own command wrote: {e}")


def _noisy_install(monkeypatch):
    noisy = [[sys.executable, "-c", "print('Uninstalling dlnet-2.19.1:')"]]
    inst = selfmanage._make("npm", "/p", "test")
    inst.remove_cmd, inst.update_cmd = noisy, noisy
    monkeypatch.setattr(selfmanage, "detect_install", lambda via=None: inst)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "latest_release",
                        lambda kind: {"version": "9.9.9", "source": "npm", "assets": {}})  # fmt: skip


@pytest.mark.parametrize("cmd", ["uninstall", "update"])
def test_a6_install_15_json_stdout_is_only_json(cmd, tmp_path, monkeypatch, capfd):
    """Was: with `--yes --json` the package command inherits stdout, so its output comes before the JSON."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "ui.json"))
    _noisy_install(monkeypatch)
    keep = ["--keep-clients"] if cmd == "uninstall" else []
    assert cli.main([cmd, "--yes", "--json", *keep]) == 0
    out = capfd.readouterr().out
    try:
        json.loads(out)
    except ValueError:
        pytest.fail(f"stdout is not JSON: {out[:80]!r}")


def test_a6_install_16_quadlet_instructions_copy_every_volume_unit():
    """Was: dlnet.container needs dlnet-colab.volume, but doc/install.md and the header of the unit do
    not copy it; the Quadlet generator then makes no dlnet.service."""
    unit = (ROOT / "packaging" / "container" / "dlnet.container").read_text(encoding="utf-8")
    needed = re.findall(r"^Volume=([\w-]+\.volume):", unit, re.MULTILINE)
    assert needed
    doc = (ROOT / "doc" / "install.md").read_text(encoding="utf-8")
    copy = next(ln for ln in doc.splitlines() if ln.startswith("cp packaging/container/dlnet.con"))
    missing = [v for v in needed if v not in copy and "*" not in copy]
    assert not missing, f"doc/install.md does not copy {missing}"


def test_a6_install_17_env_setup_without_pip_names_pip(tmp_path, monkeypatch):
    """Was: in an environment without pip (`uv venv`, `uv tool install`) `env setup` blames the wheel
    index and tells the user to try another --wheel."""
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    gpu = {"index": 0, "name": "RTX 3060", "memory_mb": 12288, "driver": "620.85"}
    scan = {"kind": "cuda", "gpus": [gpu], "cuda_max": 13.5, "torch": "2.15.0",
            "env_dir": str(tmp_path / "env")}  # fmt: skip
    monkeypatch.setattr(envsetup, "scan", lambda: scan)
    monkeypatch.setattr(envsetup, "probe_torch", lambda *a, **k: {"version": "2.15.0+cpu"})
    monkeypatch.setattr(envsetup, "_run", lambda cmd, timeout=30, env=None: (
        1, f"{sys.executable}: No module named pip"))  # fmt: skip
    with pytest.raises(envsetup.EnvError) as e:
        envsetup.setup(log=lambda m: None)
    assert "does not offer" not in str(e.value), str(e.value)


def test_a6_install_18_cut_download_is_reported_as_interrupted(tmp_path, monkeypatch, capsys):
    """Was: a connection that closes early (Content-Length not reached) ends as `sha256 mismatch`, which
    reads like a tampered release, not as `the download stopped`."""
    import hashlib

    body, name = b"x" * 300_000, "DLNet-9.9.9-linux-x64.rpm"

    class Cut(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            sums = f"{hashlib.sha256(body).hexdigest()}  {name}\n".encode()
            whole, sent = (sums, sums) if "SUMS" in self.path else (body, body[:100_000])
            self.send_response(200)
            self.send_header("Content-Length", str(len(whole)))
            self.end_headers()
            self.wfile.write(sent)
            self.close_connection = True

    srv = http.server.HTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/"
    monkeypatch.setattr(netutil, "_open", lambda req, timeout: urllib.request.urlopen(
        base + req.full_url.rsplit("/", 1)[1], timeout=timeout))  # fmt: skip
    monkeypatch.setattr(selfmanage, "detect_install",
                        lambda via=None: selfmanage._make("rpm", "/opt/dlnet", "test"))  # fmt: skip
    monkeypatch.setattr(selfmanage, "running_servers", list)
    monkeypatch.setattr(selfmanage, "platform_tag", lambda: ("linux", "x64"))
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: pytest.fail("installed a cut file"))
    assets = {n: "https://example.com/" + n for n in (name, "SHA256SUMS-linux-x64.txt")}
    monkeypatch.setattr(selfmanage, "latest_release",
                        lambda kind: {"version": "9.9.9", "source": "github", "assets": assets})  # fmt: skip
    try:
        assert cli.main(["update", "--yes"]) == 2
    finally:
        srv.shutdown()
    err = capsys.readouterr().err
    assert "mismatch" not in err and "download stopped" in err, err
