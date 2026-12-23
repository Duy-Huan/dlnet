"""BUG-028: the GPU environment of the installed program (dlnet/gpuenv.py, dlnet/handover.py).
Nothing outside runs: python, pip, nvidia-smi and the environment's interpreter are fakes."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from dlnet import __version__, doctor, envsetup, gpuenv, handover, selfmanage, service

SMI_LIST = "0, NVIDIA GeForce RTX 3060, 12288, 620.85.02\n"
SMI_TEXT = "| NVIDIA-SMI 620.85.02  Driver Version: 620.85.02  CUDA UMD Version: 13.5 |"
GPU_PROBE = {"version": "2.15.0+cu134", "cuda_build": "13.4", "hip_build": None, "available": True,
             "devices": ["NVIDIA GeForce RTX 3060"], "mps": False}  # fmt: skip


class FakeMachine:
    """nvidia-smi, the system Python, `python -m venv`, pip and the environment's interpreter."""

    def __init__(self, tmp, *, gpu=True, pythons=None, venv_ok=True, fail=None, broken_vpy=False):
        self.tmp, self.gpu, self.venv_ok, self.fail, self.broken_vpy = (
            tmp,
            gpu,
            venv_ok,
            fail,
            broken_vpy,
        )
        self.pythons = {"python3": (3, 12)} if pythons is None else pythons
        self.calls: list[list[str]] = []
        self.probe = GPU_PROBE

    def which(self, name, path=None):
        return f"/usr/bin/{name}" if name in self.pythons else None

    def __call__(self, cmd, timeout=30, env=None):
        self.calls.append(cmd)
        exe = Path(cmd[0]).name
        if exe == "nvidia-smi":
            if not self.gpu:
                return 127, ""
            return (0, SMI_LIST) if len(cmd) > 1 and cmd[1].startswith("--query") else (0, SMI_TEXT)
        if exe == "rocminfo":
            return 127, ""
        if exe in self.pythons:
            if cmd[1] == "-c" and "version_info" in cmd[2]:
                return 0, "{} {}".format(*self.pythons[exe])
            if cmd[1] == "-c" and "import venv" in cmd[2]:
                return (0, "") if self.venv_ok else (1, "No module named ensurepip")
            if cmd[1:3] == ["-m", "venv"]:
                if self.fail == "venv":
                    return 1, "venv exploded"
                d = Path(cmd[3])
                (d / "bin").mkdir(parents=True, exist_ok=True)
                (d / "bin" / "python").write_text("#!fake\n")
                return 0, ""
        if exe == "python":  # the environment's interpreter
            if cmd[1] == "-c" and cmd[2] == "pass":
                return (1, "bad interpreter") if self.broken_vpy else (0, "")
            if cmd[1:3] == ["-m", "pip"]:
                name = "torch" if any(a.startswith("torch==") for a in cmd) else "dlnet"
                if self.fail == name and "--dry-run" not in cmd:
                    return 1, f"{name} pip exploded"
                return 0, "ok"
            if "import json,torch" in cmd[2]:
                return 0, json.dumps(self.probe)
            return 0, "1.0"
        return 127, ""


@pytest.fixture
def machine(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_GPU_ENV", str(tmp_path / "gpu"))
    monkeypatch.setenv("DLNET_ENV_DIR", str(tmp_path / "env"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    wheel = tmp_path / f"dlnet-{__version__}-py3-none-any.whl"
    wheel.write_text("wheel")
    monkeypatch.setenv("DLNET_WHEEL", str(wheel))
    monkeypatch.delenv("DLNET_BUNDLED", raising=False)
    monkeypatch.setattr(envsetup, "torch_version", lambda: "2.15.0")
    monkeypatch.setattr(envsetup, "scan_mps", lambda: False)
    m = FakeMachine(tmp_path)
    monkeypatch.setattr(envsetup, "_run", m)
    monkeypatch.setattr(gpuenv.shutil, "which", m.which)
    monkeypatch.setattr(gpuenv, "_free_gb", lambda d: 100.0)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/dlnet/dlnet")
    return m


def _setup(**kw):
    lines = []
    out = gpuenv.setup(log=lines.append, **kw)
    return out, lines


# ----------------------------------------------------------------------------- setup


def test_env_setup_in_the_frozen_program_makes_a_virtual_environment(machine, tmp_path):
    out = envsetup.setup(log=lambda m: None)  # routed to gpuenv: no "has no pip" refusal
    d = tmp_path / "gpu"
    assert out["installed"] and out["verified"] is True and out["plan"]["wheel"] == "cu134"
    venv, torch_pip, dlnet_pip = (c for c in machine.calls if c[1:3] == ["-m", "venv"] or "pip" in c
                                  and "--dry-run" not in c)  # fmt: skip
    assert venv == ["/usr/bin/python3", "-m", "venv", str(d)]
    assert torch_pip[:4] == [str(d / "bin" / "python"), "-m", "pip", "install"]
    assert "torch==2.15.0" in torch_pip and "https://download.pytorch.org/whl/cu134" in torch_pip
    assert any(a.startswith("dlnet[design] @ file://") and a.endswith(".whl") for a in dlnet_pip)
    assert "pytest" in dlnet_pip
    marker = json.loads((d / gpuenv.MARKER).read_text())
    assert marker["dlnet"] == __version__ and marker["wheel"] == "cu134"
    assert marker["torch"] == "2.15.0+cu134" and marker["python"] == "/usr/bin/python3"
    assert not (d / gpuenv.PARTIAL).exists()
    assert gpuenv.state()["state"] == "ready" and gpuenv.ready_python() == str(d / "bin" / "python")


def test_wheel_url_override_and_the_wheel_of_the_github_release(machine, monkeypatch):
    monkeypatch.setenv("DLNET_WHEEL", "https://mirror.example/dlnet.whl")
    assert gpuenv.wheel_spec() == "dlnet[design] @ https://mirror.example/dlnet.whl"
    monkeypatch.delenv("DLNET_WHEEL")
    asked = []

    def release(url):
        asked.append(url)
        return {"assets": [{"name": "SHA256SUMS.txt", "browser_download_url": "https://x/sums"},
                           {"name": "dlnet.whl", "browser_download_url": "https://x/dlnet.whl"}]}  # fmt: skip

    monkeypatch.setattr(selfmanage.netutil, "get_json", release)
    assert gpuenv.wheel_spec() == "dlnet[design] @ https://x/dlnet.whl"  # no digest reported
    assert asked == [f"https://api.github.com/repos/{selfmanage.REPO}/releases/tags/v{__version__}"]
    monkeypatch.setattr(selfmanage.netutil, "get_json", lambda url: {"assets": []})
    with pytest.raises(envsetup.EnvError, match="DLNET_WHEEL"):
        gpuenv.wheel_spec()

    def offline(url):
        raise OSError("offline")

    monkeypatch.setattr(selfmanage.netutil, "get_json", offline)
    with pytest.raises(envsetup.EnvError, match="cannot find the wheel.*offline.*DLNET_WHEEL"):
        gpuenv.wheel_spec()


def test_python_search_order_and_the_package_to_install(machine, monkeypatch):
    machine.pythons = {"python3": (3, 10), "python3.13": (3, 13), "python3.11": (3, 11)}
    assert gpuenv.system_python() == ["/usr/bin/python3.13"]  # 3.10 is too old: next candidate
    machine.pythons = {"python3": (3, 12), "python3.15": (3, 15)}
    assert gpuenv.system_python() == ["/usr/bin/python3"]  # python3 comes first
    machine.pythons = {}
    monkeypatch.setattr(gpuenv.cli_util, "os_family", lambda: "debian")
    with pytest.raises(envsetup.EnvError, match=r"no Python 3\.11 to 3\.15.*python3-venv"):
        gpuenv.system_python()
    machine.pythons = {"python3": (3, 12)}
    machine.venv_ok = False
    with pytest.raises(
        envsetup.EnvError, match=r"no `venv` module.*sudo apt install python3 python3-venv"
    ):
        gpuenv.system_python()
    monkeypatch.setattr(gpuenv.cli_util, "os_family", lambda: "fedora")
    with pytest.raises(envsetup.EnvError, match="sudo dnf install python3`"):
        gpuenv.system_python()
    monkeypatch.setattr(gpuenv.cli_util, "os_family", lambda: "other")
    machine.pythons = {"python3": (3, 12), "python3.99": (3, 12)}
    machine.which = lambda name, path=None: "/usr/bin/" + name if name == "python3" else None
    monkeypatch.setattr(gpuenv.shutil, "which", machine.which)
    machine.fail = None
    with pytest.raises(envsetup.EnvError, match="package manager"):
        gpuenv.system_python()


def test_python_candidate_with_garbage_output_is_skipped(machine):
    machine.pythons = {"python3": (3, 12)}
    real = machine.__call__

    def noisy(cmd, timeout=30, env=None):
        if Path(cmd[0]).name == "python3" and "version_info" in cmd[-1]:
            return 0, "not a version"
        return real(cmd, timeout, env)

    envsetup_run = noisy
    gpuenv.envsetup._run = envsetup_run  # restored by the monkeypatch of the fixture teardown
    try:
        with pytest.raises(envsetup.EnvError, match="no Python"):
            gpuenv.system_python()
    finally:
        gpuenv.envsetup._run = machine


def test_a_failed_step_names_the_step_and_the_next_setup_continues(machine, tmp_path):
    machine.fail = "dlnet"
    with pytest.raises(
        envsetup.EnvError, match=r"step 'dlnet' failed.*dlnet pip exploded.*run `dlnet env setup`"
    ):
        _setup()
    d = tmp_path / "gpu"
    partial = json.loads((d / gpuenv.PARTIAL).read_text())
    assert [s["step"] for s in partial["done"]] == ["venv", "torch"]
    assert not (d / gpuenv.MARKER).exists() and gpuenv.state()["state"] == "none"
    machine.fail, machine.calls[:] = None, []
    out, _ = _setup()
    assert out["installed"] and (d / gpuenv.MARKER).exists()
    assert not any(c[1:3] == ["-m", "venv"] for c in machine.calls)  # the venv was kept
    assert not any("torch==2.15.0" in c for c in machine.calls)  # torch was not downloaded again


@pytest.mark.parametrize("which", ["venv", "torch"])
def test_other_steps_fail_with_their_name(machine, which):
    machine.fail = which
    with pytest.raises(envsetup.EnvError, match=f"step '{which}' failed"):
        _setup()


def test_the_index_without_the_wheel_is_a_torch_step_failure(machine):
    real = machine.__call__

    def no_dry(cmd, timeout=30, env=None):
        if "--dry-run" in cmd:
            return 1, "No matching distribution"
        return real(cmd, timeout, env)

    gpuenv.envsetup._run = no_dry
    try:
        with pytest.raises(
            envsetup.EnvError,
            match="step 'torch' failed: the index .* does not offer torch==2.15.0",
        ):
            _setup()
        out, _ = _setup(check=False)  # --no-check skips the question
        assert out["installed"]
    finally:
        gpuenv.envsetup._run = machine


def test_a_broken_interpreter_rebuilds_only_the_folder_dlnet_made(machine, tmp_path):
    _setup()
    machine.broken_vpy = True
    machine.calls[:] = []
    real = machine.__call__

    def heal(cmd, timeout=30, env=None):
        if cmd[1:3] == ["-m", "venv"]:
            machine.broken_vpy = False
        return real(cmd, timeout, env)

    gpuenv.envsetup._run = heal
    try:
        out, lines = _setup()
    finally:
        gpuenv.envsetup._run = machine
    assert out["installed"] and any("rebuilding" in line for line in lines)
    assert any(c[1:3] == ["-m", "venv"] for c in machine.calls)
    assert any("torch==2.15.0" in c for c in machine.calls)  # everything again, from nothing


def test_a_folder_that_is_not_dlnets_is_never_touched(machine, tmp_path):
    d = tmp_path / "gpu"
    d.mkdir()
    (d / "thesis.tex").write_text("mine")
    with pytest.raises(envsetup.EnvError, match="was not made by DLNet"):
        _setup()
    assert (d / "thesis.tex").read_text() == "mine"
    (d / "thesis.tex").unlink()  # an empty folder is fine
    assert _setup()[0]["installed"]


def test_setup_after_an_update_reinstalls_dlnet_but_keeps_torch(machine, tmp_path, monkeypatch):
    _setup()
    d = tmp_path / "gpu"
    marker = json.loads((d / gpuenv.MARKER).read_text())
    marker["dlnet"] = "2.9.0"
    (d / gpuenv.MARKER).write_text(json.dumps(marker))
    assert gpuenv.state()["state"] == "stale" and gpuenv.ready_python() is None
    machine.calls[:] = []
    marker["dlnet"] = __version__  # what the finished run will have rewritten...
    (d / gpuenv.MARKER).write_text(json.dumps({**marker, "dlnet": "2.9.0"}))
    out, _ = _setup()
    assert out["installed"]
    pips = [c for c in machine.calls if "pip" in c and "--dry-run" not in c]
    assert len(pips) == 1 and any(a.startswith("dlnet[design]") for a in pips[0])  # dlnet only
    assert json.loads((d / gpuenv.MARKER).read_text())["dlnet"] == __version__


def test_dry_run_prints_the_commands_and_the_disk_and_changes_nothing(
    machine, tmp_path, monkeypatch
):
    out, lines = _setup(dry_run=True)
    text = "\n".join(lines)
    assert (
        "would run (venv)" in text and "would run (torch)" in text and "would run (dlnet)" in text
    )
    assert "about 6 GB" in text and out["need_gb"] == 6.0 and out["free_gb"] == 100.0
    assert not (tmp_path / "gpu").exists() and not out["installed"]
    monkeypatch.delenv("DLNET_WHEEL")  # no network in a dry run: the wheel is named, not looked up
    assert "the wheel of the GitHub release" in "\n".join(_setup(dry_run=True)[1])
    monkeypatch.setattr(gpuenv, "_free_gb", lambda d: 1.0)
    out, lines = _setup(dry_run=True)  # a dry run warns, it does not refuse
    assert any("warning" in line and "1.0 GB are free" in line for line in lines)


def test_free_disk_is_checked_first(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(gpuenv, "_free_gb", lambda d: 2.5)
    with pytest.raises(envsetup.EnvError, match=r"needs about 6 GB free, 2\.5 GB are free"):
        _setup()
    assert not (tmp_path / "gpu").exists() and not any(
        c[1:3] == ["-m", "venv"] for c in machine.calls
    )
    assert gpuenv._free_gb.__name__  # the real one is exercised below


def test_free_gb_of_a_folder_that_does_not_exist_yet(tmp_path):
    import importlib

    real = importlib.reload(gpuenv)._free_gb
    assert real(tmp_path / "a" / "b") > 0


def test_no_gpu_means_nothing_to_do_unless_a_wheel_is_asked(machine):
    machine.gpu = False
    out, _ = _setup()
    assert "already runs on the CPU" in out["skipped"] and not out["installed"]
    out, _ = _setup(auto=True)
    assert "skipped" in out
    machine.gpu = True
    out, _ = _setup(auto=True)
    assert "never starts a multi-GB install by itself" in out["skipped"]
    machine.gpu = False
    out, _ = _setup(wheel="cpu")  # explicit: a CPU environment (2 GB), no matrix product
    assert out["installed"] and out["verified"] is True and out["need_gb"] == 2.0


def test_the_device_must_be_seen_after_the_install(machine):
    machine.probe = {**GPU_PROBE, "available": False}
    with pytest.raises(envsetup.EnvError, match="step 'verify' failed.*does not see the device"):
        _setup()


def test_the_matrix_product_must_finish(machine):
    real = machine.__call__

    def bad_matmul(cmd, timeout=30, env=None):
        if Path(cmd[0]).name == "python" and cmd[1] == "-c" and "randn" in cmd[2]:
            return 0, "nan"
        return real(cmd, timeout, env)

    gpuenv.envsetup._run = bad_matmul
    try:
        with pytest.raises(envsetup.EnvError, match="step 'verify' failed: the matrix product"):
            _setup()
    finally:
        gpuenv.envsetup._run = machine


def test_a_torch_version_is_needed(machine, monkeypatch):
    monkeypatch.setattr(envsetup, "plan", lambda *a, **k: {"gpu_wheel": True, "torch": None, "wheel": "cpu",
                                                          "index": None, "reason": "x", "kind": "cuda"})  # fmt: skip
    with pytest.raises(envsetup.EnvError, match="no torch version"):
        _setup()


# ----------------------------------------------------------------------------- state and trust


def test_state_none_ready_stale_broken(machine, tmp_path):
    d = tmp_path / "gpu"
    assert gpuenv.state()["state"] == "none"
    (d).mkdir()
    (d / gpuenv.MARKER).write_text("not json")
    assert gpuenv.read_marker() is None and gpuenv.state()["state"] == "none"
    (d / gpuenv.MARKER).write_text("[1]")
    assert gpuenv.read_marker() is None
    _setup()
    assert gpuenv.state()["state"] == "ready"
    (d / "bin" / "python").unlink()
    assert gpuenv.state()["state"] == "broken" and gpuenv.ready_python() is None


def test_trusted_refuses_another_owner_and_world_writable(tmp_path, monkeypatch):
    f = tmp_path / "f"
    f.write_text("x")
    assert gpuenv.trusted(f) is None
    f.chmod(0o666)
    assert "everybody" in gpuenv.trusted(f)
    link = tmp_path / "link"
    link.symlink_to("/usr/bin/env")  # a symlink's mode bits mean nothing: only its owner counts
    assert gpuenv.trusted(link) is None
    monkeypatch.setattr(gpuenv.os, "getuid", lambda: os.stat(f).st_uid + 1)
    assert "another user" in gpuenv.trusted(f)
    assert "cannot be read" in gpuenv.trusted(tmp_path / "gone")


# ----------------------------------------------------------------------------- hand-over


@pytest.fixture
def ready(machine, tmp_path, monkeypatch):
    """A complete environment (a real file as its interpreter) and the execve that records."""
    _setup()
    calls = []

    def fake_execve(path, argv, env):
        calls.append((path, argv, env))
        raise SystemExit(0)

    monkeypatch.setattr(handover.os, "execve", fake_execve)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/dlnet/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/lib/mine")
    monkeypatch.setenv("_PYI_ARCHIVE_FILE", "/opt/dlnet/dlnet")
    return calls


def test_the_frozen_program_runs_the_command_in_the_gpu_environment(ready, tmp_path, capsys):
    with pytest.raises(SystemExit):
        handover.maybe(["design", "--data", "x.csv", "--json"])
    ((path, argv, env),) = ready
    vpy = str(tmp_path / "gpu" / "bin" / "python")
    assert path == vpy and argv == [vpy, "-P", "-m", "dlnet", "design", "--data", "x.csv", "--json"]
    assert env["LD_LIBRARY_PATH"] == "/usr/lib/mine"  # the bundle's own libraries do not leak
    assert "_PYI_ARCHIVE_FILE" not in env
    assert capsys.readouterr().out == ""


def test_the_arguments_default_to_sys_argv(ready, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["dlnet", "serve", "--stdio"])
    with pytest.raises(SystemExit):
        handover.maybe()
    assert ready[0][1][3:] == ["dlnet", "serve", "--stdio"]


@pytest.mark.parametrize(
    "argv",
    [
        ["env", "status"],
        ["update", "--check"],
        ["uninstall"],
        ["doctor"],
        ["version"],
        ["completion", "bash"],
        ["run-script", "x.py"],
        ["--version"],
        ["design", "--help"],
        [],
        ["--json"],
    ],
)
def test_these_stay_in_the_bundled_program(ready, argv, capsys):
    handover.maybe(argv)
    assert ready == [] and capsys.readouterr().err == ""


def test_dlnet_bundled_and_not_frozen_never_hand_over(ready, monkeypatch):
    monkeypatch.setenv("DLNET_BUNDLED", "1")
    handover.maybe(["design"])
    monkeypatch.delenv("DLNET_BUNDLED")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    handover.maybe(["design"])
    assert ready == []


def test_no_environment_means_no_cost_and_no_line(machine, monkeypatch, capsys):
    monkeypatch.setattr(handover.os, "execve", lambda *a: pytest.fail("no env"))
    handover.maybe(["design"])
    assert capsys.readouterr() == ("", "")


def test_a_broken_marker_or_another_version_runs_the_bundled_program_with_one_line(
    ready, tmp_path, capsys
):
    marker = tmp_path / "gpu" / gpuenv.MARKER
    good = marker.read_text()
    marker.write_text("{broken")
    handover.maybe(["design"])
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "cannot be read" in err
    marker.write_text(json.dumps({"torch": "2.15.0"}))  # no version in it
    handover.maybe(["design"])
    assert "cannot be read" in capsys.readouterr().err
    marker.write_text(json.dumps({**json.loads(good), "dlnet": "2.9.0"}))
    handover.maybe(["design"])
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("\n") == 1
    assert (
        "dlnet env setup" in captured.err
        and "2.9.0" in captured.err
        and __version__ in captured.err
    )
    handover.maybe(["env", "setup"])  # the command that fixes it does not nag
    assert capsys.readouterr().err == "" and ready == []


def test_a_missing_interpreter_runs_the_bundled_program_with_one_line(ready, tmp_path, capsys):
    vpy = tmp_path / "gpu" / "bin" / "python"
    vpy.unlink()
    handover.maybe(["design"])
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "cannot be read" in err and ready == []


def test_an_interpreter_that_vanishes_after_the_checks_is_reported(
    ready, tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(
        handover, "_untrusted", lambda path: None
    )  # the checks pass, the file is gone
    (tmp_path / "gpu" / "bin" / "python").unlink()
    handover.maybe(["design"])
    assert "is missing" in capsys.readouterr().err and ready == []


def test_exec_failing_is_one_line_and_the_bundled_program_runs(ready, monkeypatch, capsys):
    def deny(path, argv, env):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(handover.os, "execve", deny)
    handover.maybe(["design"])
    assert "Permission denied" in capsys.readouterr().err


def test_a_marker_or_interpreter_of_another_user_or_world_writable_is_refused(
    ready, tmp_path, capsys, monkeypatch
):
    d = tmp_path / "gpu"
    (d / gpuenv.MARKER).chmod(0o666)
    handover.maybe(["design"])
    assert "writable by everybody" in capsys.readouterr().err
    (d / gpuenv.MARKER).chmod(0o600)
    (d / "bin").chmod(0o777)
    handover.maybe(["design"])
    assert "bin" in capsys.readouterr().err
    (d / "bin").chmod(0o755)
    monkeypatch.setattr(handover.os, "getuid", lambda: os.stat(d).st_uid + 1)
    handover.maybe(["design"])
    assert "belongs to another user" in capsys.readouterr().err
    assert ready == []


def test_the_check_imports_no_torch_and_reads_one_file():
    code = (
        "import sys; from dlnet import handover; sys.frozen = True; handover.maybe(['design']);"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules, sorted(sys.modules)"
    )
    env = {
        **os.environ,
        "DLNET_GPU_ENV": "/nonexistent",
        "PYTHONPATH": str(Path(__file__).resolve().parent.parent),
    }
    res = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert res.returncode == 0, res.stderr[-800:]


def test_entry_point_hands_over_before_importing_the_cli():
    src = (Path(__file__).resolve().parent.parent / "packaging" / "entry.py").read_text()
    assert src.index("handover.maybe()") < src.index("from dlnet.cli import main")


# ----------------------------------------------------------------------------- the rest of the surface


def test_doctor_reports_the_real_state(machine, tmp_path, monkeypatch):
    def one():
        (c,) = doctor.check_gpu_env()
        return c["status"], c["detail"], c["fix"]

    machine.gpu = False
    assert one()[0] == "ok" and "no GPU" in one()[1]
    machine.gpu = True
    status, detail, fix = one()
    assert status == "warn" and "no GPU environment" in detail and "dlnet env setup" in fix
    _setup()
    status, detail, _ = one()
    assert status == "ok" and "torch 2.15.0+cu134" in detail and "RTX 3060" in detail
    machine.probe = {**GPU_PROBE, "available": False, "error": "driver"}
    assert one()[0] == "warn" and "cannot use the GPU" in one()[1]
    machine.probe = GPU_PROBE
    marker = tmp_path / "gpu" / gpuenv.MARKER
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "dlnet": "2.9.0"}))
    status, detail, fix = one()
    assert status == "warn" and "2.9.0" in detail and "dlnet env setup" in fix
    (tmp_path / "gpu" / "bin" / "python").unlink()
    assert one()[0] == "warn" and "cannot be used" in one()[1]
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert doctor.check_gpu_env() == []
    names = [c["id"] for c in doctor.run_checks(offline=True) if c["id"] == "device"]
    assert names == ["device"]


def test_doctor_device_check_leaves_the_gpu_to_the_gpu_environment_check(machine):
    (c,) = doctor.check_device()
    assert c["status"] == "ok" and "bundled program runs on the CPU" in c["detail"]
    _setup()  # once the environment is ready, the line must not say the CPU runs the commands
    (c,) = doctor.check_device()
    assert c["status"] == "ok" and "CPU" not in c["detail"] and "GPU environment" in c["detail"]


def test_env_status_uses_the_environments_interpreter_never_dash_c_of_the_frozen_program(
    machine, tmp_path
):
    st = envsetup.status()
    assert st["gpu_env"]["state"] == "none"
    assert all(c[0] != "/opt/dlnet/dlnet" or c[1] == "run-script" for c in machine.calls)
    _setup()
    machine.calls[:] = []
    st = envsetup.status()
    assert st["gpu_env"]["state"] == "ready" and st["marker"]["dlnet"] == __version__
    assert st["torch"]["version"] == "2.15.0+cu134" and st["ready"] is True
    assert any(
        c[0] == str(tmp_path / "gpu" / "bin" / "python") and c[1] == "-c" for c in machine.calls
    )
    assert not any(c[0] == "/opt/dlnet/dlnet" and c[1] == "-c" for c in machine.calls)


def test_uninstall_offers_the_environment_and_removes_only_one_dlnet_made(machine, tmp_path):
    from dlnet.selfmanage import _plan_gpu_env, _Steps

    d = tmp_path / "gpu"
    steps = _Steps(False)
    _plan_gpu_env(steps, False)
    assert steps.items == []  # nothing there
    d.mkdir()
    (d / "mine.txt").write_text("x")
    steps = _Steps(True)
    _plan_gpu_env(steps, False)
    assert steps.items[0]["action"] == "keep-gpu-env" and "--purge-env" in steps.items[0]["note"]
    steps = _Steps(True)
    _plan_gpu_env(steps, True)
    assert steps.items[0]["action"] == "refuse-gpu-env" and (d / "mine.txt").exists()
    (d / gpuenv.PARTIAL).write_text("{}")
    steps = _Steps(True)
    _plan_gpu_env(steps, True)
    assert (
        steps.items[0]["action"] == "delete-gpu-env" and steps.items[0]["done"] and not d.exists()
    )


def test_update_tells_to_run_env_setup(capsys, monkeypatch):
    import types

    from dlnet import selfmanage_cli

    monkeypatch.setattr(selfmanage_cli.selfmanage, "update", lambda *a, **k: {
        "install": {"kind": "rpm", "can_self_update": True}, "current": "1", "latest": "2", "status": "newer",
        "applied": True, "commands": [], "release": {}})  # fmt: skip
    args = types.SimpleNamespace(via=None, yes=True, json=False, check=False)
    selfmanage_cli.run_update(args)
    assert "dlnet env setup" in capsys.readouterr().out


# ----------------------------------------------------------------------------- review of BUG-028


def test_the_environment_is_started_without_the_current_folder_on_sys_path(tmp_path):
    """`python -m dlnet` puts the current folder first on sys.path; the frozen program never did. A
    project folder with a `dlnet/` package or a `random.py` must not run instead of DLNet."""
    trap = tmp_path / "project"
    (trap / "dlnet").mkdir(parents=True)
    (trap / "dlnet" / "__init__.py").write_text("raise SystemExit('the project dlnet ran')\n")
    (trap / "random.py").write_text("raise SystemExit('the project random ran')\n")
    root = str(Path(__file__).resolve().parent.parent)
    env = dict(os.environ, PYTHONPATH=root)
    bad = subprocess.run([sys.executable, "-m", "dlnet", "--version"], check=False, cwd=trap, env=env,
                         capture_output=True, text=True)  # fmt: skip
    assert bad.returncode != 0 and "project" in bad.stderr + bad.stdout  # without -P: the trap
    for cmd in (
        [sys.executable, "-P", "-m", "dlnet", "--version"],
        [*service.python(), "--version"],
    ):
        good = subprocess.run(cmd, check=False, cwd=trap, env=env, capture_output=True, text=True)
        assert good.returncode == 0 and __version__ in good.stdout, (cmd, good.stderr)
    assert "-P" in service.python()


def test_the_child_environment_drops_pythonpath_and_names_the_launcher(
    ready, monkeypatch, tmp_path
):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    with pytest.raises(SystemExit):
        handover.maybe(["design"])
    env = ready[0][2]
    assert "PYTHONPATH" not in env
    assert env[handover.LAUNCHER_ENV] == str(Path(sys.executable).resolve())


@pytest.fixture
def handed(machine, tmp_path, monkeypatch):
    """A process the installed program handed over: not frozen, running in the environment, with the
    program's path in DLNET_LAUNCHER and in the marker. `rpm` answers for `rpm -qf`."""
    prog = tmp_path / "opt" / "dlnet" / "dlnet"
    prog.parent.mkdir(parents=True)
    prog.write_text("#!fake\n")
    monkeypatch.setattr(sys, "executable", str(prog))
    _setup()
    monkeypatch.delattr(sys, "frozen")
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "gpu"))
    monkeypatch.setenv(gpuenv.LAUNCHER_ENV, str(prog.resolve()))
    monkeypatch.setattr(selfmanage, "run_cmd", lambda cmd: (0, ""))
    monkeypatch.setattr(selfmanage, "_frozen_kind", lambda exe: selfmanage._make(
        "rpm", exe.parent, f"asked for {exe}"))  # fmt: skip
    return prog.resolve()


def test_a_handed_over_process_knows_the_program_that_started_it(handed, tmp_path, monkeypatch):
    assert gpuenv.launcher() == str(handed)
    assert json.loads((tmp_path / "gpu" / gpuenv.MARKER).read_text())["launcher"] == str(handed)
    assert service.python() == [str(handed)]
    monkeypatch.setattr(gpuenv.shutil, "which", lambda name, path=None: None)
    from dlnet import mcp_clients

    assert mcp_clients.stdio_command()[0] == str(handed) and mcp_clients.stdio_command()[1][:2] == [
        "mcp",
        "--stdio",
    ]


def test_the_launcher_is_not_taken_from_just_any_environment_variable(
    handed, tmp_path, monkeypatch
):
    other = tmp_path / "evil"
    other.write_text("#!evil\n")
    monkeypatch.setenv(gpuenv.LAUNCHER_ENV, str(other))  # not the program the marker names
    assert gpuenv.launcher() is None and service.python()[:2] != [str(other)]
    monkeypatch.setenv(gpuenv.LAUNCHER_ENV, str(handed))
    monkeypatch.setattr(sys, "prefix", str(tmp_path))  # not running in the GPU environment
    assert gpuenv.launcher() is None
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "gpu"))
    monkeypatch.delenv(gpuenv.LAUNCHER_ENV)
    assert gpuenv.launcher() is None  # a plain venv install of DLNet
    monkeypatch.setenv(gpuenv.LAUNCHER_ENV, str(handed))
    (tmp_path / "gpu" / gpuenv.MARKER).chmod(0o666)  # a marker everybody can write
    assert gpuenv.launcher() is None
    (tmp_path / "gpu" / gpuenv.MARKER).chmod(0o644)
    assert gpuenv.launcher() == str(handed)
    handed.unlink()  # the program is gone
    assert gpuenv.launcher() is None
    (tmp_path / "gpu" / gpuenv.MARKER).unlink()
    assert gpuenv.launcher() is None
    monkeypatch.setattr(sys, "frozen", True, raising=False)  # the program itself has no launcher
    assert gpuenv.launcher() is None


def test_update_and_uninstall_from_a_handed_over_server_act_on_the_installed_program(handed):
    inst = selfmanage.detect_install()
    assert inst.kind == "rpm" and str(handed) in inst.how
    assert inst.update_cmd[0][:3] == ["sudo", "dnf", "upgrade"]  # not `pip install -U` in the venv
    assert inst.remove_cmd[0][:3] == ["sudo", "dnf", "remove"]
    assert not any("pip" in part for cmd in inst.update_cmd + inst.remove_cmd for part in cmd)
    assert doctor.check_install()[0]["detail"].startswith("rpm (")


def test_doctor_and_env_from_a_handed_over_server_describe_the_installed_program(handed, tmp_path):
    (c,) = doctor.check_gpu_env()  # the dashboard's doctor runs in this process
    assert c["status"] == "ok" and "ready" in c["detail"] and str(tmp_path / "gpu") in c["detail"]
    assert envsetup.scan()["env_dir"] == str(tmp_path / "gpu")  # not ~/.dlnet/env
    st = envsetup.status()
    assert st["env_dir"] == str(tmp_path / "gpu") and st["gpu_env"]["state"] == "ready"
    with pytest.raises(envsetup.EnvError, match="inside the GPU environment.*terminal"):
        envsetup.setup(log=lambda m: None)  # the running environment is not rebuilt from inside


def test_the_handed_over_process_hands_over_nothing_again(handed, monkeypatch):
    called = []
    monkeypatch.setattr(handover.os, "execve", lambda *a: called.append(a))
    handover.maybe(["design"])  # not frozen: the check is the first line and costs nothing
    assert called == []
    # the commands that stay in the program are started as the program: they stay there
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    for cmd in ("update", "uninstall", "doctor", "env"):
        handover.maybe([cmd, "--json"])
    assert called == []


def test_wheel_spec_carries_the_digest_github_reports(machine, monkeypatch):
    monkeypatch.delenv("DLNET_WHEEL")
    digest = "ab" * 32
    assets = [{"name": "dlnet.whl", "browser_download_url": "https://x/dlnet.whl",
               "digest": f"sha256:{digest.upper()}"},
              {"name": "DLNet.rpm", "browser_download_url": "https://x/r", "digest": "sha1:zz"}]  # fmt: skip
    monkeypatch.setattr(selfmanage.netutil, "get_json", lambda url: {"assets": assets})
    assert gpuenv.wheel_spec() == f"dlnet[design] @ https://x/dlnet.whl#sha256={digest}"
    assets[0]["digest"] = "sha256:not-a-digest"  # a malformed digest is not passed to pip
    assert gpuenv.wheel_spec() == "dlnet[design] @ https://x/dlnet.whl"
    del assets[0]["digest"]
    assert gpuenv.wheel_spec() == "dlnet[design] @ https://x/dlnet.whl"


def test_after_env_setup_the_text_says_a_running_server_must_be_started_again(machine):
    _, lines = _setup()
    assert "must be started again" in lines[-1]


def test_env_status_names_the_gpu_environments_folder_not_the_torch_target(machine, tmp_path):
    from dlnet import env_cli

    assert envsetup.scan()["env_dir"] == str(tmp_path / "gpu")
    assert f"env folder: {tmp_path / 'gpu'}" in env_cli._text("scan", envsetup.scan())


def test_a_second_setup_with_nothing_new_runs_no_pip(machine):
    _setup()
    machine.calls[:] = []
    out, _ = _setup()
    assert out["installed"] and not any("pip" in c for c in machine.calls)  # every step is done


def test_os_family_without_an_os_release_file_is_other(tmp_path, monkeypatch):
    from dlnet import cli_util

    monkeypatch.setattr(cli_util.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli_util, "OS_RELEASE", tmp_path / "missing")
    assert cli_util.os_family() == "other"


_ = stat
