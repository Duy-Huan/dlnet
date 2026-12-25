"""`dlnet update` / `dlnet uninstall` and the netutil helpers they use (no network, no root)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import signal
import ssl
import sys
import urllib.error
from pathlib import Path

import pytest

from dlnet import cli, mcp_clients, netutil, selfmanage, selfmanage_cli

REAL_RUN_VISIBLE = selfmanage.run_visible


@pytest.fixture(autouse=True)
def _never_run_a_real_package_command(monkeypatch):
    """`uninstall(yes=True)` of kind pip runs `python -m pip uninstall -y dlnet`: without this stub
    a test that forgot its own stub removed the package under test from the environment, and every
    later test that starts `python -m dlnet` failed with "No module named dlnet"."""
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: 0)
    monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)  # the CI container runs as root


def test_the_package_command_is_stubbed_for_every_test_here():
    assert selfmanage.run_visible(["definitely", "not", "a", "command"]) == 0


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class Body(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    for k in ("DLNET_UI_STATE", "DLNET_ENV_DIR", "DLNET_WORKSPACE", "CODEX_HOME", "XDG_CONFIG_HOME",
              "DLNET_CONTAINER", "DLNET_INSTALLED_VIA", "DLNET_NPM_VERSION"):  # fmt: skip
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(selfmanage, "running_servers", list)
    return h


# ---------------------------------------------------------------------------- netutil


def test_netutil_get_json_text_and_https_only(monkeypatch):
    monkeypatch.setattr(netutil, "_open", lambda req, t: Body(b'{"a": 1}'))
    assert netutil.get_json("https://x.example/a") == {"a": 1}
    assert netutil.get_text("https://x.example/a") == '{"a": 1}'
    for fn in (netutil.get_json, netutil.get_text):
        with pytest.raises(urllib.error.URLError, match="https"):
            fn("http://x.example/a")
    with pytest.raises(urllib.error.URLError, match="https"):
        netutil.download("http://x.example/a", "/tmp/never")


def test_download_verifies_and_cleans_up(tmp_path, monkeypatch):
    data = b"x" * 3000
    monkeypatch.setattr(netutil, "_open", lambda req, t: Body(data))
    seen = []
    dest = tmp_path / "f.bin"
    assert netutil.download("https://x.example/f", dest, sha(data), progress=seen.append) == dest
    assert dest.read_bytes() == data and seen == [3000]
    assert not (tmp_path / "f.bin.part").exists()
    bad = tmp_path / "g.bin"
    with pytest.raises(OSError, match="sha256 mismatch"):
        netutil.download("https://x.example/f", bad, "0" * 64)
    assert not bad.exists() and not (tmp_path / "g.bin.part").exists()
    with pytest.raises(OSError, match="larger than"):
        netutil.download("https://x.example/f", bad, max_bytes=10)
    assert not (tmp_path / "g.bin.part").exists()
    assert netutil.download("https://x.example/f", bad).read_bytes() == data  # no hash given


# ---------------------------------------------------------------------------- versions


def test_versions():
    assert selfmanage.parse_version("v2.5.0") == (2, 5, 0)
    assert selfmanage.parse_version("2.5.0rc1") is None
    assert selfmanage.compare("2.4.0", "2.5.0") == 1
    assert selfmanage.compare("2.5", "2.5.0") == 0
    assert selfmanage.compare("2.5.1", "2.5.0") == -1  # never a downgrade
    assert selfmanage.compare("2.10.0", "2.9.0") == -1  # numeric, not textual
    with pytest.raises(selfmanage.SelfManageError):
        selfmanage.compare("2.4.0", "3.0.0-beta")


# ---------------------------------------------------------------------------- detection


def fake_run(table):
    def run(cmd, timeout=30):
        return table.get(cmd[0], (127, ""))

    return run


@pytest.mark.parametrize(
    ("table", "kind"),
    [({"rpm": (0, "dlnet-1")}, "rpm"), ({"rpm": (1, ""), "dpkg": (0, "dlnet: /opt/dlnet")}, "deb"),
     ({}, "unknown")],
)  # fmt: skip
def test_detect_frozen_opt(home, monkeypatch, tmp_path, table, kind):
    monkeypatch.setattr(selfmanage.shutil, "which", lambda name: None)
    exe = tmp_path / "dlnet"
    exe.write_text("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(selfmanage, "run_cmd", fake_run(table))
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: Path("/opt/dlnet/dlnet") if self == exe else real(self, *a, **k))  # fmt: skip
    inst = selfmanage.detect_install()
    assert inst.kind == kind and inst.prefix == "/opt/dlnet"
    if kind == "rpm":
        assert inst.remove_cmd == [["sudo", "dnf", "remove", "dlnet"]] and inst.can_self_update


@pytest.mark.parametrize(("tools", "kind"), [({"rpm"}, "rpm"), ({"dpkg"}, "deb"),
                                              ({"rpm", "dpkg"}, "unknown"), (set(), "unknown")])  # fmt: skip
def test_opt_dlnet_without_an_ownership_answer_falls_back_to_the_manager(
    home, monkeypatch, tmp_path, tools, kind
):
    exe = tmp_path / "dlnet"
    exe.write_text("")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(selfmanage, "run_cmd", lambda cmd, timeout=30: (1, ""))
    monkeypatch.setattr(
        selfmanage.shutil, "which", lambda n: f"/usr/bin/{n}" if n in tools else None
    )
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: Path("/opt/dlnet/dlnet") if self == exe else real(self, *a, **k))  # fmt: skip
    assert selfmanage.detect_install().kind == kind


def test_detect_frozen_other(home, monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    exe = tmp_path / "dlnet.exe"
    exe.write_text("")
    monkeypatch.setattr(sys, "executable", str(exe))
    assert selfmanage.detect_install().kind == "portable"
    (tmp_path / "unins000.exe").write_text("")
    inst = selfmanage.detect_install()
    assert inst.kind == "windows-setup" and inst.remove_cmd[0][1] == "/SILENT"
    (tmp_path / "unins000.exe").unlink()
    mac = Path("/Library/DLNet/dlnet")
    real = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda self, *a, **k: mac if self == exe else real(self, *a, **k))  # fmt: skip
    inst = selfmanage.detect_install()
    assert inst.kind == "pkg" and inst.remove_cmd[1][-1] == "io.github.dlnet"


def test_detect_env_and_source(home, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    assert selfmanage.detect_install().kind == "container"
    monkeypatch.setenv("DLNET_INSTALLED_VIA", "npm")
    assert selfmanage.detect_install().kind == "npm"  # the launcher's word first
    assert selfmanage.detect_install("github").kind == "container"
    monkeypatch.delenv("DLNET_INSTALLED_VIA")
    assert selfmanage.detect_install("npm").how.startswith("forced")
    monkeypatch.delenv("DLNET_CONTAINER")
    assert selfmanage.detect_install().kind == "source"  # this checkout has a .git


def test_detect_pip_family(home, monkeypatch, tmp_path):
    fake_pkg = tmp_path / "site" / "dlnet"
    fake_pkg.mkdir(parents=True)
    monkeypatch.setattr(selfmanage, "__file__", str(fake_pkg / "selfmanage.py"))
    from importlib import metadata

    class Dist:
        raw = None

        def read_text(self, name):
            return self.raw

    d = Dist()
    monkeypatch.setattr(metadata, "distribution", lambda n: d)
    assert selfmanage.detect_install().kind == "pip"
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "pipx" / "venvs" / "dlnet"))
    assert selfmanage.detect_install().kind == "pipx"
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "uv" / "tools" / "dlnet"))
    assert selfmanage.detect_install().kind == "uv"
    d.raw = json.dumps({"dir_info": {"editable": True}})
    assert selfmanage.detect_install().kind == "source"


def test_commands_for_every_kind():
    for kind in selfmanage.KINDS:
        inst = selfmanage._make(kind, "/p", "t")
        assert inst.to_dict()["kind"] == kind
    npm = selfmanage._make("npm", "/p", "t")
    assert npm.update_cmd == [["npm", "i", "-g", "@winxkin/dlnet@latest"]]
    # the scoped name first, the pre-rename name too, so an old global install is removed as well
    assert npm.remove_cmd == [
        ["npm", "uninstall", "-g", "@winxkin/dlnet"],
        ["npm", "uninstall", "-g", "dlnet-mcp"],
    ]
    assert selfmanage.NPM_LATEST == "https://registry.npmjs.org/@winxkin%2Fdlnet/latest"


def test_asset_names_match_release_script():

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("release_script", root / "scripts" / "release.py")
    rel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel)
    kinds = {"installer": {"linux": "deb", "windows": "windows-setup"}, "rpm": "rpm"}  # fmt: skip
    for (osn, arch), names in rel.asset_names("2.5.0").items():
        for role, name in names.items():
            kind = kinds[role] if isinstance(kinds[role], str) else kinds[role][osn]
            assert selfmanage.asset_for(kind, "2.5.0", osn, arch) == name
    assert selfmanage.asset_for("pip", "2.5.0", "linux", "x64") is None


def test_platform_tag(monkeypatch):
    monkeypatch.setattr(selfmanage.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(selfmanage.platform, "machine", lambda: "arm64")
    assert selfmanage.platform_tag() == ("macos", "arm64")
    monkeypatch.setattr(selfmanage.platform, "machine", lambda: "riscv64")
    with pytest.raises(selfmanage.SelfManageError):
        selfmanage.platform_tag()


def test_parse_sums():
    h = "a" * 64
    assert selfmanage.parse_sums(f"{h}  one.deb\n{h} *two.zip\nbad line\n") == {
        "one.deb": h,
        "two.zip": h,
    }


# ---------------------------------------------------------------------------- latest + update

PKG = b"package-bytes"


def release(version="9.9.9", **extra):
    names = [f"DLNet-{version}-linux-x64.{e}" for e in ("deb", "rpm")]
    assets = [{"name": n, "browser_download_url": f"https://dl.example/{n}"} for n in names]
    assets.append(
        {"name": "dlnet-9.9.9-py3-none-any.whl", "browser_download_url": "https://dl.example/w.whl"}
    )
    assets.append(
        {"name": "SHA256SUMS-linux-x64.txt", "browser_download_url": "https://dl.example/sums"}
    )
    return {"tag_name": f"v{version}", "assets": assets, **extra}


@pytest.fixture
def net(monkeypatch, home):
    st = {"release": release(), "sums": None, "npm": {"version": "9.9.9"}, "body": PKG, "ran": []}

    def get_json(url, timeout=15):
        if url == selfmanage.NPM_LATEST:
            return st["npm"]
        assert url == selfmanage.GITHUB_LATEST
        return st["release"]

    def get_text(url, timeout=15):
        return st["sums"] if st["sums"] is not None else "".join(
            f"{sha(st['body'])}  {n}\n" for n in ("DLNet-9.9.9-linux-x64.deb", "DLNet-9.9.9-linux-x64.rpm"))  # fmt: skip

    monkeypatch.setattr(netutil, "get_json", get_json)
    monkeypatch.setattr(netutil, "get_text", get_text)
    monkeypatch.setattr(netutil, "_open", lambda req, t: Body(st["body"]))
    monkeypatch.setattr(selfmanage, "run_visible", lambda cmd: st["ran"].append(cmd) or 0)
    monkeypatch.setattr(selfmanage, "platform_tag", lambda: ("linux", "x64"))
    monkeypatch.setattr(selfmanage, "__version__", "2.4.0")
    return st


def as_kind(monkeypatch, kind, prefix="/opt/dlnet"):
    monkeypatch.setattr(
        selfmanage, "detect_install", lambda via=None: selfmanage._make(kind, prefix, "test")
    )


def test_latest_release_github_and_npm(net):
    r = selfmanage.latest_release("deb")
    assert r["version"] == "9.9.9" and "DLNet-9.9.9-linux-x64.deb" in r["assets"]
    assert selfmanage.latest_release("npm") == {"version": "9.9.9", "source": "npm", "assets": {}}
    net["release"] = release(prerelease=True)
    with pytest.raises(selfmanage.SelfManageError, match="not a stable"):
        selfmanage.latest_release("deb")
    net["npm"] = {"version": "1.0.0-beta"}
    with pytest.raises(selfmanage.SelfManageError, match="no stable"):
        selfmanage.latest_release("npm")
    assert selfmanage.wheel_url({"a.txt": "u"}) is None


def _page(monkeypatch, url, api_error=None):
    """The API does not answer (`api_error`); github.com sends `releases/latest` to `url`."""

    def api(_url, timeout=15):
        raise api_error or urllib.error.HTTPError(_url, 403, "rate limit exceeded", {}, None)

    def page(_url, timeout=15):
        assert _url == selfmanage.GITHUB_PAGE
        if isinstance(url, Exception):
            raise url
        return url

    monkeypatch.setattr(netutil, "get_json", api)
    monkeypatch.setattr(netutil, "final_url", page)


def test_latest_release_without_the_api_reads_the_release_page(net, monkeypatch):
    tag = f"https://github.com/{selfmanage.REPO}/releases/tag/v9.9.9"
    _page(monkeypatch, tag)
    r = selfmanage.latest_release("rpm")
    base = f"https://github.com/{selfmanage.REPO}/releases/download/v9.9.9/"
    assert r["version"] == "9.9.9" and r["source"] == "github"
    assert r["assets"]["DLNet-9.9.9-linux-x64.rpm"] == base + "DLNet-9.9.9-linux-x64.rpm"
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("release_names", root / "scripts" / "release.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    files = {n for d in script.asset_names("9.9.9").values() for n in d.values()}
    files |= {f"SHA256SUMS-{o}-{a}.txt" for o, a in script.PLATFORMS}
    assert set(r["assets"]) == files | {"dlnet-9.9.9-py3-none-any.whl"}
    as_kind(monkeypatch, "rpm")
    out = selfmanage.update(yes=True)  # downloaded and verified against SHA256SUMS as always
    assert out["applied"] and net["ran"][0][:3] == ["sudo", "dnf", "upgrade"]
    for odd in ("https://github.com/login", tag.replace("v9.9.9", "nightly")):
        _page(monkeypatch, odd)
        with pytest.raises(selfmanage.SelfManageError, match="names no stable release"):
            selfmanage.latest_release("rpm")


def test_latest_release_keeps_the_first_reason_and_never_hides_a_bad_certificate(net, monkeypatch):
    first = urllib.error.URLError("timed out")
    _page(monkeypatch, urllib.error.URLError("page down"), api_error=first)
    with pytest.raises(urllib.error.URLError) as e:
        selfmanage.latest_release("rpm")
    assert e.value is first
    bad = urllib.error.URLError(ssl.SSLCertVerificationError("self-signed certificate"))
    _page(monkeypatch, "https://github.com/x/releases/tag/v9.9.9", api_error=bad)
    with pytest.raises(urllib.error.URLError) as e:  # not asked a second time
        selfmanage.latest_release("rpm")
    assert e.value is bad


def test_final_url_follows_https_only(monkeypatch):
    class Page(Body):
        def geturl(self):
            return "https://x.example/tag/v1"

    monkeypatch.setattr(netutil, "_open", lambda req, t: Page(b""))
    assert netutil.final_url("https://x.example/latest") == "https://x.example/tag/v1"
    with pytest.raises(urllib.error.URLError, match="https"):
        netutil.final_url("http://x.example/latest")


@pytest.mark.parametrize("error", [
    urllib.error.URLError("timed out"),
    TimeoutError("The read operation timed out"),
    urllib.error.HTTPError("https://api.github.com/x", 403, "rate limit exceeded", {}, None),
    ConnectionResetError("reset by peer"),
])  # fmt: skip
def test_a_download_that_stops_says_that_nothing_was_installed(net, monkeypatch, error):
    as_kind(monkeypatch, "rpm")

    def stops(*a, **k):
        raise error

    monkeypatch.setattr(netutil, "download", stops)
    with pytest.raises(selfmanage.SelfManageError) as e:
        selfmanage.update(yes=True)
    text = str(e.value)
    assert "nothing was installed" in text and "again" in text and "urlopen" not in text
    assert net["ran"] == []


def test_update_current_and_ahead_do_nothing(net, monkeypatch):
    as_kind(monkeypatch, "deb")
    monkeypatch.setattr(selfmanage, "__version__", "9.9.9")
    out = selfmanage.update(yes=True)
    assert out["status"] == "current" and not out["applied"] and net["ran"] == []
    monkeypatch.setattr(selfmanage, "__version__", "10.0.0")
    assert selfmanage.update(yes=True)["status"] == "ahead" and net["ran"] == []


@pytest.mark.parametrize(
    ("kind", "head"),
    [("deb", ["sudo", "apt", "install"]), ("rpm", ["sudo", "dnf", "upgrade"]),
     ("windows-setup", None)],
)  # fmt: skip
def test_update_package_kinds_download_verify_then_run(net, monkeypatch, kind, head):
    as_kind(monkeypatch, kind)
    ext = {"deb": "deb", "rpm": "rpm", "windows-setup": "setup.exe"}[kind]
    stem = "DLNet-9.9.9-linux-x64"
    name = f"{stem}.{ext}" if kind != "windows-setup" else f"{stem}-setup.exe"
    net["release"]["assets"].append(
        {"name": name, "browser_download_url": "https://dl.example/" + name}
    )
    net["sums"] = f"{sha(PKG)}  {name}\n"
    plan = selfmanage.update()  # without --yes: nothing downloaded, nothing run
    assert not plan["applied"] and net["ran"] == [] and plan["asset"] == name
    out = selfmanage.update(yes=True, log=lambda *a: None)
    assert out["applied"] and len(net["ran"]) == 1
    cmd = net["ran"][0]
    assert Path(cmd[-1] if kind in ("deb", "rpm") else cmd[0]).name == name
    if head:
        assert cmd[: len(head)] == head
    assert not Path(cmd[-1] if head else cmd[0]).exists()  # temp dir cleaned


def test_update_hash_mismatch_aborts_and_cleans(net, monkeypatch, tmp_path):
    as_kind(monkeypatch, "deb")
    net["sums"] = f"{'0' * 64}  DLNet-9.9.9-linux-x64.deb\n"
    created = []
    real = selfmanage.tempfile.mkdtemp
    monkeypatch.setattr(
        selfmanage.tempfile, "mkdtemp", lambda **k: created.append(real(**k)) or created[-1]
    )
    net["release"]["assets"].append({"name": "DLNet-9.9.9-linux-x64.deb", "browser_download_url": "https://dl.example/d"})  # fmt: skip
    with pytest.raises(selfmanage.SelfManageError, match="sha256 mismatch"):
        selfmanage.update(yes=True, log=lambda *a: None)
    assert net["ran"] == [] and created and not Path(created[0]).exists()


def test_update_missing_entry_or_asset_refuses(net, monkeypatch):
    as_kind(monkeypatch, "deb")
    deb = [a for a in net["release"]["assets"] if a["name"].endswith(".deb")]
    net["release"]["assets"] = [a for a in net["release"]["assets"] if a not in deb]
    with pytest.raises(selfmanage.SelfManageError, match="has no"):  # asset not in the release
        selfmanage.update(yes=True)
    net["release"]["assets"] += deb
    net["sums"] = f"{sha(PKG)}  something-else.deb\n"
    with pytest.raises(selfmanage.SelfManageError, match="no entry"):
        selfmanage.update(yes=True)
    assert net["ran"] == []


def test_update_print_only_kinds(net, monkeypatch):
    as_kind(monkeypatch, "pip")
    assert selfmanage.update(yes=True)["commands"][0][-1] == "dlnet @ https://dl.example/w.whl"
    net["release"]["assets"] = []
    with pytest.raises(selfmanage.SelfManageError, match="no wheel"):
        selfmanage.update()
    as_kind(monkeypatch, "source")
    assert selfmanage.update()["commands"][0] == ["git", "pull"]
    as_kind(monkeypatch, "container")
    out = selfmanage.update(yes=True)
    assert out["commands"] == [["podman", "pull", selfmanage.IMAGE]] and "restart" in out["hint"]
    assert not out["applied"] and net["ran"] == []
    as_kind(monkeypatch, "unknown")
    assert "could not tell" in selfmanage.update()["hint"]
    as_kind(monkeypatch, "npm")
    monkeypatch.setenv("DLNET_NPM_VERSION", "1.0.0")
    assert selfmanage.update()["commands"] == [["npm", "i", "-g", "@winxkin/dlnet@latest"]]
    assert selfmanage.update(yes=True)["applied"] and net["ran"] == [
        ["npm", "i", "-g", "@winxkin/dlnet@latest"]
    ]


def test_update_warns_when_a_server_runs(net, monkeypatch):
    as_kind(monkeypatch, "container")
    monkeypatch.setattr(selfmanage, "running_servers", lambda: [{"port": 8765, "pid": 1}])
    assert "port 8765" in selfmanage.update()["warning"]


def test_check_via_cli_exit_codes(net, monkeypatch, capsys):
    as_kind(monkeypatch, "deb")
    assert cli.main(["update", "--check"]) == 1
    assert "an update exists" in capsys.readouterr().out
    assert cli.main(["update", "--check", "--json"]) == 1
    d = json.loads(capsys.readouterr().out)
    assert d["latest"] == "9.9.9" and d["status"] == "newer" and "release" not in d
    monkeypatch.setattr(selfmanage, "__version__", "9.9.9")
    assert cli.main(["update", "--check"]) == 0
    assert "up to date" in capsys.readouterr().out
    monkeypatch.setattr(selfmanage, "__version__", "10.0.0")
    assert cli.main(["update", "--check"]) == 0
    assert "nothing to do" in capsys.readouterr().out

    def down(url, timeout=15):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(netutil, "get_json", down)
    monkeypatch.setattr(netutil, "final_url", down)
    assert cli.main(["update", "--check"]) == 2
    assert "no network" in capsys.readouterr().err
    assert cli.main(["update"]) == 2


def test_update_cli_text_paths(net, monkeypatch, capsys):
    as_kind(monkeypatch, "pip")
    assert cli.main(["update"]) == 0
    out = capsys.readouterr().out
    assert "2.4.0 -> 9.9.9" in out and "would run" in out and "prints the command only" in out
    assert cli.main(["update", "--yes"]) == 1  # a print-only kind never claims success
    assert "run:" in capsys.readouterr().out
    monkeypatch.setattr(selfmanage, "running_servers", lambda: [{"port": 8765, "pid": 1}])
    as_kind(monkeypatch, "container")
    cli.main(["update"])
    out = capsys.readouterr().out
    assert "warning" in out and "never updates itself" in out
    as_kind(monkeypatch, "deb")
    net["release"]["assets"].append({"name": "DLNet-9.9.9-linux-x64.deb", "browser_download_url": "https://dl.example/d"})  # fmt: skip
    net["sums"] = f"{sha(PKG)}  DLNet-9.9.9-linux-x64.deb\n"
    assert cli.main(["update", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "ran:" in out and "dlnet env status" in out
    assert cli.main(["update", "--yes", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["applied"] is True
    monkeypatch.setattr(selfmanage, "__version__", "9.9.9")
    assert cli.main(["update"]) == 0 and "up to date" in capsys.readouterr().out
    monkeypatch.setattr(selfmanage, "__version__", "10.0.0")
    assert cli.main(["update"]) == 0 and "newer than" in capsys.readouterr().out
    as_kind(monkeypatch, "pip")
    monkeypatch.setattr(selfmanage, "__version__", "2.4.0")
    assert cli.main(["update", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["applied"] is False
    as_kind(monkeypatch, "unknown")
    assert cli.main(["update", "--yes", "--json"]) == 0  # nothing to run: not a failure
    as_kind(monkeypatch, "pip")
    assert cli.main(["update", "--yes", "--json"]) == 1  # a command to run by hand, not run


# ---------------------------------------------------------------------------- servers


def test_listener_pid_cmdline_and_stop(monkeypatch, tmp_path):
    monkeypatch.setattr(selfmanage, "run_cmd", lambda c, timeout=30: (0, "4242\n"))
    assert selfmanage.listener_pid(8765) == 4242
    monkeypatch.setattr(selfmanage, "run_cmd", lambda c, timeout=30: (127, ""))
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    port = s.getsockname()[1]
    try:
        if Path("/proc/net/tcp").exists():
            assert selfmanage.listener_pid(port) == os.getpid()
            assert "python" in selfmanage.cmdline(os.getpid()).lower() or selfmanage.cmdline(
                os.getpid()
            )
    finally:
        s.close()
    assert selfmanage.listener_pid(1) is None
    monkeypatch.setattr(selfmanage, "run_cmd", lambda c, timeout=30: (0, "ps-args"))
    assert selfmanage.cmdline(2**22 + 12345) == "ps-args"


def test_running_servers_matches_dlnet_processes_only(home, monkeypatch):
    monkeypatch.undo()  # the `home` fixture's stub of running_servers
    monkeypatch.setenv("DLNET_UI_STATE", str(home / "ui.json"))
    (home / "ui.json").write_text(json.dumps({"mcp": {"port": 9001}}))
    pids = {9001: 111, 8780: 222}
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: pids.get(p))
    monkeypatch.setattr(
        selfmanage, "cmdline", lambda pid: "python -m dlnet serve" if pid == 111 else "nginx"
    )
    assert selfmanage.running_servers() == [{"port": 9001, "pid": 111}]


# ---------------------------------------------------------------------------- uninstall


def seed_clients(home, with_backup=False):
    mcp_clients.connect_stdio("claude", "dlnet", ["mcp", "--stdio"])
    f = mcp_clients.config_path("claude")
    d = json.loads(f.read_text())
    d["mcpServers"]["other"] = {"command": "other-server"}
    d["mcpServers"]["mine"] = {"command": "npx", "args": ["-y", "dlnet-mcp"]}
    d["topLevel"] = [1, 2]
    f.write_text(json.dumps(d))
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"])
    mcp_clients.connect_stdio("cursor", "dlnet", ["mcp", "--stdio"])
    if with_backup:
        f.with_name(f.name + ".dlnet-backup").write_text("{}")
    return f


def test_uninstall_plan_changes_nothing(home, monkeypatch):
    as_kind(monkeypatch, "rpm")
    f = seed_clients(home)
    before = f.read_text()
    out = selfmanage.uninstall()
    assert out["dry_run"] and f.read_text() == before
    acts = [s["action"] for s in out["steps"]]
    assert acts.count("remove-client-entry") == 3 and all(not s["done"] for s in out["steps"])
    assert (
        out["package"]["commands"] == [["sudo", "dnf", "remove", "dlnet"]]
        and not out["package"]["run"]
    )
    assert {h["name"] for h in out["hand_made"]} == {"mine"}  # reported, not removed


def test_uninstall_yes_removes_entries_keeps_the_rest(home, monkeypatch):
    as_kind(monkeypatch, "rpm")
    ran = []
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: ran.append(c) or 0)
    f = seed_clients(home, with_backup=True)
    backup = f.with_name(f.name + ".dlnet-backup")
    state = home / ".dlnet" / "ui.json"
    state.parent.mkdir()
    state.write_text("{}")
    out = selfmanage.uninstall(yes=True)
    d = json.loads(f.read_text())
    assert "dlnet" not in d["mcpServers"] and d["mcpServers"]["other"] == {
        "command": "other-server"
    }
    assert "mine" in d["mcpServers"] and d["topLevel"] == [1, 2]
    for c in ("claude", "codex", "cursor"):
        assert mcp_clients.entry(c) is None
    assert not state.exists() and not (home / ".dlnet").exists()
    assert backup.exists() and str(backup) in out["backups"]  # never deleted
    assert ran == [["sudo", "dnf", "remove", "-y", "dlnet"]] and out["package"]["done"]
    assert "[codex]" not in mcp_clients.config_path("codex").read_text()
    assert (
        selfmanage.uninstall(yes=True)["steps"][0]["action"] != "remove-client-entry"
    )  # idempotent


def test_uninstall_keep_clients_and_container_never_runs(home, monkeypatch):
    as_kind(monkeypatch, "container")
    ran = []
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: ran.append(c) or 0)
    seed_clients(home)
    out = selfmanage.uninstall(yes=True, keep_clients=True)
    assert mcp_clients.entry("claude") is not None and ran == []
    assert (
        out["package"]["commands"][0][:2] == ["podman", "rm"] and "volume" in out["package"]["note"]
    )


def test_uninstall_bad_client_file_is_reported_not_fatal(home, monkeypatch):
    as_kind(monkeypatch, "pip")
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: 3)
    (home / ".cursor").mkdir()
    (home / ".cursor" / "mcp.json").write_text("{not json")
    mcp_clients.connect_stdio("claude", "dlnet", ["mcp", "--stdio"])
    out = selfmanage.uninstall(yes=True)
    assert any(s.get("error") and "not valid JSON" in s["error"] for s in out["steps"])
    assert mcp_clients.entry("claude") is None  # the others still went
    assert out["package"]["done"] is False
    # a failing step is reported with its error
    monkeypatch.setattr(mcp_clients, "disconnect", lambda c: (_ for _ in ()).throw(OSError("ro")))
    mcp_clients.connect_stdio("claude", "dlnet", ["mcp", "--stdio"])
    assert any(s.get("error") == "ro" for s in selfmanage.uninstall(yes=True)["steps"])


def test_uninstall_env_needs_flag_and_marker(home, monkeypatch):
    as_kind(monkeypatch, "pip")
    env = home / ".dlnet" / "env"
    env.mkdir(parents=True)
    (env / "keep.txt").write_text("x")
    out = selfmanage.uninstall(yes=True)
    assert [s["action"] for s in out["steps"] if "env" in s["action"]] == [
        "keep-env"
    ] and env.exists()
    out = selfmanage.uninstall(yes=True, purge_env=True)  # no marker: refused
    assert any(s["action"] == "refuse-env" for s in out["steps"]) and (env / "keep.txt").exists()
    (env / selfmanage.ENV_MARKER).write_text("{}")
    out = selfmanage.uninstall(yes=True, purge_env=True)
    assert not env.exists() and not (home / ".dlnet").exists()


def test_uninstall_workspace_guards(home, monkeypatch, tmp_path):
    as_kind(monkeypatch, "pip")
    ws = home / "dlnet-workspace"
    ws.mkdir()
    (ws / "data.csv").write_text("a")
    out = selfmanage.uninstall(yes=True)
    assert any(s["action"] == "keep-workspace" for s in out["steps"]) and ws.exists()
    for bad in ("/", str(home), str(tmp_path), str(ws / "data"), str(ws.parent / "other")):
        out = selfmanage.uninstall(yes=True, purge_workspace=bad)
        assert any(s["action"] == "refuse-workspace" for s in out["steps"]), bad
        assert ws.exists() and home.exists()
    out = selfmanage.uninstall(yes=False, purge_workspace=str(ws))  # a plan does not delete
    assert ws.exists() and any(
        s["action"] == "delete-workspace" and not s["done"] for s in out["steps"]
    )
    selfmanage.uninstall(yes=True, purge_workspace=str(ws))
    assert not ws.exists() and home.exists()
    # DLNET_WORKSPACE moves what the path must equal
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setenv("DLNET_WORKSPACE", str(other))
    selfmanage.uninstall(yes=True, purge_workspace=str(other))
    assert not other.exists()


def test_hand_made_scan_skips_unreadable_files(home):
    (home / ".cursor").mkdir()
    (home / ".cursor" / "mcp.json").write_text("{not json")
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"])
    f = mcp_clients.config_path("codex")
    f.write_text(f.read_text() + '\n[mcp_servers.mine]\ncommand = "dlnet-mcp"\n')
    assert [h["name"] for h in selfmanage._hand_made()] == ["mine"]
    (home / ".gemini").mkdir()
    (home / ".gemini" / "settings.json").write_text(json.dumps({"mcpServers": "oops"}))
    assert [h["name"] for h in selfmanage._hand_made()] == ["mine"]


def test_uninstall_cli_output(home, monkeypatch, capsys):
    as_kind(monkeypatch, "rpm")
    seed_clients(home, with_backup=True)
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: 0)
    assert cli.main(["uninstall"]) == 0
    out = capsys.readouterr().out
    assert "plan" in out and "dnf remove dlnet" in out and "you added it by hand: 'mine'" in out
    assert ".dlnet-backup" in out
    assert cli.main(["uninstall", "--dry-run", "--yes"]) == 0  # --dry-run wins
    assert mcp_clients.entry("claude") is not None
    capsys.readouterr()
    assert cli.main(["uninstall", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "ran: sudo dnf remove dlnet" in out and "[done ]" in out
    assert cli.main(["uninstall", "--yes", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is False
    as_kind(monkeypatch, "portable", "/x/DLNet")
    assert cli.main(["uninstall"]) == 0
    out = capsys.readouterr().out
    assert "delete the folder /x/DLNet" in out
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: 1)
    as_kind(monkeypatch, "rpm")
    assert cli.main(["uninstall", "--yes"]) == 1  # the package step failed


def test_uninstall_cli_reports_errors(home, monkeypatch, capsys):
    as_kind(monkeypatch, "pip")
    (home / ".cursor").mkdir()
    (home / ".cursor" / "mcp.json").write_text("{not json")
    monkeypatch.setattr(selfmanage, "run_visible", lambda c: 0)
    assert cli.main(["uninstall", "--yes"]) == 1
    assert "[error]" in capsys.readouterr().out


def test_run_dispatch_and_parser_flags():
    ap = cli.build_parser()
    a = ap.parse_args(["uninstall", "--purge-env", "--purge-workspace", "/w", "--keep-clients"])
    assert a.purge_env and a.purge_workspace == "/w" and a.keep_clients
    assert ap.parse_args(["update", "--via", "npm"]).via == "npm"
    assert selfmanage_cli.run.__name__ == "run"


def test_run_cmd_and_run_visible_real_processes(capsys, monkeypatch):
    monkeypatch.setattr(selfmanage, "run_visible", REAL_RUN_VISIBLE)  # harmless commands only
    rc, out = selfmanage.run_cmd([sys.executable, "-c", "print('hi')"])
    assert rc == 0 and out.startswith("hi")
    assert selfmanage.run_cmd(["/no/such/program"]) == (127, "")
    assert (
        selfmanage.run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)[0]
        == 124
    )
    assert selfmanage.run_visible([sys.executable, "-c", "raise SystemExit(3)"]) == 3
    assert selfmanage.run_visible(["/no/such/program"]) == 127
    assert "cannot run" in capsys.readouterr().err


def test_uninstall_stops_dlnet_servers(home, monkeypatch):
    as_kind(monkeypatch, "pip")
    monkeypatch.setattr(selfmanage, "running_servers", lambda: [{"port": 8765, "pid": 77}])
    killed = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))
    selfmanage.uninstall()
    assert killed == []  # a plan stops nothing
    out = selfmanage.uninstall(yes=True)
    assert killed == [(77, signal.SIGTERM)] and out["steps"][0]["action"] == "stop-server"


def test_the_opener_seams_call_the_shared_opener(monkeypatch):
    from dlnet import mcp_tools

    seen = []

    class Opener:
        def open(self, req, timeout=None):
            seen.append((req, timeout))
            return "opened"

    monkeypatch.setattr(netutil, "_fetch_opener", Opener())
    assert netutil._open("r1", 3) == "opened"
    assert mcp_tools._open("r2", 4) == "opened"  # the wrapper looks netutil._open up at call time
    assert seen == [("r1", 3), ("r2", 4)]


def test_package_managers_are_not_asked_to_confirm_twice():
    """Was: `dlnet uninstall --yes` ran `sudo dnf remove dlnet`, dnf asked "Is this ok [y/N]", got no
    answer in a container / CI and aborted: the package stayed installed (found by the Fedora job)."""
    a = selfmanage.assume_yes
    assert a(["sudo", "dnf", "remove", "dlnet"]) == ["sudo", "dnf", "remove", "-y", "dlnet"]
    assert a(["sudo", "apt", "install", "./x.deb"]) == ["sudo", "apt", "install", "-y", "./x.deb"]
    assert a(["dnf", "upgrade", "./x.rpm"]) == ["dnf", "upgrade", "-y", "./x.rpm"]
    assert a(["sudo", "dnf", "remove", "-y", "dlnet"]) == ["sudo", "dnf", "remove", "-y", "dlnet"]
    assert a(["sudo", "dnf"]) == ["sudo", "dnf"] and a([]) == []
    assert a(["sudo", "rm", "-rf", "/x"]) == ["sudo", "rm", "-rf", "/x"]


def test_bug_010_is_not_reproducible_on_the_current_code(home, monkeypatch, capsys):
    """The QA 2.5.0 report (RPM built before commit 06b498a) quotes "cannot run sudo apt remove -y
    dlnet" for a root uninstall in a container with no `sudo`. End to end on the current code, with
    the real run_visible and a machine that has no sudo: root runs `apt remove -y dlnet` itself
    and never mentions sudo. (test_bug_010_* in test_regression.py covers the pieces.)"""
    import os
    import subprocess

    as_kind(monkeypatch, "deb")
    monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(selfmanage, "run_visible", REAL_RUN_VISIBLE)
    ran = []

    def fake_run(cmd, **kw):
        if cmd[0] == "sudo":
            raise FileNotFoundError(2, "No such file or directory", "sudo")
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = selfmanage.uninstall(yes=True)
    assert ran == [["apt", "remove", "-y", "dlnet"]] and out["package"]["done"]
    assert "sudo" not in capsys.readouterr().err


def test_the_reason_of_a_network_error_is_in_words_and_of_other_errors_empty():
    assert selfmanage.reason_of(urllib.error.URLError("timed out")) == "timed out"
    assert selfmanage.reason_of(TimeoutError("timed out")) == "timed out"
    http = urllib.error.HTTPError("https://x", 503, "Service Unavailable", {}, None)
    assert selfmanage.reason_of(http) == "HTTP 503 Service Unavailable"
    assert selfmanage.reason_of(urllib.error.URLError(ssl.SSLCertVerificationError("bad"))) == ""
    assert selfmanage.reason_of(OSError(28, "No space left on device")) == ""


def test_an_update_that_fails_for_another_reason_keeps_its_own_text(monkeypatch, capsys):
    """A full disk is not a network problem: no advice about the network."""

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(selfmanage, "update", full)
    assert cli.main(["update", "--yes"]) == 2
    err = capsys.readouterr().err
    assert "No space left on device" in err and "check the network" not in err
