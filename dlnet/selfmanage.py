"""Update and uninstall DLNet itself: how it was installed, what the latest release is, what to run.

    detect_install()      the install kind (deb, rpm, pkg, windows-setup, portable, pip, pipx, uv,
                          source, container, npm, unknown), its prefix and the commands for it
    latest_release(kind)  the newest stable GitHub release (or npm version) and its assets
    update(...)           download + verify + apply (portable, Windows setup) or run / print the command
    uninstall(...)        user-level clean-up (servers, client entries, state), then the package command

Nothing here runs by itself: no update check at start-up, no phone-home. The package manager owns
the files under /opt/dlnet, /Library/DLNet and `{autopf}\\DLNet`; DLNet only prints (or, with
`--yes`, runs) the command for them and never edits those folders. Uninstall is two steps in a
fixed order: user data first (`dlnet uninstall`), the package second.
"""

from __future__ import annotations

import contextlib
import http.client
import importlib.util
import json
import os
import platform
import re
import shlex
import shutil
import signal
import ssl
import subprocess
import sys
import tempfile
import urllib.error
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import __version__, cli_util, mcp_clients, netutil, ports

REPO = "Duy-Huan/DLNet"
GITHUB_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
GITHUB_PAGE = f"https://github.com/{REPO}/releases/latest"  # redirects to .../releases/tag/vX.Y.Z
GITHUB_BY_TAG = f"https://api.github.com/repos/{REPO}/releases/tags/{{tag}}"
NPM_LATEST = "https://registry.npmjs.org/@winxkin%2Fdlnet/latest"
IMAGE = "ghcr.io/duy-huan/dlnet:latest"
KINDS = ("deb", "rpm", "pkg", "windows-setup", "portable", "pip", "pipx", "uv", "source",
         "container", "npm", "unknown")  # fmt: skip
VIA = ("github", "npm")
ENV_MARKER = "dlnet-env.json"  # envsetup.MARKER (kept literal: no torch-side import here)


class SelfManageError(Exception):
    """A step failed; the message says which and what to do."""


# ---------------------------------------------------------------------------- seams


def run_cmd(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    """(exit code, output); (127, '') when the program does not exist. The seam tests replace."""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            env=cli_util.child_env(),
        )
    except (FileNotFoundError, PermissionError):
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def run_visible(cmd: list[str]) -> int:
    """Run a command with the terminal attached (sudo may ask for a password). A seam as well."""
    try:
        out = (
            2 if sys.stdout is sys.stderr else None
        )  # `--json` (logs_to_stderr): stdout is for the JSON
        return subprocess.run(cmd, check=False, env=cli_util.child_env(), stdout=out).returncode
    except OSError as e:
        if cmd[:1] == ["sudo"] and not shutil.which("sudo"):
            print(
                f"dlnet: sudo is not installed here; run this as root yourself: {shlex.join(cmd[1:])}",
                file=sys.stderr,
            )
        else:
            print(f"dlnet: cannot run {shlex.join(cmd)}: {e}", file=sys.stderr)
        return 127


# ---------------------------------------------------------------------------- versions


def parse_version(text: str) -> tuple[int, ...] | None:
    """`v2.5.0` / `2.5.0` -> (2, 5, 0); a prerelease or anything else -> None."""
    m = re.fullmatch(r"v?(\d+(?:\.\d+)*)", str(text).strip())
    return tuple(int(x) for x in m.group(1).split(".")) if m else None


def compare(current: str, latest: str) -> int:
    """1 when `latest` is newer, 0 when equal, -1 when lower (never downgrade). Raises on a
    version that is not a stable one."""
    a, b = parse_version(current), parse_version(latest)
    if a is None or b is None:
        raise SelfManageError(f"cannot compare versions {current!r} and {latest!r}")
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return (b > a) - (b < a)


# ---------------------------------------------------------------------------- install kind


@dataclass
class Install:
    kind: str
    prefix: str
    how: str
    can_self_update: bool
    remove_cmd: list = field(default_factory=list)  # list of argv lists, run in order
    update_cmd: list = field(default_factory=list)  # argv lists with {file} / {url} placeholders
    note: str = ""  # what to do by hand where no command exists

    def to_dict(self) -> dict:
        return asdict(self)


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _pip_commands() -> tuple[list[str], list[str]]:
    """(uninstall, install) for the environment DLNet runs in; one made by uv has no pip of its own."""
    if importlib.util.find_spec("pip") is None:
        uv, here = ["uv", "pip"], ["--python", sys.executable]
        return [*uv, "uninstall", *here], [*uv, "install", *here]
    py = [sys.executable, "-m", "pip"]
    return [*py, "uninstall", "-y"], [*py, "install"]


def _commands(kind: str, prefix: Path) -> tuple[list, list, str, bool]:
    """(remove_cmd, update_cmd, note, can_self_update) of a kind."""
    remove, install = _pip_commands()
    table = {
        "deb": ([["sudo", "apt", "remove", "dlnet"]], [["sudo", "apt", "install", "{file}"]], "", True),
        "rpm": ([["sudo", "dnf", "remove", "dlnet"]], [["sudo", "dnf", "upgrade", "{file}"]], "", True),
        "pkg": ([["sudo", "rm", "-rf", "/Library/DLNet", "/usr/local/bin/dlnet"],
                 ["sudo", "pkgutil", "--forget", "io.github.dlnet"]],
                [], "new releases no longer ship a macOS installer", False),
        "windows-setup": ([[str(prefix / "unins000.exe"), "/SILENT"]],
                          [["{file}", "/SILENT", "/CLOSEAPPLICATIONS"]], "", True),
        "portable": ([], [], f"delete the folder {prefix} (and the PATH entry you added, if any)", False),
        "pip": ([[*remove, "dlnet"]], [[*install, "-U", "dlnet @ {url}"]], "", False),
        "pipx": ([["pipx", "uninstall", "dlnet"]], [["pipx", "install", "--force", "{url}"]], "", False),
        "uv": ([["uv", "tool", "uninstall", "dlnet"]], [["uv", "tool", "install", "--force", "{url}"]], "", False),
        "source": ([[*remove, "dlnet"]], [["git", "pull"], [*install, "-e", "."]],
                   f"the checkout {prefix} stays: delete it yourself", False),
        "npm": ([["npm", "uninstall", "-g", "@winxkin/dlnet"], ["npm", "uninstall", "-g", "dlnet-mcp"]],
                 [["npm", "i", "-g", "@winxkin/dlnet@latest"]], "", True),
        "container": ([["podman", "rm", "-f", "dlnet"]], [["podman", "pull", IMAGE]],
                      ("then restart it (podman compose up -d). The workspace volume is user data: "
                       "remove it only if you mean to (podman volume rm <volume>)"), False),
        "unknown": ([], [], "DLNet could not tell how it was installed: use the tool you installed it with", False),
    }  # fmt: skip
    return table[kind]


def _make(kind: str, prefix: Path | str, how: str) -> Install:
    rm, up, note, can = _commands(kind, Path(prefix))
    return Install(kind, str(prefix), how, can, rm, up, note)


def _frozen_kind(exe: Path) -> Install:
    prefix = exe.parent
    if (prefix / "unins000.exe").exists():
        return _make("windows-setup", prefix, "unins000.exe beside the program")
    if str(prefix).startswith("/Library/DLNet"):
        return _make("pkg", prefix, "program under /Library/DLNet")
    if str(prefix) == "/opt/dlnet":
        # Ask about the program and about the /usr/bin link the package scripts create.
        for path in (str(exe), "/usr/bin/dlnet"):
            if run_cmd(["rpm", "-qf", path])[0] == 0:
                return _make("rpm", prefix, "rpm -qf owns the program")
            if run_cmd(["dpkg", "-S", path])[0] == 0:
                return _make("deb", prefix, "dpkg -S owns the program")
        # Ownership queries can fail on a fresh or odd package database; /opt/dlnet is only
        # ever created by our packages, so the manager present on the system decides.
        if shutil.which("rpm") and not shutil.which("dpkg"):
            return _make("rpm", prefix, "/opt/dlnet on a system with rpm and no dpkg")
        if shutil.which("dpkg") and not shutil.which("rpm"):
            return _make("deb", prefix, "/opt/dlnet on a system with dpkg and no rpm")
        return _make("unknown", prefix, "/opt/dlnet, but neither rpm nor dpkg owns it")
    return _make("portable", prefix, "a frozen program outside a package prefix")


def _source_kind() -> Install:
    pkg = Path(__file__).resolve().parent
    where = str(pkg).replace("\\", "/")
    prefix = str(sys.prefix).replace("\\", "/")
    if (pkg.parent / ".git").exists():
        return _make("source", pkg.parent, ".git next to the package")
    editable = False
    with contextlib.suppress(Exception):
        from importlib import metadata

        raw = metadata.distribution("dlnet").read_text("direct_url.json")
        editable = bool(raw and (json.loads(raw).get("dir_info") or {}).get("editable"))
    if editable:
        return _make("source", pkg.parent, "editable install (direct_url.json)")
    if "pipx/venvs" in prefix or "pipx/venvs" in where:
        return _make("pipx", sys.prefix, "inside a pipx environment")
    if "uv/tools" in prefix or "uv/tools" in where:
        return _make("uv", sys.prefix, "inside a uv tool environment")
    return _make("pip", sys.prefix, "a pip-installed package")


def detect_install(via: str | None = None) -> Install:
    """How this DLNet was installed. `via` ("npm" or "github") forces the channel."""
    if via == "npm" or (via is None and os.environ.get("DLNET_INSTALLED_VIA") == "npm"):
        return _make(
            "npm", sys.prefix, "forced with --via npm" if via else "DLNET_INSTALLED_VIA=npm"
        )
    if os.environ.get("DLNET_CONTAINER") == "1":
        return _make("container", "/", "DLNET_CONTAINER=1")
    if _frozen():
        return _frozen_kind(Path(sys.executable).resolve())
    from . import gpuenv

    handed_over = (
        gpuenv.launcher()
    )  # a server inside the GPU environment: the program is the rpm/deb/exe
    if handed_over:
        return _frozen_kind(Path(handed_over))
    return _source_kind()


# ---------------------------------------------------------------------------- latest release


def platform_tag() -> tuple[str, str]:
    """(os, arch) as the release asset names spell them: linux|macos|windows, x64|arm64."""
    osn = {"linux": "linux", "darwin": "macos", "windows": "windows"}.get(platform.system().lower())
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine().lower()
    )
    if not osn or not arch:
        raise SelfManageError(f"no release package for {platform.system()} {platform.machine()}")
    return osn, arch


def _fetched(get, *args, **kw):
    """`get(...)` of netutil, where a cut connection and an answer that is not what was asked for are
    network errors (OSError) too: http.client and json raise others for them."""
    try:
        d = get(*args, **kw)
        if get is netutil.get_json and not isinstance(d, dict):
            raise ValueError("not an object")
        return d
    except http.client.HTTPException as e:
        raise urllib.error.URLError(
            f"the answer was cut off or is not HTTP: {type(e).__name__}"
        ) from e
    except ValueError as e:
        raise urllib.error.URLError("the answer is not JSON; a login page of this network?") from e


def latest_release(kind: str) -> dict:
    """{"version", "source", "assets": {name: url}} of the newest stable release."""
    if kind == "npm":
        d = _fetched(netutil.get_json, NPM_LATEST)
        v = str(d.get("version", ""))
        if parse_version(v) is None:
            raise SelfManageError(f"npm reports no stable version ({v!r})")
        return {"version": v, "source": "npm", "assets": {}}
    try:
        d = _fetched(netutil.get_json, GITHUB_LATEST)
    except OSError as e:
        if isinstance(getattr(e, "reason", e), ssl.SSLError):
            raise  # a certificate that cannot be verified is never worked around
        try:
            return _latest_from_page()
        except OSError:
            raise e from None  # the first reason is the one to show
    tag = str(d.get("tag_name", ""))
    if d.get("prerelease") or d.get("draft") or parse_version(tag) is None:
        raise SelfManageError(f"GitHub's latest release {tag!r} is not a stable release")
    assets = {a["name"]: a["browser_download_url"] for a in d.get("assets", []) if a.get("name")}
    return {"version": tag.lstrip("v"), "source": "github", "assets": assets}


def _latest_from_page() -> dict:
    """`latest_release` without the API, which may be blocked and answers only 60 calls per hour and
    address (a campus shares one address): `releases/latest` redirects to the tag of the newest
    stable release and its files have fixed names. They are verified against SHA256SUMS as always."""
    url = _fetched(netutil.final_url, GITHUB_PAGE)
    tag = url.rsplit("/", 1)[-1]
    if "/releases/tag/" not in url or parse_version(tag) is None:
        raise SelfManageError(f"{GITHUB_PAGE} names no stable release (it leads to {url})")
    version = tag.lstrip("v")
    names = [f"dlnet-{version}-py3-none-any.whl"]
    for osn, arch in sorted(SHIPPED):
        kinds = ("windows-setup",) if osn == "windows" else ("deb", "rpm")
        names += [str(asset_for(k, version, osn, arch)) for k in kinds]
        names.append(f"SHA256SUMS-{osn}-{arch}.txt")
    base = f"https://github.com/{REPO}/releases/download/{tag}/"
    return {"version": version, "source": "github", "assets": {n: base + n for n in names}}


def reason_of(e: BaseException) -> str:
    """A network error in words (`timed out`, not `<urlopen error timed out>`), "" for any other
    error (a sha256 mismatch, a full disk) and for a certificate error, which has its own text."""
    why = getattr(e, "reason", e)
    if isinstance(why, ssl.SSLError):
        return ""
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code} {e.reason}"
    if isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError)):
        return str(why)
    return ""


def release_for_version(version: str) -> dict:
    """{"version", "source", "assets"} of the GitHub release v<version> (the wheel of THIS program)."""
    d = _fetched(netutil.get_json, GITHUB_BY_TAG.format(tag=f"v{version}"))
    assets = {a["name"]: a["browser_download_url"] for a in d.get("assets", []) if a.get("name")}
    digests = {a["name"]: a["digest"].split(":", 1)[1].lower() for a in d.get("assets", [])
               if a.get("name") and str(a.get("digest") or "").startswith("sha256:")}  # fmt: skip
    return {"version": version, "source": "github", "assets": assets, "digests": digests}


def current_version(kind: str) -> str:
    return (os.environ.get("DLNET_NPM_VERSION") if kind == "npm" else None) or __version__


def asset_for(kind: str, version: str, osn: str, arch: str) -> str | None:
    """The release asset a kind installs from (names as scripts/release.py:asset_names)."""
    stem = f"DLNet-{version}-{osn}-{arch}"
    if kind == "deb":
        return f"{stem}.deb"
    if kind == "rpm":
        return f"{stem}.rpm"
    if kind == "windows-setup":
        return f"{stem}-setup.exe"
    return None


def wheel_url(assets: dict) -> str | None:
    return next((u for n, u in assets.items() if n.endswith(".whl")), None)


def wheel_digest(release: dict) -> str | None:
    """The sha256 GitHub reports for the wheel of a release (`digests` of release_for_version)."""
    name = next((n for n in release["assets"] if n.endswith(".whl")), None)
    digest = (release.get("digests") or {}).get(name or "")
    return digest if digest and re.fullmatch(r"[0-9a-f]{64}", digest) else None


def parse_sums(text: str) -> dict:
    """`sha256  filename` lines (sha256sum format, `*` for binary) -> {filename: sha256}."""
    out = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            out[parts[1].strip().lstrip("*")] = parts[0].lower()
    return out


def check(via: str | None = None) -> dict:
    """The facts `dlnet update --check` reports; raises SelfManageError / OSError on a failed lookup."""
    inst = detect_install(via)
    rel = latest_release(inst.kind)
    cur = current_version(inst.kind)
    c = compare(cur, rel["version"])
    return {"install": inst.to_dict(), "current": cur, "latest": rel["version"],
            "status": "newer" if c > 0 else "current" if c == 0 else "ahead",
            "release": rel}  # fmt: skip


# ---------------------------------------------------------------------------- servers


def listener_pid(port: int) -> int | None:
    """The process listening on a local TCP port (lsof, else /proc on Linux), or None."""
    rc, out = run_cmd(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"])
    if rc == 0 and out.split():
        with contextlib.suppress(ValueError):
            return int(out.split()[0])
    inodes = set()
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            for line in Path(f).read_text(encoding="utf-8").splitlines()[1:]:
                c = line.split()
                if c[3] == "0A" and int(c[1].rsplit(":", 1)[1], 16) == port:
                    inodes.add(c[9])
    if not inodes:
        return None
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        with contextlib.suppress(OSError):
            link = os.readlink(fd)
            if link.startswith("socket:[") and link[8:-1] in inodes:
                return int(fd.parts[2])
    return None  # pragma: no cover - the inode is known but its owner is hidden from this user


def cmdline(pid: int) -> str:
    try:
        return (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode("utf-8", "replace")
        )
    except OSError:
        return run_cmd(["ps", "-p", str(pid), "-o", "args="])[1]


def running_servers() -> list[dict]:
    """DLNet servers on this machine: the dashboard port and the MCP port (from the state file)."""
    from . import ui_server

    found = sorted(
        {int((ui_server.load_state().get("mcp") or {}).get("port") or ports.MCP), ports.DASHBOARD}
    )
    out = []
    for port in found:
        pid = listener_pid(port)
        if pid and pid != os.getpid() and "dlnet" in cmdline(pid).lower():
            out.append({"port": port, "pid": pid})
    return out


# ---------------------------------------------------------------------------- update


def _fill(cmd: list[str], file: str = "", url: str = "") -> list[str]:
    return [a.replace("{file}", file).replace("{url}", url) for a in cmd]


# What a release ships (scripts/release.py PLATFORMS): everything else gets a clear refusal.
SHIPPED = {("windows", "x64"), ("linux", "x64")}
NO_ASSET_KINDS = ("pkg", "portable")  # old macOS / portable installs are still detected


def update(via: str | None = None, yes: bool = False, log=print) -> dict:
    """`dlnet update`: the plan, and with `yes` the download, verification and apply step.

    Returns {"status", "applied", ...}; raises SelfManageError for refusals (hash mismatch,
    missing asset, unsupported platform) after cleaning up what it created."""
    info = check(via)
    inst = Install(**info["install"])
    out = {"install": info["install"], "current": info["current"], "latest": info["latest"],
           "status": info["status"], "applied": False, "commands": []}  # fmt: skip
    if info["status"] != "newer":
        return out
    rel = info["release"]
    servers = running_servers()
    if servers:
        out["warning"] = (
            "a DLNet server is running ("
            + ", ".join(f"port {s['port']}" for s in servers)
            + "): stop it before applying the update"
        )
    kind = inst.kind
    if kind in ("pip", "pipx", "uv", "source", "npm", "container", "unknown"):
        _plan_tool_update(kind, inst, rel, out, yes)
        return out
    osn, arch = platform_tag()
    if kind in NO_ASSET_KINDS or (osn, arch) not in SHIPPED:
        raise SelfManageError(
            f"no release asset for this {'install kind' if kind in NO_ASSET_KINDS else 'platform'} "
            f"({kind}, {osn}-{arch}): new releases ship only the Windows x64 setup, the Linux x64 "
            ".rpm (Fedora) and .deb (Ubuntu), and the npm launcher. Install one of those, or use "
            "pip/pipx/uv (npm i -g @winxkin/dlnet)"
        )
    name = asset_for(kind, info["latest"], osn, arch)
    sums_name = f"SHA256SUMS-{osn}-{arch}.txt"
    if name not in rel["assets"] or sums_name not in rel["assets"]:
        raise SelfManageError(f"the release has no {name} / {sums_name}")
    out["asset"] = name
    out["commands"] = [_fill(c, file="<download dir>/" + name) for c in inst.update_cmd]
    if yes:
        _download_and_apply(inst, rel, name, sums_name, out, log)
    return out


def _plan_tool_update(kind: str, inst: Install, rel: dict, out: dict, yes: bool) -> None:
    """Installs another tool owns (pip, pipx, uv, npm, container, source): DLNet only prints the
    command, except npm, which it runs with `yes`."""
    if kind in ("pip", "pipx", "uv"):
        url = wheel_url(rel["assets"])
        if not url:
            raise SelfManageError("the release has no wheel asset")
        out["commands"] = [_fill(c, url=url) for c in inst.update_cmd]
        return
    out["commands"] = inst.update_cmd
    if kind == "npm" and yes:
        out["applied"] = run_visible(inst.update_cmd[0]) == 0
    if kind == "container":
        out["hint"] = "then restart the container (podman compose up -d); it never updates itself"
    if kind == "unknown":
        out["hint"] = inst.note


def _download_and_apply(
    inst: Install, rel: dict, name: str, sums_name: str, out: dict, log
) -> None:
    """Download the asset to a temp dir, verify its SHA-256 and apply it; cleans up after itself."""
    kind = inst.kind
    tmp = Path(tempfile.mkdtemp(prefix="dlnet-update-"))
    try:
        want = parse_sums(_fetched(netutil.get_text, rel["assets"][sums_name])).get(name)
        if not want:
            raise SelfManageError(f"{sums_name} has no entry for {name}: refusing")
        log(f"downloading {name} ...")
        f = _fetched(netutil.download, rel["assets"][name], tmp / name, sha256=want)
        log("sha256 verified")
        cmds = [_fill(c, file=str(f)) for c in inst.update_cmd]
        out["commands"] = cmds
        out["applied"] = _run_all(cmds)
        if kind == "windows-setup":  # pragma: no cover - windows
            log("the installer replaces the running program: this window can be closed")
    except OSError as e:
        why = reason_of(e)
        raise SelfManageError(
            f"the download stopped ({why}): nothing was installed and this version still works. "
            "Check the network, then run `dlnet update --yes` again"
            if why
            else str(e)
        ) from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def assume_yes(cmd: list[str]) -> list[str]:
    """`apt` / `dnf` ask "Is this ok [y/N]" and abort when no terminal answers. DLNet only runs a
    package command after the user passed `--yes`, so ask the package manager not to ask again."""
    i = 1 if cmd[:1] == ["sudo"] else 0
    if len(cmd) > i + 1 and cmd[i] in ("apt", "dnf") and "-y" not in cmd:
        return [*cmd[: i + 2], "-y", *cmd[i + 2 :]]
    return cmd


def drop_sudo(cmd: list[str]) -> list[str]:
    """Root needs no `sudo` (and a minimal container image does not have it)."""
    geteuid = getattr(os, "geteuid", None)  # absent on Windows
    if cmd[:1] == ["sudo"] and geteuid is not None and geteuid() == 0:
        return cmd[1:]
    return cmd


def _run_all(cmds: list[list[str]]) -> bool:
    return all(run_visible(assume_yes(drop_sudo(c))) == 0 for c in cmds)


# ---------------------------------------------------------------------------- uninstall


def _hand_made() -> list[dict]:
    """Client entries not named `dlnet` whose command or URL mention dlnet / dlnet-mcp: ours only
    when the user wrote them by hand, so they are reported and never removed."""
    out = []
    for c in mcp_clients.CLIENTS:
        f = mcp_clients.config_path(c)
        try:
            if not f.exists():
                continue
            if c == "codex":
                d = mcp_clients._toml_parse(f.read_text(encoding="utf-8"), f)
                servers = (d or {}).get("mcp_servers")
            else:
                servers = mcp_clients._read_json(f).get(mcp_clients.JSON_SPEC[c]["key"])
        except (OSError, mcp_clients.ServiceError):
            continue
        for name, e in (servers if isinstance(servers, dict) else {}).items():
            if name != mcp_clients.NAME and "dlnet" in json.dumps(e).lower():
                out.append({"client": c, "file": str(f), "name": name})
    return out


def _leftover_backups() -> list[str]:
    out = []
    for c in mcp_clients.CLIENTS:
        b = mcp_clients.config_path(c)
        b = b.with_name(b.name + ".dlnet-backup")
        if b.exists():
            out.append(str(b))
    return out


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


class _Steps:
    """The steps of an uninstall plan; with `yes` each one that has an action is carried out."""

    def __init__(self, yes: bool):
        self.yes = yes
        self.items: list[dict] = []

    def run(self, action: str, target: str, run=None, **extra) -> None:
        s = {"action": action, "target": target, "done": False, **extra}
        if self.yes and run is not None:
            try:
                run()
                s["done"] = True
            except (OSError, mcp_clients.ServiceError, SelfManageError) as e:
                s["error"] = str(e)
        self.items.append(s)

    def note(self, action: str, target: str, **extra) -> None:
        """A step that is only reported (kept or refused), never carried out."""
        self.items.append({"action": action, "target": target, "done": False, **extra})


def _plan_client_entries(steps: _Steps) -> None:
    for c in mcp_clients.CLIENTS:
        try:
            has = mcp_clients.entry(c) is not None
        except (mcp_clients.ServiceError, OSError) as e:
            steps.note("remove-client-entry", str(mcp_clients.config_path(c)), error=str(e))
            continue
        if has:
            steps.run("remove-client-entry", f"{mcp_clients.TITLES[c]}: {mcp_clients.config_path(c)}",
                      lambda c=c: mcp_clients.disconnect(c))  # fmt: skip


def _plan_gpu_env(steps: _Steps, purge_env: bool) -> None:
    """The virtual environment of `dlnet env setup` in the installed program (dlnet/gpuenv.py):
    offered for removal with --purge-env, and only when DLNet made it (it has its marker)."""
    from . import gpuenv

    d = gpuenv.env_dir()
    if not d.exists():
        return
    if not purge_env:
        steps.note(
            "keep-gpu-env",
            str(d),
            note="the GPU environment (several GB) stays; --purge-env removes it",
        )
    elif not gpuenv._ours(d):
        steps.note("refuse-gpu-env", str(d),
                   error=f"no {gpuenv.MARKER} in it: not made by DLNet, left alone")  # fmt: skip
    else:
        steps.run("delete-gpu-env", str(d), lambda: shutil.rmtree(d))


def _plan_env(steps: _Steps, purge_env: bool) -> None:
    from . import envsetup

    _plan_gpu_env(steps, purge_env)

    env = envsetup.env_dir()
    if not env.exists():
        return
    if not purge_env:
        steps.note("keep-env", str(env), note="the torch environment stays; --purge-env removes it")
    elif not (env / ENV_MARKER).exists():
        steps.note(
            "refuse-env", str(env), error=f"no {ENV_MARKER} in it: not made by DLNet, left alone"
        )
    else:
        steps.run("delete-env", str(env), lambda: shutil.rmtree(env))


def _plan_workspace(steps: _Steps, purge_workspace: str | None) -> None:
    ws = _workspace()
    if purge_workspace is None:
        steps.note(
            "keep-workspace",
            str(ws),
            note="your workspace is data: --purge-workspace PATH removes it",
        )
        return
    p = Path(purge_workspace).expanduser()
    try:
        p = p.resolve()
    except OSError:  # pragma: no cover - unresolvable path
        pass
    home = Path.home().resolve()
    if p == ws and p != Path(p.anchor) and p != home and not _within(home, p):
        steps.run("delete-workspace", str(p), lambda: shutil.rmtree(p))
    else:
        steps.note(
            "refuse-workspace",
            str(p),
            error=f"must equal the workspace {ws} (and never / or your home)",
        )


def uninstall(yes: bool = False, purge_env: bool = False, purge_workspace: str | None = None,
              keep_clients: bool = False, log=print) -> dict:  # fmt: skip
    """`dlnet uninstall`: plan, and with `yes` carry out the user-level steps then the package
    command. Returns the plan with an `done` flag per step."""
    from . import ui_server

    inst = detect_install()
    steps = _Steps(yes)
    for s in running_servers():
        steps.run("stop-server", f"pid {s['pid']} (port {s['port']})",
                  lambda s=s: os.kill(s["pid"], signal.SIGTERM))  # fmt: skip
    if not keep_clients:
        _plan_client_entries(steps)
    state = ui_server.state_file()
    if state.exists():
        steps.run("delete-state", str(state), lambda: state.unlink())
    _plan_env(steps, purge_env)
    home_dir = Path.home() / ".dlnet"
    if home_dir.exists():
        gone = {s["target"] for s in steps.items if s["action"].startswith("delete-")}
        left = sorted(p.name for p in home_dir.iterdir() if str(p) not in gone)
        if left:
            steps.note("keep-dir", str(home_dir), note=f"not empty: {', '.join(left)}")
        else:
            steps.run("remove-empty-dir", str(home_dir), home_dir.rmdir)
    _plan_workspace(steps, purge_workspace)
    pkg = {"kind": inst.kind, "prefix": inst.prefix, "commands": inst.remove_cmd, "note": inst.note,
           "run": False}  # fmt: skip
    if yes and inst.kind != "container" and inst.remove_cmd:
        pkg["run"] = True
        pkg["done"] = _run_all(inst.remove_cmd)
    return {"dry_run": not yes, "install": inst.to_dict(), "steps": steps.items, "package": pkg,
            "backups": _leftover_backups(), "hand_made": _hand_made()}  # fmt: skip


def _workspace() -> Path:
    return (
        Path(os.environ.get("DLNET_WORKSPACE") or Path.home() / "dlnet-workspace")
        .expanduser()
        .resolve()
    )
