"""Register DLNet's MCP server with the AI clients of this computer: the `dlnet ui` dashboard and
`dlnet mcp register <client>`.

One button (or command) writes, or removes, the `dlnet` entry of the client's user-level
configuration, the same entry a user would write by hand (doc/mcp-server.md §2). Nothing else of
the file changes; the first time DLNet edits a file it keeps a copy next to it
(`<file>.dlnet-backup`). Two forms of entry: a remote one (Streamable HTTP: `url` and a token) and
a local one (stdio: `command` and `args`, no port and no token: `dlnet mcp --stdio`).

    Claude Code     $CLAUDE_CONFIG_DIR/.claude.json   mcpServers.dlnet = {type: http|stdio, ...}
                    (default ~/.claude.json; user scope, what `claude mcp add --scope user` writes)
    Codex CLI       $CODEX_HOME/config.toml           [mcp_servers.dlnet] url, http_headers | command, args
                    (default ~/.codex; keys of codex-rs/config/src/mcp_types.rs)
    Antigravity     ~/.gemini/config/mcp_config.json  mcpServers.dlnet = {serverUrl, headers | command, args}
                    (Antigravity 2.0; ~/.gemini/antigravity/mcp_config.json when only that exists)
    Cursor          ~/.cursor/mcp.json                mcpServers.dlnet = {url, headers | command, args}
    VS Code         <user dir>/Code/User/mcp.json     servers.dlnet = {type: http|stdio, ...}
    Gemini CLI      ~/.gemini/settings.json           mcpServers.dlnet = {httpUrl, headers | command, args}
    Claude Desktop  claude_desktop_config.json        mcpServers.dlnet = {command, args}   (stdio only)

`status()` says for each client: is its program installed, is DLNet registered, does the entry
point at the running server with its token (a stale entry after a port or token change is
reported, and the button updates it), and when the server last heard from it (`GET /status`).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import sys
import urllib.parse
from pathlib import Path

from . import ports
from .service import ServiceError

try:
    import tomllib
except ImportError:  # pragma: no cover - Python 3.10 has no tomllib
    tomllib = None

NAME = "dlnet"
CLIENTS = ("claude", "codex", "antigravity", "cursor", "vscode", "gemini", "claude-desktop")
TITLES = {"claude": "Claude Code", "codex": "Codex CLI", "antigravity": "Google Antigravity",
          "cursor": "Cursor", "vscode": "VS Code", "gemini": "Gemini CLI",
          "claude-desktop": "Claude Desktop"}  # fmt: skip
PROGRAMS = {"claude": ("claude",), "codex": ("codex",), "antigravity": ("agy", "antigravity"),
            "cursor": ("cursor",), "vscode": ("code",), "gemini": ("gemini",),
            "claude-desktop": ()}  # fmt: skip
# how each client names itself in clientInfo / User-Agent (matched case-insensitively)
SIGNATURES = {
    "claude": ("claude",),
    "codex": ("codex",),
    "antigravity": ("antigravity", "agy"),
    "cursor": ("cursor",),
    "vscode": ("vscode", "visual studio code", "copilot"),
    "gemini": ("gemini",),
    "claude-desktop": ("claude-ai", "claude desktop"),
}
# JSON clients: the key holding the servers, how a remote entry names its URL and whether it has a
# `type`; `remote=False` means the client reads only local (stdio) servers from this file
JSON_SPEC = {
    "claude": {"key": "mcpServers", "url": "url", "type": True},
    "antigravity": {"key": "mcpServers", "url": "serverUrl", "type": False},
    "cursor": {"key": "mcpServers", "url": "url", "type": False},
    "vscode": {"key": "servers", "url": "url", "type": True},
    "gemini": {"key": "mcpServers", "url": "httpUrl", "type": False},
    "claude-desktop": {"key": "mcpServers", "url": None, "type": False},
}
ACTIVE_SECONDS = 15 * 60


def config_path(client: str) -> Path:
    home = Path.home()
    if client == "claude":
        # with CLAUDE_CONFIG_DIR set Claude Code reads this file there, not in the home folder
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or home) / ".claude.json"
    if client == "codex":
        return Path(os.environ.get("CODEX_HOME") or home / ".codex") / "config.toml"
    if client == "antigravity":
        new, old = (
            home / ".gemini" / "config" / "mcp_config.json",
            home / ".gemini" / "antigravity" / "mcp_config.json",
        )
        return old if old.exists() and not new.exists() else new
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    if client == "gemini":
        return home / ".gemini" / "settings.json"
    if client in ("vscode", "claude-desktop"):
        app = "Code" if client == "vscode" else "Claude"
        leaf = "User/mcp.json" if client == "vscode" else "claude_desktop_config.json"
        if sys.platform == "darwin":  # pragma: no cover - macOS only
            base = home / "Library" / "Application Support"
        elif sys.platform == "win32":  # pragma: no cover - Windows only
            base = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
        return base / app / leaf
    raise ServiceError(
        f"unknown client {client!r}: one of {', '.join(CLIENTS)}", error_id="E-NOT-FOUND"
    )


def program(client: str) -> str | None:
    for p in PROGRAMS[client]:
        found = shutil.which(p)
        if found:
            return found
    return None


def _launcher() -> str | None:
    from . import gpuenv

    return gpuenv.launcher()


def stdio_command(workspace: str | None = None) -> tuple[str, list[str]]:
    """The command a client runs to start the stdio server: `dlnet` when it is on PATH (clients
    often have a short PATH, so its full path), else this interpreter with `-m dlnet`."""
    found = shutil.which("dlnet")
    if found:
        command, args = found, []
    elif getattr(sys, "frozen", False):  # the installed program is `dlnet`: there is no `-m`
        command, args = sys.executable, []
    elif handed_over := _launcher():  # in the GPU environment: the installed program
        command, args = handed_over, []
    else:
        command, args = sys.executable, ["-m", "dlnet"]
    args = [*args, "mcp", "--stdio"]
    if workspace:
        args += ["--workspace", str(workspace)]
    return command, args


# ---------------------------------------------------------------------------- file edits


def _backup(f: Path) -> None:
    b = f.with_name(f.name + ".dlnet-backup")
    if f.exists() and not b.exists():
        shutil.copy2(f, b)


def _write(f: Path, text: str) -> None:
    """Atomic replace, keeping the file's permissions (these files may hold tokens)."""
    f.parent.mkdir(parents=True, exist_ok=True)
    mode = f.stat().st_mode & 0o777 if f.exists() else 0o600
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{secrets.token_hex(4)}.dlnet-tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text)
    os.chmod(tmp, mode)
    if f.exists() and hasattr(
        os, "chown"
    ):  # a root-run rewrite must not take the file from its user
        st = f.stat()
        with contextlib.suppress(OSError):
            os.chown(tmp, st.st_uid, st.st_gid)
    tmp.replace(f)


def _commit(f: Path, text: str) -> None:
    """Write `text` to a client's config: nothing happens when the file already holds it (no
    rewrite, no backup); otherwise the first-ever backup is kept and the file is replaced."""
    if f.exists() and f.read_text(encoding="utf-8") == text:
        return
    _backup(f)
    _write(f, text)


def _read_json(f: Path) -> dict:
    if not f.exists():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8") or "{}")
    except ValueError as e:
        raise ServiceError(
            f"{f} is not valid JSON ({e}): fix it by hand first (comments are not allowed)",
            error_id="E-CLIENT-CONFIG",
        ) from None
    if not isinstance(d, dict):
        raise ServiceError(f"{f} does not hold a JSON object", error_id="E-CLIENT-CONFIG")
    return d


TABLE = re.compile(r"^\s*\[\s*mcp_servers\.(\"?)dlnet\1\s*\]\s*(#.*)?$")
SUBTABLE = re.compile(r"^\s*\[\s*mcp_servers\.\"?dlnet\"?\.")
HEADER = re.compile(r"^\s*\[")


def _toml_without(text: str) -> tuple[str, list[str]]:
    """The TOML text without the [mcp_servers.dlnet] table (and its sub-tables), and that table's lines."""
    keep, ours, inside = [], [], False
    for line in text.splitlines():
        if TABLE.match(line) or SUBTABLE.match(line):
            inside = True
            ours.append(line)
            continue
        if inside and HEADER.match(line):
            inside = False
        (ours if inside else keep).append(line)
    while keep and not keep[-1].strip():
        keep.pop()
    return "\n".join(keep), ours


def _toml_str(s: str) -> str:
    return json.dumps(s)  # a JSON string is a valid TOML basic string


def _toml_parse(text: str, f: Path) -> dict | None:
    """The parsed TOML (None where this Python has no TOML parser). A file that does not parse is
    never edited."""
    if tomllib is None:  # pragma: no cover - Python 3.10 has no tomllib
        return None
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ServiceError(
            f"{f} is not valid TOML ({e}): fix it by hand first", error_id="E-CLIENT-CONFIG"
        ) from None


def _toml_entry(text: str, f: Path) -> dict | None:
    d = _toml_parse(text, f)
    if d is None:  # Python 3.10 has no tomllib: read the lines of the table DLNet itself wrote
        lines = _toml_without(text)[1]
        if not lines:
            return None
        body = "\n".join(lines)
        url = re.search(r'^\s*url\s*=\s*"([^"]*)"', body, re.MULTILINE)
        auth = re.search(r'Authorization"?\s*=\s*"([^"]*)"', body)
        out = {"url": url.group(1) if url else None, "auth": auth.group(1) if auth else None}
        cmd = re.search(r'^\s*command\s*=\s*("(?:[^"\\]|\\.)*")', body, re.MULTILINE)
        if cmd:
            args = re.search(r"^\s*args\s*=\s*\[(.*)\]", body, re.MULTILINE)
            items = re.findall(r'"(?:[^"\\]|\\.)*"', args.group(1)) if args else []
            out |= {"command": json.loads(cmd.group(1)), "args": [json.loads(s) for s in items]}
        return out
    servers = d.get("mcp_servers")
    e = servers.get(NAME) if isinstance(servers, dict) else None
    if not isinstance(e, dict):
        return None
    return _shape(e.get("url"), (e.get("http_headers") or {}).get("Authorization"), e)


def _shape(url, auth, e: dict) -> dict:
    """{"url", "auth"} of a remote entry; a local one adds {"command", "args"}."""
    out = {"url": url, "auth": auth}
    if isinstance(e.get("command"), str):
        a = e.get("args")
        out |= {"command": e["command"], "args": [str(x) for x in a] if isinstance(a, list) else []}
    return out


def entry(client: str) -> dict | None:
    """The DLNet entry of the client's configuration: {"url", "auth"} (and "command", "args" for a
    stdio entry), or None."""
    f = config_path(client)
    if client == "codex":
        return _toml_entry(f.read_text(encoding="utf-8"), f) if f.exists() else None
    spec = JSON_SPEC[client]
    e = (_read_json(f).get(spec["key"]) or {}).get(NAME)
    if not isinstance(e, dict):
        return None
    url = e.get(spec["url"]) if spec["url"] else None
    return _shape(url, (e.get("headers") or {}).get("Authorization"), e)


def _servers(d: dict, key: str) -> dict:
    return d[key] if isinstance(d.get(key), dict) else {}


def _register(client: str, remote: dict | None, local: dict | None) -> dict:
    """Write (or replace) the DLNet entry of one client: `remote` = {"url", "token"} or `local` =
    {"command", "args", "env"}."""
    f = config_path(client)
    if client != "codex" and remote and not JSON_SPEC[client]["url"]:
        raise ServiceError(
            f"{TITLES[client]} only starts local servers from its configuration file: "
            f"use `dlnet mcp register {client}` (stdio)",
            error_id="E-CLIENT-CONFIG",
        )
    if client == "codex":
        text = f.read_text(encoding="utf-8") if f.exists() else ""
        _toml_parse(text, f)
        rest = _toml_without(text)[0]
        block = [f"[mcp_servers.{NAME}]"]
        if remote:
            block.append(f"url = {_toml_str(remote['url'])}")
            if remote.get("token"):
                auth = _toml_str(f"Bearer {remote['token']}")
                block.append("http_headers = { Authorization = " + auth + " }")
        else:
            block.append(f"command = {_toml_str(local['command'])}")
            block.append("args = [" + ", ".join(_toml_str(a) for a in local["args"]) + "]")
            if local.get("env"):
                pairs = ", ".join(f"{k} = {_toml_str(v)}" for k, v in local["env"].items())
                block.append("env = { " + pairs + " }")
        out = (rest + "\n\n" if rest else "") + "\n".join(block) + "\n"
        _toml_parse(out, f)  # never write what does not parse
        _commit(f, out)
    else:
        spec = JSON_SPEC[client]
        d = _read_json(f)
        servers = _servers(d, spec["key"])
        if remote:
            e = {"type": "http"} if spec["type"] else {}
            e[spec["url"]] = remote["url"]
            if remote.get("token"):
                e["headers"] = {"Authorization": f"Bearer {remote['token']}"}
        else:
            e = {"type": "stdio"} if spec["type"] else {}
            e |= {"command": local["command"], "args": list(local["args"])}
            if local.get("env"):
                e["env"] = dict(local["env"])
        servers[NAME] = e
        d[spec["key"]] = servers
        _commit(f, json.dumps(d, indent=2) + "\n")
    return {"client": client, "file": str(f), "entry": entry(client)}


def connect(client: str, url: str, token: str | None) -> dict:
    """Write (or replace) the remote (HTTP) DLNet entry of one client."""
    return _register(client, {"url": url, "token": token}, None)


def migrate_port(client: str) -> dict | None:
    """v2.10.0: an HTTP `dlnet` entry that points to this machine's port 8765 (LeafGit's port) is
    rewritten to 8781, token kept. Other entries of the file, other ports and other hosts are not
    touched. Returns the new registration, or None when there was nothing to move."""
    e = entry(client)
    if not e or not e.get("url") or "command" in e:
        return None
    u = urllib.parse.urlsplit(e["url"])
    if u.hostname not in ("127.0.0.1", "localhost", "::1") or u.port != ports.LEGACY_MCP:
        return None
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    url = urllib.parse.urlunsplit(u._replace(netloc=f"{host}:{ports.MCP}"))
    auth = e.get("auth") or ""
    return connect(client, url, auth.removeprefix("Bearer ") or None)


def connect_stdio(client: str, command: str, args: list[str], env: dict | None = None) -> dict:
    """Write (or replace) the local (stdio) DLNet entry of one client."""
    return _register(client, None, {"command": command, "args": args, "env": env})


def disconnect(client: str) -> dict:
    """Remove the DLNet entry of one client (nothing else of the file changes)."""
    f = config_path(client)
    if f.exists() and entry(client) is not None:
        if client == "codex":
            rest = _toml_without(f.read_text(encoding="utf-8"))[0]
            _commit(f, rest + "\n" if rest else "")
        else:
            key = JSON_SPEC[client]["key"]
            d = _read_json(f)
            d[key].pop(NAME)
            _commit(f, json.dumps(d, indent=2) + "\n")
    return {"client": client, "file": str(f), "entry": None}


# ---------------------------------------------------------------------------- status


def last_seen(client: str, seen: list[dict]) -> dict | None:
    """The newest record of `GET /status` clients whose name matches this client."""
    sig = SIGNATURES[client]
    hits = [c for c in seen if any(s in str(c.get("client", "")).lower() for s in sig)]
    return max(hits, key=lambda c: c.get("last", 0)) if hits else None


def status(server: dict, seen: list[dict], now: float, container: bool = False) -> list[dict]:
    """One row per client. `server`: {"running", "url", "token"} of the DLNet MCP server.

    state: not_configured | stale (points elsewhere or another token) | ready (registered with
    the running server) | active (the server heard from it in the last 15 minutes) | offline
    (registered, server stopped); an entry that starts `dlnet mcp --stdio` is always ready. In a container (`container=True`) the clients' files are on the
    host, out of reach: nothing is read or written, the state comes from the server's activity alone
    (active / ready / offline) and the page shows the command to run on the host instead."""
    rows = []
    for c in CLIENTS:
        if container:
            hit = last_seen(c, seen)
            recent = bool(hit) and now - hit.get("last", 0) <= ACTIVE_SECONDS
            rows.append({"client": c, "title": TITLES[c], "program": None, "file": None, "file_exists": False,
                         "registered": False, "url": None, "container": True, "error": None,
                         "state": "active" if recent else "ready" if server.get("running") else "offline",
                         "last_seen": hit.get("last") if hit else None, "calls": hit.get("calls", 0) if hit else 0,
                         "reported_as": hit.get("client") if hit else None})  # fmt: skip
            continue
        f = config_path(c)
        try:
            e, err = entry(c), None
        except (ServiceError, OSError) as x:
            e, err = None, str(x)
        want_auth = f"Bearer {server['token']}" if server.get("token") else None
        matches = e is not None and e.get("url") == server.get("url") and e.get("auth") == want_auth
        hit = last_seen(c, seen)
        if e is None:
            state = "not_configured"
        elif "command" in e:  # a stdio entry: the client starts DLNet itself, nothing to match
            state = "ready"
        elif not matches:
            state = "stale"
        elif not server.get("running"):
            state = "offline"
        elif hit and now - hit.get("last", 0) <= ACTIVE_SECONDS:
            state = "active"
        else:
            state = "ready"
        rows.append({"client": c, "title": TITLES[c], "program": program(c), "file": str(f),
                     "file_exists": f.exists(), "registered": e is not None,
                     "url": (e or {}).get("url"), "state": state, "error": err,
                     "transport": None if e is None else "stdio" if "command" in e else "http",
                     "last_seen": hit.get("last") if hit else None,
                     "calls": hit.get("calls", 0) if hit else 0,
                     "reported_as": hit.get("client") if hit else None})  # fmt: skip
    return rows
