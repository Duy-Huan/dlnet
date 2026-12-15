"""Flow inventory: everything a user can touch, generated from the code (never hand-listed).

    python qa/matrix/inventory.py --write     # rebuild qa/matrix/inventory.json (needs torch)
    python qa/matrix/inventory.py --check     # exit 1 when the committed snapshot is stale

`build()` imports DLNet and reads the sources of truth: the argparse parser (`dlnet.cli`), the MCP
registry (`dlnet.mcp_tools`, `dlnet.mcp_server`), the dashboard (router, forms of `cli_schema`,
`ui_server` endpoints, `i18n/en.json`), `mcp_clients.CLIENTS`, the domain plugins and the
`packaging/` tree. `load()` returns the committed snapshot so the matrix generator runs without
torch; `tests/test_qa_matrix.py` rebuilds the inventory live and fails when the snapshot differs.

Every item has a stable id, `<namespace>:<name>`; scenarios list the ids they `covers`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = Path(__file__).with_name("inventory.json")

# What no code can tell: the platforms this sandbox cannot run (listed as `manual`, with steps).
MANUAL_CHANNELS = {
    "macos-pkg": "macOS only: install DLNet-X-macos-arm64.pkg, run `dlnet --version`, `dlnet selfcheck`, "
    "`dlnet quickstart`, then `dlnet uninstall --yes` and check /usr/local/bin/dlnet is gone.",
    "windows-setup": "Windows only: run DLNet-X-windows-x64-setup.exe, open a new terminal, run "
    "`dlnet --version`, `dlnet selfcheck`, `dlnet quickstart`; uninstall from Settings > Apps and "
    "check %LOCALAPPDATA%\\dlnet and the PATH entry are gone.",
    "windows-zip": "Windows only: unzip DLNet-X-windows-x64.zip, run dlnet.exe --version and selfcheck "
    "from a path with spaces.",
}


def _walk(parser: argparse.ArgumentParser, path: str, out: dict) -> None:
    """Add `cli:<path>` and `cli:<path>:<flag>` for a parser and, recursively, its subcommands."""
    subs = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    out[f"cli:{path}"] = {"group": "cli", "what": f"command `dlnet {path.replace('/', ' ')}`"}
    pos = 0
    for a in parser._actions:
        if isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)):
            continue
        if isinstance(a, argparse._VersionAction):
            name = "--version"
        else:
            name = max(a.option_strings, key=len) if a.option_strings else a.dest
        out[f"cli:{path}:{name}"] = {
            "group": "cli",
            "what": f"option {name} of `dlnet {path.replace('/', ' ')}`",
            "positional": not a.option_strings,
            "pos": (pos := pos + 1) - 1 if not a.option_strings else None,
            "flag": bool(isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction))),
            "choices": [str(c) for c in a.choices] if a.choices else None,
            "kind": _kind(a),
        }
    for sub in subs:
        for name, p in sub.choices.items():
            _walk(p, f"{path}/{name}", out)


def _kind(a: argparse.Action) -> str:
    if isinstance(a, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        return "bool"
    if a.type is int or getattr(a.type, "__name__", "") == "positive_int":
        return "int"
    if a.type is float:
        return "float"
    return "str"


def _cli(out: dict) -> None:
    from dlnet import cli

    parser = cli.build_parser()
    out["cli:dlnet:--version"] = {"group": "cli", "what": "option --version of `dlnet`", "kind": "bool",
                                  "flag": True, "positional": False, "choices": None}  # fmt: skip
    out["cli:dlnet"] = {"group": "cli", "what": "command `dlnet` (no subcommand)"}
    act = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for name, p in act.choices.items():
        _walk(p, name, out)


def _mcp(out: dict) -> None:
    from dlnet import mcp_clients, mcp_server, mcp_tools

    for t in mcp_tools.TOOLS:
        out[f"mcp:tool:{t['name']}"] = {"group": "mcp", "what": f"MCP tool {t['name']}",
                                        "args": sorted(t["inputSchema"]["properties"]),
                                        "required": sorted(t["inputSchema"].get("required", [])),
                                        "read_only": bool(t["annotations"].get("readOnlyHint"))}  # fmt: skip
    for p in mcp_tools.PROMPTS:
        out[f"mcp:prompt:{p['name']}"] = {"group": "mcp", "what": f"MCP prompt {p['name']}"}
    for f in sorted(mcp_tools.RESOURCE_FILES):
        out[f"mcp:resource:{f}"] = {"group": "mcp", "what": f"MCP resource dlnet://runs/<run>/{f}"}
    src = Path(mcp_server.__file__).read_text(encoding="utf-8")
    for m in sorted(set(re.findall(r'method == "([a-z/_]+)"', src))):
        out[f"mcp:method:{m}"] = {"group": "mcp", "what": f"JSON-RPC method {m}"}
    for tr in ("stdio", "http-token", "http-no-token"):
        out[f"mcp:transport:{tr}"] = {"group": "mcp", "what": f"MCP transport {tr}"}
    for c in mcp_clients.CLIENTS:
        out[f"client:{c}"] = {"group": "client", "what": f"MCP client {c}: register / disconnect"}


def _ui(out: dict) -> None:
    from dlnet import cli_schema, ui_routes, ui_server

    ui = ROOT / "dlnet" / "ui"
    router = (ui / "js" / "router.js").read_text(encoding="utf-8")
    block = router.split("export const ROUTES = {", 1)[1].split("\n};", 1)[0]
    for key in re.findall(r'^\s*"([a-z/]+)":\s*\{ view:', block, re.MULTILINE):
        out[f"ui:page:{key}"] = {"group": "ui", "what": f"dashboard page #/{key}"}
    for cmd in cli_schema.commands():
        if "options" in cmd:
            out[f"ui:form:{cmd['name']}"] = {
                "group": "ui",
                "what": f"dashboard form `{cmd['name']}`",
            }
    # the endpoints live in ui_routes.py (moved out of ui_server.py); both files are scanned
    src = "\n".join(Path(m.__file__).read_text(encoding="utf-8") for m in (ui_server, ui_routes))
    table = re.findall(r'^    "(/api/[a-z/_]+)":', src, re.MULTILINE)  # ui_routes.py route tables
    for path in sorted(set(re.findall(r'path == "(/[a-z/_]+)"', src)) | set(table)):
        out[f"ui:api:{path}"] = {"group": "ui", "what": f"dashboard endpoint {path}"}
    for path in sorted(set(re.findall(r'path\.startswith\("(/api/[a-z/_]+)"\)', src))):
        out[f"ui:api:{path}*"] = {"group": "ui", "what": f"dashboard endpoint family {path}*"}
    strings = json.loads((ui / "i18n" / "en.json").read_text(encoding="utf-8"))
    state = re.compile(
        r"(^|\.)(empty|loading|offline|expired|server|retry|title)$|^notfound\.|\.err\."
    )
    for key in sorted(strings):
        if (
            key.startswith(("error.", "notfound."))
            and state.search(key)
            or key.endswith((".empty", ".loading"))
            or key == "common.loading"
        ):
            out[f"ui:state:{key}"] = {"group": "ui", "what": f"dashboard state `{key}`"}
    for js in sorted((ui / "js").rglob("*.js")):
        rel = js.relative_to(ui).as_posix()
        out[f"ui:asset:{rel}"] = {"group": "ui", "what": f"dashboard script {rel} loads"}


def _data(out: dict) -> None:
    for py in sorted((ROOT / "dlnet" / "plugins").glob("*.py")):
        if py.stem != "__init__":
            out[f"plugin:{py.stem}"] = {"group": "data", "what": f"domain plugin {py.stem}"}
    from dlnet.plugins import _registry

    for name in sorted(_registry()):
        out[f"plugin:{name}"] = {"group": "data", "what": f"domain plugin {name}"}
    for name in ("gan", "unfold"):
        out[f"plugin:{name}"] = {"group": "data", "what": f"data of `dlnet {name}`"}


def _channels(out: dict) -> None:
    pk = ROOT / "packaging"
    found = {
        "rpm": (pk / "linux" / "dlnet.spec.in").is_file(),
        "deb": (pk / "linux" / "control").is_file(),
        "tarball": (pk / "dlnet.spec").is_file(),
        "macos-pkg": (pk / "macos" / "postinstall").is_file(),
        "windows-setup": (pk / "windows" / "dlnet.iss").is_file(),
        "windows-zip": (pk / "windows" / "dlnet.iss").is_file(),
        "npm": (pk / "npm" / "package.json").is_file(),
        "container": (ROOT / "Containerfile").is_file(),
        "wheel": (ROOT / "pyproject.toml").is_file(),
        "pipx": (ROOT / "pyproject.toml").is_file(),
        "uv": (ROOT / "pyproject.toml").is_file(),
        "source": (ROOT / "pyproject.toml").is_file(),
    }
    for name, present in found.items():
        if present:
            out[f"channel:{name}"] = {"group": "channel", "what": f"install channel {name}"}
    for life in ("install", "first-run", "update", "uninstall", "reinstall", "upgrade-workspace"):
        out[f"lifecycle:{life}"] = {"group": "lifecycle", "what": f"lifecycle step {life}"}


def build() -> dict[str, dict]:
    """The live inventory (imports DLNet, so it needs torch)."""
    sys.path.insert(0, str(ROOT))
    out: dict[str, dict] = {}
    _cli(out)
    _mcp(out)
    _ui(out)
    _data(out)
    _channels(out)
    return dict(sorted(out.items()))


def load() -> dict[str, dict]:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def dumps(inv: dict) -> str:
    return json.dumps(inv, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    live = dumps(build())
    if args.write:
        SNAPSHOT.write_text(live, encoding="utf-8")
        print(f"wrote {SNAPSHOT} ({len(json.loads(live))} items)")
        return 0
    if args.check and SNAPSHOT.read_text(encoding="utf-8") != live:
        print("inventory.json is stale: run `python qa/matrix/inventory.py --write`")
        return 1
    print(f"{len(json.loads(live))} items")
    return 0


if __name__ == "__main__":
    sys.exit(main())
