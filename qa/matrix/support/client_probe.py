"""CLIENT_<name>: register, list, unregister one MCP client in a throwaway HOME (never the real one)."""

import json
import os
import sys

import lib


def config_dir() -> int:
    """BUG-056: with CLAUDE_CONFIG_DIR set, `dlnet mcp register claude` wrote ~/.claude.json, a file
    Claude Code does not read there. The client reads $CLAUDE_CONFIG_DIR/.claude.json."""
    import shutil

    rep = lib.Report("CLIENT_CLAUDE_CONFIG_DIR")
    home = os.environ["HOME"]
    cfg = os.path.join(os.environ["SCRATCH"], "claude-cfg")
    os.makedirs(cfg, exist_ok=True)
    env = {**os.environ, "CLAUDE_CONFIG_DIR": cfg}
    rc, out = lib.sh([lib.DLNET, "mcp", "register", "claude"], env=env)
    rep.check(
        "register claude with CLAUDE_CONFIG_DIR set", rc == 0 and "registered" in out, out[-300:]
    )
    f = os.path.join(cfg, ".claude.json")
    text = lib.slurp(f) if os.path.isfile(f) else ""
    rep.check(
        "the file the client reads ($CLAUDE_CONFIG_DIR/.claude.json) names dlnet",
        "dlnet" in text and "--stdio" in text,
        f"{f}: {text[:200]}",
    )
    wrong = os.path.join(home, ".claude.json")
    rep.check(
        "~/.claude.json was not written instead",
        not (os.path.isfile(wrong) and "dlnet" in lib.slurp(wrong)),
        wrong,
    )
    rc, out = lib.sh([lib.DLNET, "mcp", "list", "--json"], env=env)
    row = next((r for r in (json.loads(out) if rc == 0 else []) if r["client"] == "claude"), {})
    rep.check(
        "`dlnet mcp list` names that file",
        row.get("registered") is True and str(row.get("file", "")).startswith(cfg),
        out[-300:],
    )
    if shutil.which("claude"):
        rc, out = lib.sh(["claude", "mcp", "list"], env=env, cwd=cfg, timeout=180)
        rep.check("`claude mcp list` lists dlnet from that folder", "dlnet" in out, out[-300:])
    else:
        print("NOTE the claude CLI is not installed here: only the file was checked")
    rc, out = lib.sh([lib.DLNET, "mcp", "unregister", "claude"], env=env)
    rep.check(
        "unregister removes it from that file", rc == 0 and "dlnet" not in lib.slurp(f), out[-200:]
    )
    return rep.done()


def main() -> int:
    if sys.argv[1] == "claude-config-dir":
        return config_dir()
    c = sys.argv[1]
    tag = c.upper().replace("-", "_")
    rep = lib.Report(f"CLIENT_{tag}")
    home = os.environ["HOME"]
    rep.check("home is throwaway", home.startswith("/tmp/dlnet-qa."), home)
    rc, out = lib.sh([lib.DLNET, "mcp", "register", c])
    rep.check("register stdio", rc == 0 and "registered" in out, out[-300:])
    rc, out = lib.sh([lib.DLNET, "mcp", "list", "--json"])
    rows = json.loads(out) if rc == 0 else []
    row = next((r for r in rows if r["client"] == c), {})
    rep.check("list shows it registered", row.get("registered") is True, out[-300:])
    f = row.get("file") or ""
    rep.check("config is under HOME", f.startswith(home), f)
    text = lib.slurp(f) if os.path.isfile(f) else ""
    rep.check("config names dlnet mcp --stdio", "dlnet" in text and "--stdio" in text, text[:200])
    rc, out = lib.sh([lib.DLNET, "mcp", "register", c])
    rep.check("register twice is idempotent", rc == 0, out[-200:])
    rc, out = lib.sh(
        [lib.DLNET, "mcp", "register", c, "--url", "http://127.0.0.1:9/mcp", "--token", "t0k"]
    )
    if c == "claude-desktop":  # documented: it only starts local (stdio) servers
        rep.check(
            "a remote url is refused in words",
            rc != 0 and "stdio" in out and lib.TRACE not in out,
            out[-200:],
        )
    else:
        rep.check("register a remote url", rc == 0 and "remote" in out, out[-200:])
    rc, out = lib.sh([lib.DLNET, "mcp", "unregister", c])
    rep.check("unregister", rc == 0 and "removed" in out, out[-200:])
    rc, out = lib.sh([lib.DLNET, "mcp", "list", "--json"])
    row = next((r for r in json.loads(out) if r["client"] == c), {})
    rep.check("list shows it gone", row.get("registered") is False, out[-200:])
    rc, out = lib.sh([lib.DLNET, "mcp", "unregister", c])
    rep.check("unregister twice does not crash", rc == 0 and lib.TRACE not in out, out[-200:])
    rc, out = lib.sh([lib.DLNET, "uninstall", "--dry-run", "--json"])
    rep.check("uninstall dry-run runs", rc == 0 and lib.TRACE not in out, out[-200:])
    real = os.environ.get("REAL_HOME", "")
    rep.check(
        "the real HOME was not written",
        not (real and f.startswith(real) and not f.startswith(home)),
        f,
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit(main())
