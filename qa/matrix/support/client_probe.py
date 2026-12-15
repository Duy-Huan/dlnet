"""CLIENT_<name>: register, list, unregister one MCP client in a throwaway HOME (never the real one)."""

import json
import os
import sys

import lib


def main() -> int:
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
