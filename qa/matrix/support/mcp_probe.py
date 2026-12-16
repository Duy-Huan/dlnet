"""MCP_STDIO / MCP_HTTP / MCP_HTTP_OPEN: the installed server answers every method, tool, prompt, resource.

Usage: mcp_probe.py stdio | http | http-open
A tool called with placeholder arguments may answer with an error result (isError) but never with a
JSON-RPC internal error, a transport failure, a hang or a traceback.
"""

import json
import os
import sys
from pathlib import Path

import lib

HERE = Path(os.path.abspath(__file__)).parent
INV = json.loads((HERE / "inventory.json").read_text())
TOOLS = {k.split(":")[2]: v for k, v in INV.items() if k.startswith("mcp:tool:")}
PROMPTS = [k.split(":")[2] for k in INV if k.startswith("mcp:prompt:")]
RESOURCES = [k.split(":")[2] for k in INV if k.startswith("mcp:resource:")]
OVERRIDE = {
    "dlnet_read_file": {"path": "data/d.csv"},
    "dlnet_write_file": {"path": "data/w.csv", "text": "a,b\n1,2\n"},
    "dlnet_fetch": {"url": "http://127.0.0.1:9/none.csv", "name": "none.csv"},
    "dlnet_profile": {"data": "data/d.csv", "target": "y"},
    "dlnet_candidates": {"data": "data/d.csv", "target": "y"},
    "dlnet_plan": {"data": "data/d.csv", "target": "y", "budget": "5s", "wait": 60},
    "dlnet_job": {"job_id": "j-none"},
    "dlnet_cancel": {"job_id": "j-none"},
    "dlnet_delete_run": {"run": "no-such-run"},
}


def placeholder(tool: str) -> dict:
    """Arguments for a tool: an override, or one dummy value per required property."""
    if tool in OVERRIDE:
        return OVERRIDE[tool]
    return {a: "x" for a in TOOLS[tool].get("required", [])}


def good_reply(r: dict) -> bool:
    return "transport_error" not in r and (
        "result" in r or (r.get("error", {}).get("code") not in (-32603, None))
    )


def make_workspace(ws: str) -> None:
    d = lib.make_data("tab-binary", f"{ws}/data")
    os.replace(d["path"], f"{ws}/data/d.csv")


def stdio() -> int:
    rep = lib.Report("MCP_STDIO")
    ws = os.environ["DLNET_WORKSPACE"]
    make_workspace(ws)
    s = lib.Stdio(env={**os.environ}, extra=["--workspace", ws])
    r = s.call("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                              "clientInfo": {"name": "qa-matrix", "version": "1"}})  # fmt: skip
    rep.check("mcp:method:initialize", r.get("result", {}).get("serverInfo", {}).get("name"), r)
    s.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    s.p.stdin.flush()
    rep.check("mcp:method:ping", "result" in s.call("ping"), "ping")
    r = s.call("no/such/method")
    rep.check("unknown method is a JSON-RPC error", r.get("error", {}).get("code") == -32601, r)
    r = s.call("tools/list")
    names = {t["name"] for t in r.get("result", {}).get("tools", [])}
    rep.check(
        "mcp:method:tools/list lists every inventory tool",
        names == set(TOOLS),
        sorted(names ^ set(TOOLS)),
    )
    for name in sorted(TOOLS):
        r = s.tool(name, placeholder(name), timeout=180)
        text = lib.tool_text(r)
        rep.check(f"mcp:tool:{name}", good_reply(r) and lib.TRACE not in text, json.dumps(r)[:300])
    r = s.tool("dlnet_design", {"data": "data/d.csv", "target": "y", "budget": "10s", "topk": 1,
                                "name": "mcp1", "wait": 240}, timeout=300)  # fmt: skip
    rep.check(
        "a design through MCP finishes",
        good_reply(r) and not r.get("result", {}).get("isError"),
        json.dumps(r)[:300],
    )
    rep.check(
        "the run exists on disk", os.path.isfile(f"{ws}/runs/mcp1/leaderboard.json"), os.listdir(ws)
    )
    r = s.call("resources/list")
    uris = [x["uri"] for x in r.get("result", {}).get("resources", [])]
    rep.check(
        "mcp:method:resources/list", any(u.startswith("dlnet://runs/mcp1/") for u in uris), uris[:5]
    )
    for f in RESOURCES:
        uri = f"dlnet://runs/mcp1/{f}"
        r = s.call("resources/read", {"uri": uri})
        ok = bool(r.get("result", {}).get("contents")) or r.get("error", {}).get("code") in (
            -32002,
            -32602,
        )
        rep.check(f"mcp:resource:{f}", ok and "transport_error" not in r, json.dumps(r)[:200])
    r = s.call("resources/read", {"uri": "file:///etc/passwd"})
    rep.check(
        "resources/read refuses a file outside the workspace",
        "error" in r and "root:" not in json.dumps(r),
        r,
    )
    r = s.call("prompts/list")
    got = {p["name"] for p in r.get("result", {}).get("prompts", [])}
    rep.check("mcp:method:prompts/list", got == set(PROMPTS), sorted(got ^ set(PROMPTS)))
    for p in PROMPTS:
        r = s.call(
            "prompts/get", {"name": p, "arguments": {"data": "data/d.csv", "cards": "papers"}}
        )
        rep.check(f"mcp:prompt:{p}", bool(r.get("result", {}).get("messages")), json.dumps(r)[:200])
    for method in sorted(k for k in INV if k.startswith("mcp:method:")):
        m = method.split(":", 2)[2]
        if m in (
            "initialize",
            "ping",
            "tools/list",
            "tools/call",
            "resources/list",
            "resources/read",
            "prompts/list",
            "prompts/get",
        ) or m.startswith("notifications"):
            continue
        r = s.call(m)
        rep.check(method, good_reply(r) or "error" in r, json.dumps(r)[:200])
    rep.check("mcp:transport:stdio closes cleanly at EOF", s.close() == 0, "exit code")
    return rep.done()


def serve(extra, env=None):
    port = lib.free_port()
    ws = os.environ["DLNET_WORKSPACE"]
    log = f"{ws}/serve-{port}.log"
    p = lib.spawn(
        [lib.DLNET, "serve", "--port", str(port), "--workspace", ws, *extra], env=env, log=log
    )
    up = lib.wait_http(f"http://127.0.0.1:{port}/healthz")
    return p, port, up, log


SESSIONS: dict = {}
OPEN: set = set()


def rpc(port, method, params=None, token=None, headers=None):
    """POST one JSON-RPC message to /mcp, opening a session (initialize) first when needed."""
    h = {"Accept": "application/json, text/event-stream", **(headers or {})}
    if token:
        h["Authorization"] = f"Bearer {token}"
    url = f"http://127.0.0.1:{port}/mcp"
    key = (port, token)
    if (
        method != "initialize"
        and key not in SESSIONS
        and token != "nope"
        and (token or port in OPEN)
    ):
        init = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "qa", "version": "1"},
            },
        }
        st, _, hd = lib.http_h("POST", url, init, h)
        sid = {k.lower(): v for k, v in hd.items()}.get("mcp-session-id")
        SESSIONS[key] = sid
        if sid:
            lib.http_h(
                "POST",
                url,
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {**h, "Mcp-Session-Id": sid},
            )
    if SESSIONS.get(key):
        h["Mcp-Session-Id"] = SESSIONS[key]
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    st, text, _ = lib.http_h("POST", url, body, h)
    try:
        return st, json.loads(text)
    except ValueError:
        return st, text


def http() -> int:
    rep = lib.Report("MCP_HTTP")
    tok = "qa-token-0123456789abcdef"
    p, port, up, log = serve(["--token", tok])
    try:
        rep.check("server starts and /healthz answers without a token", up, lib.slurp(log)[-300:])
        rep.check("no token: 401", rpc(port, "tools/list")[0] == 401, rpc(port, "tools/list"))
        rep.check("wrong token: 401", rpc(port, "tools/list", token="nope")[0] == 401, "")
        st, body = rpc(port, "tools/list", token=tok)
        names = (
            {t["name"] for t in body.get("result", {}).get("tools", [])}
            if isinstance(body, dict)
            else set()
        )
        rep.check(
            "right token lists the same tools as stdio",
            st == 200 and names == set(TOOLS),
            (st, sorted(names ^ set(TOOLS))),
        )
        st, body = rpc(port, "tools/call", {"name": "dlnet_info", "arguments": {}}, token=tok)
        rep.check("a tool call over HTTP", st == 200 and "result" in body, (st, str(body)[:200]))
        st, _ = rpc(port, "tools/list", token=tok, headers={"Origin": "http://evil.example"})
        rep.check("a foreign Origin is refused", st == 403, st)
        st, _ = rpc(port, "tools/list", token=tok, headers={"Host": "evil.example"})
        rep.check("a foreign Host is refused", st in (403, 421), st)
        st, text = lib.http(
            "GET",
            f"http://127.0.0.1:{port}/files/../../../etc/passwd",
            headers={"Authorization": f"Bearer {tok}"},
        )
        rep.check("path traversal is refused", "root:" not in text, (st, text[:100]))
        rep.check(
            "the token is not printed in the server log",
            tok not in lib.slurp(log),
            "token leaked into the log",
        )
    finally:
        lib.stop(p)
    p2, _, up2, log2 = serve(["--token", tok, "--max-jobs", "1"])
    try:
        rep.check("restart on a fresh port with --max-jobs", up2, lib.slurp(log2)[-300:])
    finally:
        lib.stop(p2)
    return rep.done()


def http_open() -> int:
    rep = lib.Report("MCP_HTTP_OPEN")
    p, port, up, log = serve([])
    OPEN.add(port)
    try:
        rep.check(
            "loopback without a token starts and says so",
            up and "NO AUTHENTICATION" in lib.slurp(log),
            lib.slurp(log)[-300:],
        )
        st, _ = rpc(port, "tools/list")
        rep.check("loopback answers (documented: loopback only)", st == 200, st)
    finally:
        lib.stop(p)
    ws = os.environ["DLNET_WORKSPACE"]
    rc, out = lib.sh(
        [
            lib.DLNET,
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            str(lib.free_port()),
            "--workspace",
            ws,
        ],
        timeout=20,
    )
    rep.check(
        "a public address without a token refuses to start",
        rc not in (0, 124) and lib.TRACE not in out,
        f"rc={rc} {out[-300:]}",
    )
    return rep.done()


if __name__ == "__main__":
    sys.exit({"stdio": stdio, "http": http, "http-open": http_open}[sys.argv[1]]())
