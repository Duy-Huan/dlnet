"""UI_HTTP: the dashboard over HTTP: pages, scripts, every endpoint, every form, token / Host / Origin checks.

The browser-level checks (rendering, viewports, console) are ui_browser.py.
"""

import json
import os
import re
import sys
from pathlib import Path

import lib

HERE = Path(os.path.abspath(__file__)).parent
INV = json.loads((HERE / "inventory.json").read_text())
# POST endpoints called with an empty body: they must answer with a clean 4xx / 200 JSON, never 5xx
POST_EMPTY = ["/api/job/cancel", "/api/command", "/api/import", "/api/clients/connect", "/api/run/trash",
              "/api/workspace", "/api/reveal", "/api/mcp/settings", "/api/update/check"]  # fmt: skip
NON_ENGLISH = re.compile(
    "[\u00c0-\u024f\u1e00-\u1eff]"
)  # Latin letters with diacritics (Vietnamese etc.)


def main() -> int:
    rep = lib.Report("UI_HTTP")
    ws = os.environ["DLNET_WORKSPACE"]
    port = lib.free_port()
    log = f"{ws}/ui.log"
    p = lib.spawn(
        [lib.DLNET, "ui", "--no-browser", "--port", str(port), "--workspace", ws], log=log
    )
    base = f"http://127.0.0.1:{port}"
    try:
        if not rep.check("dlnet ui starts", lib.wait_http(base + "/"), lib.slurp(log)[-300:]):
            return rep.done()
        st, html = lib.http("GET", base + "/")
        m = re.search(r'name="dlnet-token" content="([^"]+)"', html)
        tok = m.group(1) if m else ""
        rep.check("index has a page token", st == 200 and len(tok) >= 16, st)
        _, _, hd = lib.http_h("GET", base + "/")
        rep.check(
            "index sets a Content-Security-Policy",
            "default-src" in " ".join(f"{k}:{v}" for k, v in hd.items()),
            hd,
        )
        router = lib.http("GET", base + "/js/router.js")[1]
        H = {"X-DLNet-Token": tok}
        for k in sorted(k for k in INV if k.startswith("ui:asset:")):
            rel = k.split(":", 2)[2]
            st, text = lib.http("GET", f"{base}/{rel}")
            rep.check(k, st == 200 and len(text) > 20, f"GET /{rel} -> {st}")
        for k in sorted(k for k in INV if k.startswith("ui:page:")):
            # a page is a hash route of the one HTML document: the router served to the browser names it
            route = k.split(":", 2)[2]
            rep.check(k, f'"{route}": {{ view:' in router, f"route {route} is not in /js/router.js")
        gets = [k.split(":", 2)[2] for k in INV if k.startswith("ui:api:") and not k.endswith("*")]
        for path in sorted(gets):
            if (
                path in POST_EMPTY
                or path
                in (
                    "/api/mcp/start",
                    "/api/mcp/stop",
                    "/api/mcp/test",
                    "/api/ide/start",
                    "/api/ide/stop",
                    "/api/job/log",
                    "/api/browse",
                )
                or path.startswith("/api/tool")
            ):
                continue
            st, text = lib.http("GET", base + path, headers=H)
            ok = st == 200 and _json(text) is not None
            rep.check(f"ui:api:{path}", ok, f"GET {path} -> {st} {text[:120]}")
            st2, _ = lib.http("GET", base + path)
            rep.check(f"{path} without the token is refused", st2 == 401, st2)
        for path in ("/api/job/log", "/api/browse"):
            st, text = lib.http("GET", f"{base}{path}?id=none&path=.", headers=H)
            rep.check(f"ui:api:{path}", st < 500 and _json(text) is not None, f"{st} {text[:120]}")
        for path in POST_EMPTY:
            st, text = lib.http("POST", base + path, {}, H)
            rep.check(
                f"ui:api:{path}",
                st < 500 and _json(text) is not None and lib.TRACE not in text,
                f"{st} {text[:160]}",
            )
        st, text = lib.http("POST", base + "/api/tool/dlnet_info", {}, H)
        rep.check(
            "ui:api:/api/tool/*",
            st == 200 and '"ok": true' in text.replace('":true', '": true'),
            f"{st} {text[:160]}",
        )
        st, text = lib.http("POST", base + "/api/tool/dlnet_nope", {}, H)
        rep.check(
            "an unknown tool is a clean error",
            st < 500 and _json(text) is not None,
            f"{st} {text[:160]}",
        )
        st, text = lib.http("POST", base + "/api/mcp/start", {}, H)
        rep.check(
            "ui:api:/api/mcp/start", st < 500 and _json(text) is not None, f"{st} {text[:160]}"
        )
        st, text = lib.http("POST", base + "/api/mcp/test", {}, H)
        rep.check(
            "ui:api:/api/mcp/test", st < 500 and _json(text) is not None, f"{st} {text[:160]}"
        )
        st, text = lib.http("POST", base + "/api/mcp/stop", {}, H)
        rep.check(
            "ui:api:/api/mcp/stop", st < 500 and _json(text) is not None, f"{st} {text[:160]}"
        )
        st, text = lib.http("POST", base + "/api/ide/start", {}, H)
        rep.check(
            "ui:api:/api/ide/start", st < 500 and _json(text) is not None, f"{st} {text[:160]}"
        )
        st, text = lib.http("POST", base + "/api/ide/stop", {}, H)
        rep.check(
            "ui:api:/api/ide/stop", st < 500 and _json(text) is not None, f"{st} {text[:160]}"
        )
        # forms: the dashboard offers every CLI command with every option
        st, text = lib.http("GET", base + "/api/commands", headers=H)
        cmds = {c["name"]: c for c in (_json(text) or {}).get("commands", [])}
        for k in sorted(k for k in INV if k.startswith("ui:form:")):
            name = k.split(":", 2)[2]
            c = cmds.get(name)
            flags = {o["flag"] or o["dest"] for o in (c or {}).get("options", [])}
            want = {i.split(":", 2)[2] for i in INV if i.startswith(f"cli:{name}:")}
            rep.check(
                k,
                c is not None and want <= flags,
                f"missing options {sorted(want - flags)[:5]}" if c else "no form",
            )
        # security
        st, _ = lib.http("GET", base + "/", headers={"Host": "evil.example"})
        rep.check("a foreign Host is refused", st == 403, st)
        st, _ = lib.http("GET", base + "/api/state", headers={**H, "Origin": "http://evil.example"})
        rep.check("a foreign Origin is refused", st == 403, st)
        st, text = lib.http("GET", base + "/..%2f..%2f..%2fetc%2fpasswd")
        rep.check("path traversal is refused", "root:" not in text, (st, text[:80]))
        st, text = lib.http("GET", base + "/files/..%2f..%2f..%2fetc%2fpasswd", headers=H)
        rep.check("path traversal on /files is refused", "root:" not in text, (st, text[:80]))
        # strings
        st, text = lib.http("GET", base + "/i18n/en.json")
        strings = _json(text) or {}
        rep.check(
            "en.json is English only",
            st == 200 and not NON_ENGLISH.search(text),
            "diacritics found",
        )
        scripts = "\n".join(
            lib.http("GET", f"{base}/{k.split(':', 2)[2]}")[1]
            for k in INV
            if k.startswith("ui:asset:")
        )
        for k in sorted(k for k in INV if k.startswith("ui:state:")):
            key = k.split(":", 2)[2]
            rep.check(
                k,
                key in strings
                and (
                    f'"{key}"' in scripts
                    or f"'{key}'" in scripts
                    or key.rsplit(".", 1)[0] in scripts
                ),
                "string not defined or not used",
            )
    finally:
        lib.stop(p)
    rep.check(
        "no traceback in the server log", lib.TRACE not in lib.slurp(log), lib.slurp(log)[-400:]
    )
    return rep.done()


def _json(text):
    try:
        return json.loads(text)
    except ValueError:
        return None


if __name__ == "__main__":
    sys.exit(main())
