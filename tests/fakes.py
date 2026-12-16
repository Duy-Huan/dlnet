"""Fakes for the programs and services outside DLNet (v2.9.0 item 7).

`FakeBins`: executables named like the real tools (podman, docker, dnf, gh, claude, codex, agy) on
PATH. Each call is recorded (arguments and standard input) and answers as scripted. `FakeHttp`:
a local HTTP service with scripted routes. The fixtures are in conftest.py; the guard there
makes any real binary of these names unreachable for every test.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXTERNAL = ("podman", "docker", "dnf", "gh", "claude", "codex", "agy")

_STUB = """#!{python}
import json, os, select, sys
d = os.path.dirname(os.path.abspath(__file__))
name = os.path.basename(sys.argv[0])
data = ""
if not sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.3)[0]:
    data = sys.stdin.read()
with open(os.path.join(d, name + ".calls"), "a") as f:
    f.write(json.dumps({{"args": sys.argv[1:], "stdin": data}}) + "\\n")
rules = []
if os.path.exists(os.path.join(d, name + ".rules")):
    rules = json.load(open(os.path.join(d, name + ".rules")))
pick = None
for r in rules:  # a rule with args matches when all of them are given; the last match wins
    if all(a in sys.argv[1:] for a in r["args"]):
        if pick is None or len(r["args"]) >= len(pick["args"]):
            pick = r
if pick is None:
    pick = {{"stdout": "", "stderr": "", "code": 0}}
sys.stdout.write(pick["stdout"])
sys.stderr.write(pick["stderr"])
sys.exit(pick["code"])
"""


class FakeBins:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in EXTERNAL:
            exe = self.dir / name
            exe.write_text(_STUB.format(python=sys.executable))
            exe.chmod(0o755)

    def script(self, name, stdout="", stderr="", code=0, args=()):
        """The answer of `name` when it is called with all of `args` (no args: the default)."""
        path = self.dir / f"{name}.rules"
        rules = json.loads(path.read_text()) if path.exists() else []
        rules.append({"args": list(args), "stdout": stdout, "stderr": stderr, "code": code})
        path.write_text(json.dumps(rules))

    def _log(self, name):
        path = self.dir / f"{name}.calls"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines()]

    def calls(self, name) -> list[list[str]]:
        return [c["args"] for c in self._log(name)]

    def stdin(self, name) -> list[str]:
        return [c["stdin"] for c in self._log(name)]


def is_fake_or_not_external(args, env, fake_dir) -> bool:
    """False when `args` starts one of the EXTERNAL programs and it is not found in `fake_dir`."""
    if isinstance(args, str):
        args = shlex.split(args)
    if not args:
        return True
    first = str(args[0])
    if Path(first).name not in EXTERNAL:
        return True
    found = _resolve(first, (env or os.environ).get("PATH", ""))
    if not found:
        return False
    if fake_dir is not None and found.parent == fake_dir:
        return True
    # a stand-in script a test wrote under the temp dir (chat tests) is not the real program
    return found.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())


def _resolve(name: str, path: str) -> Path | None:
    """The executable `name` means (own lookup: tests patch `shutil.which`)."""
    if os.sep in name:
        candidates = [Path(name)]
    else:
        candidates = [Path(d) / name for d in path.split(os.pathsep) if d]
    return next((c for c in candidates if c.is_file() and os.access(c, os.X_OK)), None)


class FakeHttp:
    def __init__(self):
        self.routes: dict = {}
        self.requests: list = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                fake.requests.append((self.command, self.path, body, dict(self.headers)))
                status, payload = fake.routes.get(
                    (self.command, self.path), (404, {"error": "no route"})
                )
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = do_DELETE = _answer

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def route(self, method, path, payload, status=200):
        self.routes[(method, path)] = (status, payload)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
