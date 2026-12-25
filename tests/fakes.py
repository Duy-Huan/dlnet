"""Fakes for the programs and services outside DLNet (v2.9.0 item 7).

`FakeBins`: executables named like the real tools (podman, docker, dnf, gh, claude, codex, agy, jupyter) on
PATH. Each call is recorded (arguments and standard input) and answers as scripted. `FakeHttp`:
a local HTTP service with scripted routes. The fixtures are in conftest.py; the guard there
makes any real binary of these names unreachable for every test.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

EXTERNAL = ("podman", "docker", "dnf", "gh", "claude", "codex", "agy", "jupyter")

_STUB = """#!{python}
import json, os, select, sys
d = os.path.dirname(os.path.abspath(__file__))
name = os.path.basename(sys.argv[0])
data = ""
if not sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.3)[0]:
    data = sys.stdin.read()
with open(os.path.join(d, name + ".calls"), "a") as f:
    f.write(json.dumps({{"args": sys.argv[1:], "stdin": data, "cwd": os.getcwd()}}) + "\\n")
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

    def cwds(self, name) -> list[str]:
        return [c["cwd"] for c in self._log(name)]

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
    dirs = {
        Path(d) for d in (fake_dir if isinstance(fake_dir, (set, frozenset)) else [fake_dir]) if d
    }
    return bool(found and found.parent in dirs)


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
                status, payload = fake.answer(self.command, self.path, body, dict(self.headers))
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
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

    def answer(self, method, path, body, headers):
        """(status, JSON payload or raw bytes) of one request; subclasses script a service here."""
        return self.routes.get((method, path), (404, {"error": "no route"}))

    def route(self, method, path, payload, status=200):
        self.routes[(method, path)] = (status, payload)

    def close(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


def _mlflow_rules():
    """`refused` of the QA stand-in: both fakes turn down what a real MLflow server turns down."""
    path = Path(__file__).parent.parent / "qa" / "matrix" / "support" / "fake_mlflow.py"
    spec = importlib.util.spec_from_file_location("qa_fake_mlflow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.refused


class FakeMlflow(FakeHttp):
    """A scripted MLflow tracking server (REST /api/2.0/mlflow/...): experiments, runs, metrics, params,
    tags, artifacts (the artifact proxy). A name or a changed parameter a real server refuses is a 400
    here too (BUG-042). `auth` is the exact Authorization header it demands (else 401);
    `fail` is a status every request answers (a server in trouble); `stop()` makes it unreachable."""

    def __init__(self, auth: str | None = None):
        self.experiments: dict = {}
        self.runs: dict = {}
        self.artifacts: dict = {}
        self.auth, self.fail = auth, None
        self.refused = _mlflow_rules()
        super().__init__()

    def answer(self, method, path, body, headers):
        if self.auth and headers.get("Authorization") != self.auth:
            return 401, {"error_code": "UNAUTHENTICATED"}
        if self.fail:
            return self.fail, {"error_code": "INTERNAL_ERROR"}
        route, _, query = path.partition("?")
        if route.startswith("/api/2.0/mlflow-artifacts/artifacts/"):
            self.artifacts[route.split("/artifacts/", 1)[1]] = body
            return 200, {}
        data = json.loads(body) if body else {}
        name = route.removeprefix("/api/2.0/mlflow/")
        if name == "experiments/get-by-name":
            wanted = urllib.parse.parse_qs(query)["experiment_name"][0]
            if wanted not in self.experiments:
                return 404, {"error_code": "RESOURCE_DOES_NOT_EXIST"}
            return 200, {"experiment": {"experiment_id": self.experiments[wanted], "name": wanted}}
        if name == "experiments/search":
            return 200, {
                "experiments": [
                    {"experiment_id": i, "name": n} for n, i in self.experiments.items()
                ]
            }
        if name == "experiments/create":
            self.experiments[data["name"]] = str(len(self.experiments) + 1)
            return 200, {"experiment_id": self.experiments[data["name"]]}
        if name == "runs/create":
            rid = f"run{len(self.runs) + 1:03d}"
            self.runs[rid] = {"experiment": data["experiment_id"], "status": "RUNNING", "name": data.get("run_name"),
                              "metrics": [], "params": {}, "tags": {t["key"]: t["value"] for t in data["tags"]}}  # fmt: skip
            return 200, {"run": {"info": {"run_id": rid, "experiment_id": data["experiment_id"]}}}
        run = self.runs.get(data.get("run_id"))
        if run is None:
            return 404, {"error_code": "RESOURCE_DOES_NOT_EXIST"}
        if name == "runs/log-batch":
            why = self.refused(data, run["params"])
            if why:
                return 400, {"error_code": "INVALID_PARAMETER_VALUE", "message": why}
            run["metrics"] += data["metrics"]
            run["params"].update({p["key"]: p["value"] for p in data["params"]})
            run["tags"].update({t["key"]: t["value"] for t in data["tags"]})
            return 200, {}
        if name == "runs/update":
            run["status"] = data["status"]
            return 200, {"run_info": {"status": data["status"]}}
        return 404, {"error_code": "ENDPOINT_NOT_FOUND"}

    def metric(self, run_id, key):
        """[(step, value)] of one metric of a run, in the order they arrived."""
        return [(m["step"], m["value"]) for m in self.runs[run_id]["metrics"] if m["key"] == key]

    def stop(self):
        """The server goes away: the next request is refused."""
        self.close()
