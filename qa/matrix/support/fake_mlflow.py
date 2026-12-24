"""A scripted MLflow tracking server for the QA journeys (standard library only, runs in the target).

    fake_mlflow.py --port 5055 [--state state.json]    # (a state file that exists is loaded) prints `fake-mlflow <port>`, serves until SIGTERM

It answers the REST calls `dlnet mlflow` makes (/api/2.0/mlflow/... and the artifact proxy), keeps
experiments, runs, metrics, params, tags and artifact names in memory, shows them at `GET /_qa/state`
and writes them to `--state` on exit. Stopping it (SIGTERM, or `Server.stop()` in tests) is how a
journey simulates a server that goes away in the middle of a training.
"""

from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import signal
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API = "/api/2.0/mlflow/"
ART = "/api/2.0/mlflow-artifacts/artifacts/"
NAME = re.compile(r"[/\w.\- :]+")


def refused(data: dict, params: dict) -> str | None:
    """Why a real server (checked against MLflow 3.19) answers this `runs/log-batch` with HTTP 400 and
    INVALID_PARAMETER_VALUE, or None when it takes it; `params` are the ones the run already has."""
    for field, what in (("metrics", "name"), ("params", "key"), ("tags", "key")):
        for i, item in enumerate(data.get(field, [])):
            key = item["key"]
            bad = f"Invalid value {json.dumps(key)} for parameter '{field}[{i}].{what}' supplied: Names may "
            if not NAME.fullmatch(key):
                return bad + ("only contain alphanumerics, underscores (_), dashes (-), periods (.), "
                              "spaces ( ), colon(:) and slashes (/).")  # fmt: skip
            if posixpath.normpath(key) != key or key == "." or key.startswith(("..", "/")):
                return (
                    bad
                    + "be treated as files in certain cases, and must not resolve to other names"
                )
    new = data.get("params", [])
    if len(new) > 100:
        return f"A batch logging request can contain at most 100 params. Got {len(new)} params."
    if len({p["key"] for p in new}) < len(new):
        return "Duplicate parameter keys have been submitted"
    if any(params.get(p["key"], p["value"]) != p["value"] for p in new):
        return "Changing param values is not allowed."
    return None


class State:
    def __init__(self):
        self.experiments: dict[str, str] = {}
        self.runs: dict[str, dict] = {}
        self.artifacts: dict[str, int] = {}
        self.lock = threading.Lock()

    def load(self, data: dict) -> None:
        """Start from a state written by an earlier run of the server (a restart keeps what was recorded)."""
        self.experiments = dict(data.get("experiments", {}))
        self.runs = dict(data.get("runs", {}))
        self.artifacts = {name: 0 for name in data.get("artifacts", [])}

    def dump(self) -> dict:
        return {
            "experiments": self.experiments,
            "runs": self.runs,
            "artifacts": sorted(self.artifacts),
        }

    def answer(self, route: str, query: str, body: bytes) -> tuple[int, dict]:
        if route.startswith(ART):
            self.artifacts[route[len(ART) :]] = len(body)
            return 200, {}
        data = json.loads(body) if body else {}
        name = route[len(API) :]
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
            self.runs[rid] = {
                "experiment": data["experiment_id"], "status": "RUNNING", "name": data.get("run_name"),
                "metrics": [], "params": {}, "tags": {t["key"]: t["value"] for t in data.get("tags", [])},
            }  # fmt: skip
            return 200, {"run": {"info": {"run_id": rid, "experiment_id": data["experiment_id"]}}}
        run = self.runs.get(data.get("run_id"))
        if run is None:
            return 404, {"error_code": "RESOURCE_DOES_NOT_EXIST"}
        if name == "runs/log-batch":
            why = refused(data, run["params"])
            if why:
                return 400, {"error_code": "INVALID_PARAMETER_VALUE", "message": why}
            run["metrics"] += data.get("metrics", [])
            run["params"].update({p["key"]: p["value"] for p in data.get("params", [])})
            run["tags"].update({t["key"]: t["value"] for t in data.get("tags", [])})
            return 200, {}
        if name == "runs/update":
            run["status"] = data["status"]
            return 200, {"run_info": {"status": data["status"]}}
        return 404, {"error_code": "ENDPOINT_NOT_FOUND"}


class Server:
    """The server on a free (or given) loopback port, in a thread."""

    def __init__(self, port: int = 0, state_file: str | None = None):
        state = self.state = State()
        if state_file and os.path.isfile(state_file):
            with open(state_file, encoding="utf-8") as f:
                state.load(json.load(f))

        class Handler(BaseHTTPRequestHandler):
            def _do(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(size) if size else b""
                route, _, query = self.path.partition("?")
                with state.lock:
                    if route == "/_qa/state":
                        code, out = 200, state.dump()
                    else:
                        code, out = state.answer(route, query, body)
                raw = json.dumps(out).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_PUT = _do

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--state", help="write the recorded state here on exit")
    args = ap.parse_args(argv)
    srv = Server(args.port, args.state)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    signal.signal(signal.SIGINT, lambda *_: done.set())
    print(f"fake-mlflow {srv.port}", flush=True)
    done.wait()
    srv.stop()
    if args.state:
        with open(args.state, "w", encoding="utf-8") as f:
            json.dump(srv.state.dump(), f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
