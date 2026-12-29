"""Helpers shared by the support scripts. They run INSIDE the target with `dlnet run-script`,
i.e. on the bundled Python of the installed product (numpy, no pytest, no repo checkout).

Everything here is stdlib + numpy. Scripts print `OK <name>` / `BAD <name>: <why>` markers and a
final `<TAG> DONE bad=N`; the runner's Expected lines match on those.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


class _LazyNumpy:
    """numpy is only needed to make data; the browser driver runs on a Python without it."""

    def __getattr__(self, name):
        import numpy

        return getattr(numpy, name)


np = _LazyNumpy()

TRACE = "Traceback (most recent call last)"
DLNET = os.environ.get("DLNET_BIN", "dlnet")


def sh(argv, env=None, timeout=300, cwd=None, inp=None):
    """Run a command; (returncode, combined output). Never raises on failure or timeout."""
    try:
        r = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=cwd,
            input=inp,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        return 124, out + f"\n[timeout after {timeout}s]"
    except FileNotFoundError as e:
        return 127, f"command not found: {e.filename}"
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def container_id(pid="self") -> str | None:
    """The `libpod-<64 hex>` id in /proc/<pid>/cgroup, or None (private cgroup namespace, gone)."""
    import re

    try:
        text = Path(f"/proc/{pid}/cgroup").read_text()
    except OSError:
        return None
    m = re.search(r"libpod-([0-9a-f]{64})", text)
    return m.group(1) if m else None


def in_my_container(pid) -> bool:
    """False only for a process proven to belong to ANOTHER container (Toolbx shares host pids)."""
    mine, theirs = container_id("self"), container_id(pid)
    return mine is None or theirs is None or mine == theirs


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, seconds: float = 40, headers=None) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        try:
            req = urllib.request.Request(url, headers=headers or {})
            urllib.request.urlopen(req, timeout=2).read()
            return True
        except urllib.error.HTTPError:
            return True  # it answers (401 / 403 are answers)
        except (OSError, ValueError):
            time.sleep(0.3)
    return False


def http(method, url, body=None, headers=None, timeout=60):
    """(status, text) of one request; HTTP errors are returned, not raised."""
    st, text, _ = http_h(method, url, body, headers, timeout)
    return st, text


def http_h(method, url, body=None, headers=None, timeout=60):
    """(status, text, response headers) of one request."""
    data = json.dumps(body).encode() if body is not None else None
    h = {"Content-Type": "application/json", **(headers or {})} if data else dict(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace"), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), dict(e.headers)
    except OSError as e:
        return 0, f"{type(e).__name__}: {e}", {}


def spawn(argv, env=None, cwd=None, log=None):
    """Start a background process in its own process group; returns the Popen."""
    out = open(log, "w") if log else subprocess.DEVNULL  # noqa: SIM115
    return subprocess.Popen(
        argv,
        env=env,
        cwd=cwd,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


def script_argv(path, *args) -> list[str]:
    """argv that runs a Python script with THIS interpreter. In the installed program
    `sys.executable` is `dlnet` itself (a frozen bundle), which runs a script as `dlnet run-script`."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "run-script", str(path), *map(str, args)]
    return [sys.executable, str(path), *map(str, args)]


def system_python() -> str | None:
    """A real Python 3 of the machine (not the bundle), for steps that must run without DLNet."""
    import shutil

    return shutil.which("python3")


def stop(proc, sig=signal.SIGTERM, wait=15):
    """Signal the whole process group of `proc` and wait for it; returns its exit code."""
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        return proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        return proc.wait(timeout=10)


class Report:
    """Collects OK / BAD markers for one script."""

    def __init__(self, tag: str):
        self.tag, self.bad, self.ok = tag, 0, 0

    def check(self, name: str, cond, why: str = "") -> bool:
        if cond:
            self.ok += 1
            print(f"OK {name}", flush=True)
        else:
            self.bad += 1
            print(f"BAD {name}: {why}"[:600], flush=True)
        return bool(cond)

    def done(self) -> int:
        print(f"{self.tag} DONE ok={self.ok} bad={self.bad}", flush=True)
        return 1 if self.bad else 0


# ----------------------------------------------------------------------------------- MCP stdio


class Stdio:
    """A `dlnet mcp --stdio` process driven with raw JSON-RPC lines."""

    def __init__(self, env=None, extra=(), wrap=None):
        argv = [DLNET, "mcp", "--stdio", *extra]
        self.p = subprocess.Popen(
            wrap(argv) if wrap else argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        self.n = 0

    def call(self, method, params=None, timeout=120):
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        end = time.time() + timeout
        while time.time() < end:
            line = self.p.stdout.readline()
            if not line:
                return {"transport_error": "stdout closed"}
            try:
                got = json.loads(line)
            except ValueError:
                return {"transport_error": f"not JSON: {line[:200]}"}
            if got.get("id") == self.n:
                return got
        return {"transport_error": "timeout"}

    def tool(self, name, args=None, timeout=300):
        return self.call("tools/call", {"name": name, "arguments": args or {}}, timeout)

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            return self.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            stop(self.p, signal.SIGKILL)
            return -9


def tool_text(reply: dict) -> str:
    res = reply.get("result") or {}
    return "".join(c.get("text", "") for c in res.get("content", []))


# ----------------------------------------------------------------------------------- data


def _csv(path, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        f.writelines(",".join("" if v is None else str(v) for v in r) + "\n" for r in rows)


def _tab(rng, n, kind):
    x = rng.random((n, 3))
    if kind == "multiclass":
        y = np.digitize(x[:, 0] + x[:, 1], [0.7, 1.3])
    elif kind == "regression":
        y = np.round(2 * x[:, 0] - x[:, 1] + 0.1 * rng.normal(size=n), 4)
    else:
        y = (x[:, 0] + x[:, 1] > 1).astype(int)
    return x, y


def make_data(kind: str, directory: str) -> dict:
    """Write a small dataset of this kind; returns {path, target, plugin, extra (CLI args), task}."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    out = {
        "path": str(d / "data.csv"),
        "target": "y",
        "plugin": "tabular",
        "extra": [],
        "kind": kind,
    }
    if kind.startswith("tab-"):
        sub = kind[4:]
        n = {"tiny": 12, "large": 30000}.get(sub, 240)
        x, y = _tab(
            rng, n, {"multiclass": "multiclass", "regression": "regression"}.get(sub, "binary")
        )
        header = ["a", "b", "c", "y"]
        rows = [[*map(float, r), yy] for r, yy in zip(x, y)]
        if sub == "missing":
            for i in range(0, n, 9):
                rows[i][1] = None
        if sub == "categorical":
            header = ["a", "color", "c", "y"]
            for i, r in enumerate(rows):
                r[1] = ["red", "green", "blue"][int(x[i, 1] * 3) % 3]
        if sub == "idcol":
            header = ["row_id", "a", "b", "y"]
            rows = [[f"id_{i:06d}", *r[:2], r[3]] for i, r in enumerate(rows)]
        if sub == "dup-columns":
            header = ["a", "b", "a", "y"]
        _csv(out["path"], header, rows)
        return out
    out["path"] = str(d / "data.npz")
    out["target"] = None
    if kind == "image":
        X = rng.normal(scale=0.5, size=(240, 8, 8)).astype(np.float32)
        y = rng.integers(0, 2, 240)
        for i in range(240):
            k = rng.integers(1, 7)
            if y[i]:
                X[i, k, :] += 2.0
            else:
                X[i, :, k] += 2.0
        np.savez(out["path"], X=X, y=y)
        out["plugin"] = "image_classification"
    elif kind == "timeseries":
        y = rng.integers(0, 2, 240)
        tt = np.arange(32)[None, :, None]
        freq = np.where(y, 0.9, 0.3)[:, None, None]
        X = np.sin(freq * tt + rng.uniform(0, 6.28, (240, 1, 1))) + rng.normal(
            scale=0.3, size=(240, 32, 2)
        )
        np.savez(out["path"], X=X.astype(np.float32), y=y)
        out["plugin"] = "timeseries"
    elif kind == "segmentation":
        X = rng.normal(scale=0.3, size=(80, 12, 12)).astype(np.float32)
        y = np.zeros((80, 12, 12), dtype=np.int64)
        for i in range(80):
            r, c = rng.integers(0, 6, 2)
            X[i, r : r + 5, c : c + 5] += 1.5
            y[i, r : r + 5, c : c + 5] = 1
        np.savez(out["path"], X=X, y=y)
        out["plugin"] = "image_segmentation"
    elif kind == "hsi":
        # 48x48 = 3x3 blocks of the default block size 16. The four classes run in diagonal stripes
        # two pixels wide, so the interior of every block (what a patch of 9 keeps inside it) holds
        # all four classes and the default block split puts every class in train, val and test.
        h = w = 48
        rr, cc = np.mgrid[0:h, 0:w]
        gt = ((rr // 2 + cc // 2) % 4 + 1).astype(np.int64)
        base = np.cumsum(rng.normal(size=(4, 10)), axis=1)
        cube = base[gt - 1] + rng.normal(scale=0.8, size=(h, w, 10))
        np.savez(out["path"], cube=cube.astype(np.float32), gt=gt)
        out["plugin"] = "hsi"
    elif kind == "hsi-block-split":
        # 64x64 = 4x4 blocks of the default block size 16; five classes in diagonal stripes two pixels
        # wide, so the interior of every block (what a patch of 9 keeps) holds all five classes and
        # whichever blocks the split sends to train, val and test, every class is in every part
        h = w = 64
        rr, cc = np.mgrid[0:h, 0:w]
        gt = ((rr // 2 + cc // 2) % 5 + 1).astype(np.int64)
        base = np.cumsum(rng.normal(size=(5, 10)), axis=1)
        cube = base[gt - 1] + rng.normal(scale=0.8, size=(h, w, 10))
        np.savez(out["path"], cube=cube.astype(np.float32), gt=gt)
        out["plugin"] = "hsi"
    elif kind == "hsi-sr":
        yy, xx = np.mgrid[0:64, 0:64] / 64
        pats = np.stack(
            [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
        )
        cube = np.einsum("khw,kb->hwb", pats, rng.random((3, 6))) + 0.05 * rng.random((64, 64, 6))
        np.savez(out["path"], hr=(cube - cube.min()).astype(np.float32))
        out["plugin"] = "hsi_sr"
    elif kind == "graph":
        n, nodes, f = 90, 8, 4
        A = (rng.random((n, nodes, nodes)) < 0.3).astype(np.float32)
        A = np.maximum(A, A.transpose(0, 2, 1))
        X = rng.normal(size=(n, nodes, f)).astype(np.float32)
        y = (A.sum((1, 2)) > np.median(A.sum((1, 2)))).astype(int)
        np.savez(out["path"], X=X, A=A, y=y)
        out["plugin"] = "graph"
    elif kind == "recsys":
        ids = np.stack([rng.integers(0, 20, 400), rng.integers(0, 15, 400)], 1)
        y = ((ids[:, 0] % 3) + (ids[:, 1] % 2) + rng.normal(scale=0.2, size=400)).astype(np.float32)
        np.savez(out["path"], ids=ids, y=y)
        out["plugin"] = "recsys"
    elif kind == "reconstruction":
        X = rng.normal(scale=0.3, size=(80, 12, 12)).astype(np.float32)
        X[:, 3:9, 3:9] += 1.0
        np.savez(out["path"], X=X)
        out["plugin"] = "image_reconstruction"
    elif kind == "gan":
        X = rng.normal(scale=0.1, size=(300, 8, 8)).astype(np.float32)
        left = rng.random(300) < 0.5
        X[left, 1:4, 1:4] += 1.0
        X[~left, 4:7, 4:7] += 1.0
        np.savez(out["path"], X=X)
        out["plugin"] = "gan"
    else:
        raise ValueError(f"unknown data kind {kind!r}")
    return out


def design_argv(data: dict, out: str, budget="12s", seed=1, k=1) -> list[str]:
    """`dlnet design` (or `gan`) for a dataset made by make_data()."""
    if data["plugin"] == "gan":
        return [DLNET, "gan", "--data", data["path"], "--candidates", "2", "--epochs", "3",
                "--seeds", "1", "--budget-s", "30", "--topk", "1", "--out", out]  # fmt: skip
    argv = [
        DLNET,
        "design",
        "-d",
        data["path"],
        "-b",
        budget,
        "-k",
        str(k),
        "-o",
        out,
        "--seed",
        str(seed),
    ]
    if data["target"]:
        argv += ["-t", data["target"]]
    if data["plugin"] != "tabular" and data["plugin"] not in ("hsi",):
        argv += ["--plugin", data["plugin"]]
    return argv


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def say(*a):
    print(*a, flush=True)
    sys.stdout.flush()


def json_in(text):
    """The first JSON object or array in a text that may hold progress lines around it (or None)."""
    dec = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        i = min((j for j in (text.find("{", pos), text.find("[", pos)) if j >= 0), default=-1)
        if i < 0:
            return None
        try:
            return dec.raw_decode(text[i:])[0]
        except ValueError:
            pos = i + 1
    return None


def slurp(path) -> str:
    """The text of a file ('' when it does not exist)."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def form_flags(options: list[dict]) -> set[str]:
    """What a form of the dashboard can say: `--x` / `--no-x` is one yes / no choice (BUG-260)."""
    names = {o["flag"] or o["dest"] for o in options}
    return names | {o["no_flag"] for o in options if o.get("no_flag")}
