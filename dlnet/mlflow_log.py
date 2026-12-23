"""Record a training run on an MLflow server (standard library only, MLflow REST `/api/2.0/mlflow/...`).

This file is copied verbatim into every exported package next to `core.py`, which imports it
optionally: a package without it, or a run without MLFLOW_TRACKING_URI, trains exactly as before.

Switched on by the environment (what `dlnet mlflow set` writes for the jobs it starts):

    MLFLOW_TRACKING_URI        http(s)://host:5000 (a local folder path is not supported)
    MLFLOW_EXPERIMENT_NAME     experiment, created when missing (default: dlnet)
    MLFLOW_TRACKING_TOKEN      bearer token, or
    MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD   basic authentication
    DLNET_MLFLOW_MODEL=1       also upload the weights (model.pt) at the end

Tracking never stops training: every request has a 3 s timeout, the first failure prints one warning
and turns MLflow off for the rest of the run. `<track>/metrics.jsonl` stays the source of truth;
`dlnet mlflow sync` replays it. `<track>/mlflow.json` keeps the run id and the last logged epoch,
so a resumed run goes on in the same MLflow run without repeating a step.
"""

from __future__ import annotations

import base64
import http.client
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

TIMEOUT = 3.0
API = "/api/2.0/mlflow/"
ARTIFACTS = "/api/2.0/mlflow-artifacts/artifacts/"
EPOCH_KEYS = ("train_loss", "val", "lr", "seconds", "gpu_mem_mb")
FILES = ("config.yaml", "report.md", "metrics.jsonl")
MAX_PARAMS = 100


class MlflowError(Exception):
    """kind: unreachable (no answer in time), auth (401 / 403) or server (any other HTTP error)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# ------------------------------------------------------------------------------ the server


def settings(env=None) -> dict | None:
    """The connection described by the environment, or None when MLflow is not switched on."""
    env = os.environ if env is None else env
    uri = (env.get("MLFLOW_TRACKING_URI") or "").strip().rstrip("/")
    if not uri.startswith(("http://", "https://")):
        return None
    headers = {}
    if env.get("MLFLOW_TRACKING_TOKEN"):
        headers["Authorization"] = "Bearer " + env["MLFLOW_TRACKING_TOKEN"]
    elif env.get("MLFLOW_TRACKING_USERNAME"):
        pair = f"{env['MLFLOW_TRACKING_USERNAME']}:{env.get('MLFLOW_TRACKING_PASSWORD', '')}"
        headers["Authorization"] = "Basic " + base64.b64encode(pair.encode()).decode()
    return {
        "uri": uri,
        "experiment": env.get("MLFLOW_EXPERIMENT_NAME") or "dlnet",
        "headers": headers,
    }


def request(cfg, method, path, body=None, raw=None, timeout=TIMEOUT) -> dict:
    """One request; the decoded JSON answer ({} when empty). Raises MlflowError."""
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    ctype = "application/octet-stream" if raw is not None else "application/json"
    req = urllib.request.Request(
        cfg["uri"] + path,
        data=data,
        method=method,
        headers={**cfg["headers"], "Content-Type": ctype},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise MlflowError(
                "auth", f"{cfg['uri']} refused the credentials (HTTP {e.code})"
            ) from None
        raise MlflowError(
            "server", f"{cfg['uri']} answered HTTP {e.code} to {method} {path}"
        ) from None
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise MlflowError("unreachable", f"{cfg['uri']} did not answer: {e}") from None
    try:
        return json.loads(text) if text.strip() else {}
    except ValueError:
        raise MlflowError("server", f"{cfg['uri']} sent a reply that is not JSON") from None


def experiment_id(cfg, name: str) -> str:
    """The id of experiment `name`, created when the server does not know it."""
    try:
        got = request(
            cfg,
            "GET",
            API + "experiments/get-by-name?" + urllib.parse.urlencode({"experiment_name": name}),
        )
        return str(got["experiment"]["experiment_id"])
    except MlflowError as e:
        if (
            e.kind != "server"
        ):  # a missing experiment is a 404: create it; anything else is a real problem
            raise
    return str(request(cfg, "POST", API + "experiments/create", {"name": name})["experiment_id"])


def create_run(cfg, exp_id: str, name: str, tags: dict) -> dict:
    body = {
        "experiment_id": exp_id,
        "start_time": _ms(),
        "run_name": name,
        "tags": [{"key": k, "value": str(v)} for k, v in tags.items()],
    }
    return request(cfg, "POST", API + "runs/create", body)["run"]["info"]


def ping(cfg) -> None:
    """Raise MlflowError unless the server answers and accepts the credentials (reads, creates nothing)."""
    request(cfg, "POST", API + "experiments/search", {"max_results": 1})


def log_batch(cfg, run_id: str, metrics=(), params=(), tags=()) -> None:
    request(cfg, "POST", API + "runs/log-batch", {"run_id": run_id, "metrics": list(metrics),
                                                  "params": list(params), "tags": list(tags)})  # fmt: skip


def finish_run(cfg, run_id: str, status: str = "FINISHED") -> None:
    request(
        cfg, "POST", API + "runs/update", {"run_id": run_id, "status": status, "end_time": _ms()}
    )


def upload(cfg, exp_id: str, run_id: str, path: Path, name: str | None = None) -> None:
    """Upload one file as an artifact of the run (the server's artifact proxy: `mlflow server --serve-artifacts`)."""
    target = f"{exp_id}/{run_id}/artifacts/{urllib.parse.quote(name or path.name)}"
    request(cfg, "PUT", ARTIFACTS + target, raw=path.read_bytes(), timeout=30.0)


def run_url(uri: str, exp_id: str, run_id: str) -> str:
    return f"{uri}/#/experiments/{exp_id}/runs/{run_id}"


def metric_list(prefix: str, scores, step: int) -> list[dict]:
    """[{key, value, timestamp, step}] of the finite numbers in a dict, keys named `<prefix>_<key>` (or `<key>`)."""
    ts = _ms()
    return [{"key": f"{prefix}_{k}" if prefix else k, "value": float(v), "timestamp": ts, "step": step}
            for k, v in (scores or {}).items() if _number(v)]  # fmt: skip


def _ms() -> int:
    return int(time.time() * 1000)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ------------------------------------------------------------------------------ the run files


def config_params(path: Path) -> dict:
    """`key: value` pairs of a config.yaml as flat params ("a.b" for a nested key). Lists are skipped."""
    out: dict = {}
    if not path.exists():
        return out
    stack: list = []
    skip = None  # indent of the key whose list is being skipped
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        indent = len(line) - len(line.lstrip())
        if not text or text.startswith("#"):
            continue
        if skip is not None and indent > skip:
            continue
        skip = None
        if text.startswith("- "):
            skip = stack[-1][0] if stack else -1
            continue
        key, sep, value = text.partition(":")
        if not sep:
            continue
        while stack and stack[-1][0] >= indent:
            stack.pop()
        value = value.strip().strip("'\"")
        if not value:
            stack.append((indent, key.strip()))
        else:
            out[".".join([*(s[1] for s in stack), key.strip()])] = value[:250]
    return dict(list(out.items())[:MAX_PARAMS])


def git_sha(folder: Path) -> str | None:
    if os.environ.get("DLNET_GIT_SHA"):
        return os.environ["DLNET_GIT_SHA"]
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True,
                           timeout=2, check=False)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    sha = r.stdout.strip()
    return sha if r.returncode == 0 and len(sha) >= 7 else None


def exp_tags(env, folder) -> dict:
    """`dlnet.exp`, `dlnet.branch`, `dlnet.commit` for a run made in an experiment worktree
    (`dlnet/exp/E012-...`): from DLNET_EXP and DLNET_EXP_BRANCH when the agent was pinned, else from
    the git branch of `folder`. Empty for any other run."""
    exp, branch = env.get("DLNET_EXP") or "", env.get("DLNET_EXP_BRANCH") or ""
    if not branch:
        try:
            r = subprocess.run(["git", "symbolic-ref", "--short", "-q", "HEAD"], cwd=folder,
                               capture_output=True, text=True, timeout=2, check=False)  # fmt: skip
        except (OSError, subprocess.SubprocessError):
            return {}
        branch = r.stdout.strip() if r.returncode == 0 else ""
    found = re.match(r"^dlnet/exp/(E\d{3,})-", branch)
    exp = exp or (found.group(1) if found else "")
    if not exp:
        return {}
    tags = {"dlnet.exp": exp, "dlnet.branch": branch}
    sha = git_sha(Path(folder))
    if sha:
        tags["dlnet.commit"] = sha
    return tags


# ------------------------------------------------------------------------------ one tracked run

_TRACKERS: dict = {}


def tracker(folder, resume: bool = False, package=None, env=None, tags=None):
    """The Tracker of the run recorded in `folder` (one per process and folder), or None when MLflow is
    not switched on. `resume`: go on in the run `folder/mlflow.json` names; else a new run starts."""
    cfg = settings(env)
    if cfg is None:
        return None
    key = str(Path(folder).resolve())
    if key not in _TRACKERS:
        _TRACKERS[key] = Tracker(
            Path(folder), cfg, resume, Path(package or Path(__file__).parent), tags
        )
    return _TRACKERS[key]


class Tracker:
    def __init__(
        self, folder: Path, cfg: dict, resume: bool, package: Path, tags: dict | None = None
    ):
        self.folder, self.cfg, self.package, self.tags = folder, cfg, package, tags or {}
        self.off = False
        self.error: MlflowError | None = None
        self.state: dict = {}
        if resume:
            try:
                self.state = json.loads((folder / "mlflow.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.state = {}
        if self.state.get("uri") != cfg["uri"]:
            self.state = {}

    # -- plumbing
    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"mlflow.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.folder / "mlflow.json")

    def _fail(self, e: MlflowError) -> None:
        self.off, self.error = True, e
        hint = (" (check the token or user name in `dlnet mlflow set`)" if e.kind == "auth"
                else " (the run goes on; `dlnet mlflow sync` records it later)")  # fmt: skip
        print(
            f"warning: MLflow tracking is off for this run: {e}{hint}", file=sys.stderr, flush=True
        )

    def _run(self) -> str | None:
        """The id of the run, created on first use; None when it cannot be created."""
        if self.state.get("run_id"):
            return self.state["run_id"]
        env = os.environ
        tags = {"dlnet.trial_id": env.get("DLNET_TRIAL_ID") or self.folder.name,
                "dlnet.package": env.get("DLNET_PACKAGE") or self.package.name}  # fmt: skip
        sha = git_sha(self.package)
        if sha:
            tags["mlflow.source.git.commit"] = sha
        if env.get("MLFLOW_PARENT_RUN_ID"):
            tags["mlflow.parentRunId"] = env["MLFLOW_PARENT_RUN_ID"]
        tags.update(exp_tags(env, Path.cwd()))
        tags.update(self.tags)
        try:
            exp = experiment_id(self.cfg, self.cfg["experiment"])
            info = create_run(self.cfg, exp, tags["dlnet.trial_id"], tags)
            params = [
                {"key": k, "value": v}
                for k, v in config_params(self.package / "config.yaml").items()
            ]
            if params:
                log_batch(self.cfg, info["run_id"], params=params)
        except MlflowError as e:
            self._fail(e)
            return None
        self.state = {"uri": self.cfg["uri"], "experiment_id": exp, "run_id": info["run_id"], "last_step": 0,
                      "url": run_url(self.cfg["uri"], exp, info["run_id"]), "finished": False}  # fmt: skip
        self._save()
        return info["run_id"]

    # -- what core.py calls
    def row(self, row: dict) -> None:
        """One line of metrics.jsonl: an epoch row, or the closing row ({"final": true, ...})."""
        if row.get("final"):
            return self.final(row)
        step = int(row.get("epoch") or 0)
        if self.off or step <= self.state.get("last_step", 0):
            return
        run = self._run()
        if run is None:
            return
        metrics = metric_list("", {k: row.get(k) for k in EPOCH_KEYS}, step)
        try:
            log_batch(self.cfg, run, metrics=metrics)
        except MlflowError as e:
            self._fail(e)
            return
        self.state["last_step"] = step
        self._save()

    def final(self, row: dict) -> None:
        """The closing row: val_* and test_* scores, the files, and the run is set to FINISHED."""
        if self.off or self.state.get("finished"):
            return
        run = self._run()
        if run is None:
            return
        step = self.state.get("last_step", 0)
        metrics = metric_list("val", row.get("val"), step) + metric_list(
            "test", row.get("test"), step
        )
        metrics += metric_list("", {"params": row.get("params")}, step)
        try:
            log_batch(self.cfg, run, metrics=metrics)
            for path, name in self.files():
                upload(self.cfg, self.state["experiment_id"], run, path, name)
            finish_run(self.cfg, run)
        except MlflowError as e:
            self._fail(e)
            return
        self.state["finished"] = True
        self._save()

    def end(self, status: str) -> None:
        """Close a run whose training never wrote a closing row (FAILED or KILLED)."""
        if self.off or self.state.get("finished") or not self.state.get("run_id"):
            return
        try:
            finish_run(self.cfg, self.state["run_id"], status)
        except MlflowError as e:
            self._fail(e)
            return
        self.state["finished"] = True
        self._save()

    def files(self) -> list:
        """(path, artifact name) of what is uploaded: config.yaml, report.md and metrics.jsonl (the run's
        folder first, then the package's)."""
        found = []
        for name in FILES:
            for d in (self.folder, self.package):
                if (d / name).is_file():
                    found.append((d / name, name))
                    break
        return found

    def model(self) -> None:
        """Upload the weights (model.pt) when DLNET_MLFLOW_MODEL=1; core.save_artifacts calls it."""
        weights = self.package / "model.pt"
        if self.off or os.environ.get("DLNET_MLFLOW_MODEL") != "1" or not self.state.get("run_id") \
                or not weights.is_file():  # fmt: skip
            return
        try:
            upload(self.cfg, self.state["experiment_id"], self.state["run_id"], weights)
        except MlflowError as e:
            self._fail(e)
