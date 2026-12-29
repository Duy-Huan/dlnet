"""Record a training run on an MLflow server (standard library only, MLflow REST `/api/2.0/mlflow/...`).

This file is copied verbatim into every exported package next to `core.py`, which imports it
optionally: a package without it, or a run without MLFLOW_TRACKING_URI, trains exactly as before.
A research project (`dlnet project new`) has it in `lib/` and calls `project_run` and `add_scores`.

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
import functools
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
FILES = ("config.yaml", "report.md", "metrics.jsonl")
STATE = "mlflow.json"
OFF: dict = {"uri": "", "experiment": "", "headers": {}}
MAX_PARAMS = 100
MAX_NAME = 250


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
        said = _said(e)
        if "Invalid Host header" in said:  # MLflow 3.5 and later, 403 as for a wrong password
            host = urllib.parse.urlsplit(cfg["uri"]).netloc.rpartition("@")[2]
            raise MlflowError(
                "server",
                f"{cfg['uri']} is reached, but MLflow does not know the name {host!r}: start it with "
                f"`mlflow server ... --allowed-hosts {host}` (more names after a comma), or use its "
                "address in the LAN (192.168.x.x, 10.x.x.x)",
            ) from None
        if e.code in (401, 403):
            raise MlflowError(
                "auth", f"{cfg['uri']} refused the credentials (HTTP {e.code})"
            ) from None
        raise MlflowError(
            "server", f"{cfg['uri']} answered HTTP {e.code} to {method} {path}{said}"
        ) from None
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise MlflowError("unreachable", f"{cfg['uri']} did not answer: {e}") from None
    try:
        return json.loads(text) if text.strip() else {}
    except ValueError:
        raise MlflowError("server", f"{cfg['uri']} sent a reply that is not JSON") from None


def _said(e: urllib.error.HTTPError) -> str:
    """`: <the server's own explanation>` of a refusal, `""` when it gave none (or a web page)."""
    try:
        text = e.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return ""
    try:
        data = json.loads(text)
        text = str(data.get("message") or "") if isinstance(data, dict) else ""
    except ValueError:
        text = "" if "<" in text else text
    text = " ".join(text.split())[:300]
    return f": {text}" if text else ""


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


def artifact_place(info: dict) -> str:
    """Where the artifact proxy keeps the files of a run (`1/<run id>/artifacts`), from the answer to
    `runs/create`; `""` when the run keeps them in a folder that only the server's machine can write."""
    uri = str(info.get("artifact_uri") or "")
    if uri and not uri.startswith("mlflow-artifacts:"):
        return ""
    place = urllib.parse.urlsplit(uri).path.strip("/")
    return place or f"{info['experiment_id']}/{info['run_id']}/artifacts"


def upload(cfg, place: str, path: Path, name: str | None = None) -> None:
    """Upload one file as an artifact of the run (the server's artifact proxy: `mlflow server --serve-artifacts`)."""
    target = f"{place}/{urllib.parse.quote(name or path.name)}"
    request(cfg, "PUT", ARTIFACTS + target, raw=path.read_bytes(), timeout=30.0)


def run_url(uri: str, exp_id: str, run_id: str) -> str:
    return f"{uri}/#/experiments/{exp_id}/runs/{run_id}"


def clean_name(name) -> str:
    """`name` as a server accepts it for a parameter or a metric (HTTP 400 otherwise): letters, digits
    and `_ - . : /` or a space, no empty, `.` or `..` part between slashes, at most 250 characters."""
    text = re.sub(r"[^\w\-. :/]", "_", str(name))[:MAX_NAME]
    return "/".join(x for x in text.split("/") if x not in ("", ".", "..")) or "_"


def metric_list(prefix: str, scores, step: int) -> list[dict]:
    """[{key, value, timestamp, step}] of the finite numbers in a dict, keys named `<prefix>_<key>` (or `<key>`)."""
    ts = _ms()
    return [{"key": clean_name(f"{prefix}_{k}" if prefix else k), "value": float(v), "timestamp": ts, "step": step}
            for k, v in (scores or {}).items() if _number(v)]  # fmt: skip


def _ms() -> int:
    return int(time.time() * 1000)


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ------------------------------------------------------------------------------ the run files


def config_params(path: Path) -> dict:
    """`key: value` pairs of a config.yaml as flat params ("a.b" for a nested key). Lists are skipped.
    The file is JSON text (what DLNet writes) or plain YAML (what a person may turn it into)."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        cfg = json.loads(text)
    except ValueError:
        cfg = None
    pairs = _flat(cfg) if isinstance(cfg, dict) else _yaml_pairs(text)
    return {clean_name(k): v[:250] for k, v in list(pairs.items())[:MAX_PARAMS]}


def _flat(cfg: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in cfg.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        elif not isinstance(v, list):
            out[f"{prefix}{k}"] = v if isinstance(v, str) else json.dumps(v)
    return out


def _yaml_pairs(source: str) -> dict:
    out: dict = {}
    stack: list = []
    skip = None  # indent of the key whose list is being skipped
    for line in source.splitlines():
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
            out[".".join([*(s[1] for s in stack), key.strip()])] = value
    return out


def git_sha(folder: Path) -> str | None:
    if os.environ.get("DLNET_GIT_SHA"):
        return os.environ["DLNET_GIT_SHA"]
    try:
        r = subprocess.run(["git", "-c", "safe.bareRepository=explicit", "rev-parse", "HEAD"], cwd=folder, capture_output=True, encoding="utf-8", errors="replace",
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
            r = subprocess.run(["git", "-c", "safe.bareRepository=explicit", "symbolic-ref", "--short", "-q", "HEAD"], cwd=folder,
                               capture_output=True, encoding="utf-8", errors="replace", timeout=2, check=False)  # fmt: skip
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


def project_run(folder, name: str, experiment: str, tags: dict) -> Tracker:
    """The run of one seed of a research project, `with project_run(...) as run: run.row(...)`: closed
    as FINISHED at the end, FAILED after an exception, KILLED after Ctrl-C. Always a new run: training
    starts again from the first epoch. Without a server it does nothing. `experiment` is where it goes
    unless MLFLOW_EXPERIMENT_NAME names another."""
    folder = Path(folder)
    (folder / STATE).unlink(missing_ok=True)  # it names the run of the model that is replaced now
    cfg = settings({"MLFLOW_EXPERIMENT_NAME": experiment, **os.environ})
    run = Tracker(folder, cfg or OFF, False, folder, {"dlnet.trial_id": name, **tags})
    run.off = cfg is None
    run.later = f"the training goes on; its numbers stay in {folder / 'metrics.jsonl'}"
    return run


def add_scores(folder, scores: dict) -> None:
    """Scores found after the training (`test_acc`), added to the MLflow run of `folder` if it has one."""
    folder = Path(folder)
    cfg = settings()
    if cfg is not None:
        run = Tracker(folder, cfg, True, folder)
        run.later = f"the scores stay in {folder / 'run.json'}"
        run.scores(scores)


def _guarded(method):
    """Tracking never stops training: whatever goes wrong is one warning and switches it off."""

    @functools.wraps(method)
    def call(self, *args) -> None:
        if self.off:
            return
        try:
            method(self, *args)
        except MlflowError as e:
            self._fail(e)
        except (
            OSError,
            LookupError,
            TypeError,
            ValueError,
        ) as e:  # an answer of another shape, a full disk
            self._fail(MlflowError("server", f"{self.cfg['uri']}: {type(e).__name__}: {e}"))

    return call


class Tracker:
    def __init__(
        self, folder: Path, cfg: dict, resume: bool, package: Path, tags: dict | None = None
    ):
        self.folder, self.cfg, self.package, self.tags = folder, cfg, package, tags or {}
        self.later = "the run goes on; `dlnet mlflow sync` records it later"
        self.off = False
        self.error: MlflowError | None = None
        self.state: dict = {}
        if resume:
            try:
                self.state = json.loads((folder / STATE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.state = {}
        if self.state.get("uri") != cfg["uri"]:
            self.state = {}

    @property
    def url(self) -> str:
        """The page of the run on the server, `""` when there is none."""
        return str(self.state.get("url") or "")

    def __enter__(self):
        return self

    def __exit__(self, kind, value, trace) -> None:
        if kind is None:
            self.final({})
        else:
            self.end("KILLED" if issubclass(kind, KeyboardInterrupt) else "FAILED")

    # -- plumbing
    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / f"{STATE}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        os.replace(tmp, self.folder / STATE)

    def _fail(self, e: MlflowError) -> None:
        self.off, self.error = True, e
        hint = ("check the token or user name in `dlnet mlflow set`" if e.kind == "auth"
                else self.later)  # fmt: skip
        print(
            f"warning: MLflow tracking is off for this run: {e} ({hint})",
            file=sys.stderr,
            flush=True,
        )

    def _run(self) -> str:
        """The id of the run, created on first use, with the parameters of config.yaml."""
        if not self.state.get("run_id"):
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
            exp = experiment_id(self.cfg, self.cfg["experiment"])
            info = create_run(self.cfg, exp, tags["dlnet.trial_id"], tags)
            run = info["run_id"]
            self.state = {"uri": self.cfg["uri"], "experiment_id": exp, "run_id": run, "last_step": 0,
                          "url": run_url(self.cfg["uri"], exp, run), "finished": False,
                          "artifacts": artifact_place({**info, "experiment_id": exp})}  # fmt: skip
            self._save()  # before anything else can fail: `sync` and a resumed run go on in this run
        if not self.state.get("params"):
            self._params(self.state["run_id"])
            self.state["params"] = True
            self._save()
        return self.state["run_id"]

    def _params(self, run: str) -> None:
        params = config_params(self.package / "config.yaml")
        if not params:
            return
        try:
            log_batch(self.cfg, run, params=[{"key": k, "value": v} for k, v in params.items()])
        except MlflowError as e:
            if e.kind != "server":
                raise
            print(f"warning: MLflow did not take the parameters of this run: {e}", file=sys.stderr, flush=True)  # fmt: skip

    # -- what core.py calls
    @_guarded
    def row(self, row: dict) -> None:
        """One line of metrics.jsonl: an epoch row, or the closing row ({"final": true, ...})."""
        if row.get("final"):
            return self.final(row)
        step = int(row.get("epoch") or 0)
        if step <= self.state.get("last_step", 0):
            return
        run = self._run()
        metrics = metric_list("", {k: v for k, v in row.items() if k != "epoch"}, step)
        log_batch(self.cfg, run, metrics=metrics)
        self.state.update(last_step=step, finished=False)  # a run closed as KILLED may be resumed
        self._save()

    @_guarded
    def final(self, row: dict) -> None:
        """The closing row: val_* and test_* scores, the files, and the run is set to FINISHED."""
        if self.state.get("finished") and self.state.get("status", "FINISHED") == "FINISHED":
            return
        run = self._run()
        step = self.state.get("last_step", 0)
        metrics = metric_list("val", row.get("val"), step) + metric_list(
            "test", row.get("test"), step
        )
        metrics += metric_list("", {"params": row.get("params")}, step)
        log_batch(self.cfg, run, metrics=metrics)
        self._send_files()
        self._close("FINISHED")

    def _place(self) -> str:
        """`artifact_place` of this run; a state file of DLNet before 2.19 does not have it."""
        ids = {k: self.state.get(k) for k in ("experiment_id", "run_id")}
        return str(self.state.get("artifacts", artifact_place(ids)))

    def _send_files(self) -> None:
        """Upload the files of the run. A server that does not take them still gets the end of it."""
        place = self._place()
        try:
            if not place:
                raise MlflowError("server", "the server keeps the files of its runs in a folder that only "
                                  "its own machine can write; started with `--serve-artifacts` and without "
                                  "`--default-artifact-root`, new experiments take them")  # fmt: skip
            for path, name in self.files():
                upload(self.cfg, place, path, name)
        except MlflowError as e:
            if e.kind != "server":
                raise
            print(f"warning: MLflow has the numbers of this run, not its files: {e}", file=sys.stderr, flush=True)  # fmt: skip

    @_guarded
    def scores(self, scores: dict) -> None:
        """Metrics for a run that exists already, also after it was closed."""
        if self.state.get("run_id"):
            step = self.state.get("last_step", 0)
            log_batch(self.cfg, self.state["run_id"], metrics=metric_list("", scores, step))

    @_guarded
    def end(self, status: str) -> None:
        """Close a run whose training never wrote a closing row (FAILED or KILLED)."""
        if self.state.get("run_id") and not self.state.get("finished"):
            self._close(status)

    def _close(self, status: str) -> None:
        finish_run(self.cfg, self.state["run_id"], status)
        self.state.update(finished=True, status=status)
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

    @_guarded
    def model(self) -> None:
        """Upload the weights (model.pt) when DLNET_MLFLOW_MODEL=1; core.save_artifacts calls it."""
        weights = self.package / "model.pt"
        if os.environ.get("DLNET_MLFLOW_MODEL") == "1" and self.state.get("run_id") \
                and self._place() and weights.is_file():  # fmt: skip
            upload(self.cfg, self._place(), weights)
