"""`dlnet mlflow`: record training runs on your own MLflow server (needs no `mlflow` package).

    dlnet mlflow set http://minipc.lan:5000 [--experiment NAME] [--token T | --username U --password P]
                     [--model | --no-model]      remember the server for this workspace (mode 0600)
    dlnet mlflow status [--json]                  the settings and whether the server answers
    dlnet mlflow off                              stop recording (the settings stay)
    dlnet mlflow sync [TRIAL_ID ...] [--json]     record the trials that were not recorded (or not finished)

The settings live in `<workspace>/mlflow.json`. Every job the workspace starts (trials, sweeps, the
dashboard, `dlnet design`) gets them as MLFLOW_* variables; dlnet/mlflow_log.py does the recording
(inside the training process, with the package's own copy). `sync` replays `trials/<id>/metrics.jsonl`
into MLflow and is safe to repeat: `trials/<id>/mlflow.json` remembers the run and the last epoch.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import mlflow_log
from .cli_util import WORKSPACE_HELP, workspace_default
from .service import ServiceError

FILE = "mlflow.json"
KEYS = ("uri", "experiment", "token", "username", "password")
VARS = {"uri": "MLFLOW_TRACKING_URI", "experiment": "MLFLOW_EXPERIMENT_NAME", "token": "MLFLOW_TRACKING_TOKEN",
        "username": "MLFLOW_TRACKING_USERNAME", "password": "MLFLOW_TRACKING_PASSWORD"}  # fmt: skip
ACTIONS = ("set", "status", "off", "sync")
ERRORS = {"unreachable": "E-MLFLOW-UNREACHABLE", "auth": "E-MLFLOW-AUTH"}
BAD_STATUS = {"failed": "FAILED", "cancelled": "KILLED", "lost": "FAILED"}


# ------------------------------------------------------------------------------ the settings file


def load(root) -> dict:
    try:
        saved = json.loads((Path(root) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def save(root, values: dict) -> None:
    """Write the settings (mode 0600: they may hold a token or a password)."""
    path = Path(root) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{FILE}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(values, indent=1))
    os.replace(tmp, path)


def env(root) -> dict:
    """The variables a job of this workspace gets ({} while MLflow is off or no server is set). The
    environment of this process counts first, and a stored sign-in is left out where it would be mixed
    with that: it belongs to the stored address, and there is one way to sign in at a time."""
    s = load(root)
    if not s.get("enabled") or not s.get("uri"):
        return {}
    given = {k: os.environ.get(VARS[k]) for k in KEYS}
    drop: set[str] = set()
    if given["uri"] and given["uri"].rstrip("/") != str(s["uri"]).rstrip("/"):
        drop |= {"token", "username", "password"}
    if given["token"]:
        drop |= {"username", "password"}
    if given["username"]:
        drop |= {"token", "password"}
    if given["password"]:
        drop |= {"token"}
    out = {VARS[k]: str(s[k]) for k in KEYS if s.get(k) and k not in drop}
    if s.get("model"):
        out["DLNET_MLFLOW_MODEL"] = "1"
    return out


def effective(root) -> dict:
    """The workspace settings, overridden by MLFLOW_* variables set in the environment of this process."""
    given = {
        k: v for k, v in os.environ.items() if k.startswith("MLFLOW_") or k == "DLNET_MLFLOW_MODEL"
    }
    return {**env(root), **given}


def for_project(project) -> dict:
    """The variables a training of a research project gets: `dlnet mlflow set` run in the project
    folder counts first (also when it was switched off there), then the workspace of this process."""
    own = (Path(project) / FILE).is_file()
    return effective(project if own else workspace_default())


def _keep_out_of_git(root) -> None:
    """A workspace that is a git checkout (a project folder) never shows the settings to git: they may
    hold a token, and an untracked file would stop a training that wants a clean tree."""
    from .exp.paths import ensure_excluded
    from .gitops.repo import GitError

    try:
        ensure_excluded(root, FILE)
    except GitError:  # not a repository, or no git here
        pass


def configure(root, values: dict) -> dict:
    """`dlnet mlflow set`: merge the given fields into the settings and switch recording on."""
    s = load(root)
    for k in (*KEYS, "model"):
        if values.get(k) is not None:
            s[k] = values[k]
    if values.get("token"):  # one way to sign in at a time
        s.pop("username", None)
        s.pop("password", None)
    elif values.get("username"):
        s.pop("token", None)
    uri = str(s.get("uri") or "").strip().rstrip("/")
    if not uri.startswith(("http://", "https://")):
        raise ServiceError(
            "the MLflow address must start with http:// or https://, e.g. dlnet mlflow set http://minipc.lan:5000",
            error_id="E-OPTION-VALUE",
        )
    s.update(uri=uri, enabled=True)
    save(root, s)
    _keep_out_of_git(root)
    return s


def public(root) -> dict:
    """What `status` shows: the settings without the secrets."""
    s = load(root)
    cfg = mlflow_log.settings(effective(root))
    auth = None if cfg is None else {"Bearer": "token", "Basic": "password"}.get(
        cfg["headers"].get("Authorization", "").split(" ")[0])  # fmt: skip
    return {"enabled": cfg is not None, "switched_off": bool(s) and not s.get("enabled"),
            "uri": cfg["uri"] if cfg else s.get("uri"), "experiment": cfg["experiment"] if cfg else s.get("experiment"),
            "auth": auth, "model": bool(s.get("model")) or os.environ.get("DLNET_MLFLOW_MODEL") == "1"}  # fmt: skip


def status(root, check: bool = True) -> dict:
    """The settings and, when recording is on, whether the server answers (`reachable`, `error`, `error_id`)."""
    out = {**public(root), "reachable": None, "error": None, "error_id": None}
    cfg = mlflow_log.settings(effective(root))
    if cfg is not None and check:
        try:
            mlflow_log.ping(cfg)
            out["reachable"] = True
        except mlflow_log.MlflowError as e:
            out.update(reachable=False, error=str(e), error_id=ERRORS.get(e.kind))
    return out


def _server(root) -> dict:
    """The connection for `sync`; raises the catalogued error when it is not set, or not usable."""
    cfg = mlflow_log.settings(effective(root))
    if cfg is None:
        raise ServiceError("no MLflow server is set for this workspace", error_id="E-ARGS-INVALID")
    try:
        mlflow_log.ping(cfg)
    except mlflow_log.MlflowError as e:
        if e.kind in ERRORS:
            raise ServiceError(str(e), error_id=ERRORS[e.kind]) from None
        raise ServiceError(str(e), error_id="E-MLFLOW-UNREACHABLE") from None
    return cfg


# ------------------------------------------------------------------------------ sync


def sync_folder(cfg: dict, folder: Path, name: str, bad: str | None = None) -> dict:
    """Record the trial folder: every epoch row not yet recorded, then the closing row (or `bad`, a status
    like FAILED, when training never wrote one). Repeating it records nothing twice."""
    folder = Path(folder)
    package = folder / "package"
    t = mlflow_log.Tracker(folder, cfg, True, package if package.is_dir() else folder,
                           {"dlnet.trial_id": folder.name, "dlnet.package": name})  # fmt: skip
    closed = False
    metrics = folder / "metrics.jsonl"
    for line in metrics.read_text(encoding="utf-8").splitlines() if metrics.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        closed = closed or bool(row.get("final"))
        t.row(row)
    if bad and not closed and t.state.get("run_id"):
        t.end(bad)
    if t.error is not None:
        raise t.error
    return {"trial": folder.name, "run_id": t.state.get("run_id"), "url": t.state.get("url"),
            "last_step": t.state.get("last_step", 0), "finished": bool(t.state.get("finished"))}  # fmt: skip


def sync(root, ids=()) -> dict:
    """`dlnet mlflow sync`: the finished trials of the workspace (or the given ones) into MLflow. A
    trial that the server refuses (its run was deleted there) is in `failed`; the others go on."""
    cfg = _server(root)
    base = Path(root) / "trials"
    unknown = [i for i in ids if not (base / i / "trial.json").exists()]
    if unknown:
        raise ServiceError(
            f"unknown trial {', '.join(unknown)} (see `dlnet trials list`)", error_id="E-NOT-FOUND"
        )
    done: list[dict] = []
    skipped: list[dict] = []
    failed: list[dict] = []
    for d in sorted(base.glob("tr-*")):
        if ids and d.name not in ids:
            continue
        try:
            t = json.loads((d / "trial.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if t.get("status") not in ("succeeded", *BAD_STATUS):
            skipped.append({"trial": d.name, "reason": f"status {t.get('status')}"})
            continue
        if not (d / "metrics.jsonl").exists():
            skipped.append({"trial": d.name, "reason": "no metrics.jsonl"})
            continue
        try:
            done.append(sync_folder(cfg, d, t.get("name") or d.name, BAD_STATUS.get(t["status"])))
        except mlflow_log.MlflowError as e:
            if e.kind in ERRORS:
                raise ServiceError(str(e), error_id=ERRORS[e.kind]) from None
            failed.append({"trial": d.name, "error": str(e)})
    return {"synced": done, "skipped": skipped, "failed": failed, "url": cfg["uri"]}


def sync_quietly(root, folder: Path, name: str, bad: str | None = None) -> str | None:
    """After a Colab run: record the trial it downloaded. Never raises; returns a line to print, or None
    when MLflow is not set."""
    cfg = mlflow_log.settings(effective(root))
    if cfg is None:
        return None
    try:
        r = sync_folder(cfg, folder, name, bad)
    except mlflow_log.MlflowError as e:
        return f"MLflow: not recorded ({e}); `dlnet mlflow sync` records it later"
    return f"MLflow: recorded {r['trial']} as run {r['run_id']}"


# ------------------------------------------------------------------------------ dlnet design


def record_design(out, root=None) -> dict | None:
    """After `dlnet design`: a parent run for the design and one child run per Top-K entry of
    leaderboard.json (its scores, size and recipe). Never raises: a failure is one warning."""
    cfg = mlflow_log.settings(effective(root if root is not None else workspace_default()))
    if cfg is None:
        return None
    out = Path(out)
    try:
        board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
        exp = mlflow_log.experiment_id(cfg, cfg["experiment"])
        sha = mlflow_log.git_sha(out)
        git = {"mlflow.source.git.commit": sha} if sha else {}
        parent = mlflow_log.create_run(cfg, exp, f"design {out.name}", {"dlnet.kind": "design", "dlnet.out": out.name, **git})["run_id"]  # fmt: skip
        mlflow_log.log_batch(
            cfg,
            parent,
            params=[{"key": k, "value": str(board.get(k))[:250]} for k in ("task", "metric")],
        )
        children = []
        for r in board.get("top_k", []):
            tags = {"mlflow.parentRunId": parent, "dlnet.kind": "design-candidate", "dlnet.package": r["name"],
                    "dlnet.out": out.name, **git}  # fmt: skip
            child = mlflow_log.create_run(cfg, exp, r["name"], tags)["run_id"]
            params = {"rank": r.get("rank"), "epochs": r.get("epochs"), "params": r.get("params"),
                      "roles": ",".join(r.get("roles") or [])}  # fmt: skip
            scores = {"val_mean": r.get("val_mean"), "val_std": r.get("val_std")}
            metrics = mlflow_log.metric_list("", scores, 0) + mlflow_log.metric_list(
                "test", r.get("test"), 0
            )
            mlflow_log.log_batch(cfg, child, metrics=metrics,
                                 params=[{"key": k, "value": str(v)} for k, v in params.items() if v not in (None, "")])  # fmt: skip
            mlflow_log.finish_run(cfg, child)
            children.append(child)
        mlflow_log.finish_run(cfg, parent)
    except (mlflow_log.MlflowError, OSError, ValueError, KeyError) as e:
        print(f"warning: the design was not recorded on MLflow: {e}", file=sys.stderr)
        return None
    return {
        "parent": parent,
        "children": children,
        "url": mlflow_log.run_url(cfg["uri"], exp, parent),
    }


# ------------------------------------------------------------------------------ the command


def add_parser(sub):
    p = sub.add_parser("mlflow", help="record training runs on your own MLflow server (set | status | off | sync; "
                       "no mlflow package needed)")  # fmt: skip
    p.add_argument("action", choices=ACTIONS, help="what to do")
    p.add_argument("ids", nargs="*", metavar="ADDRESS_OR_TRIAL",
                   help="set: the server address, e.g. http://minipc.lan:5000; sync: trial ids (default: every finished trial)")  # fmt: skip
    p.add_argument("--workspace", default=workspace_default(), help=WORKSPACE_HELP)
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")
    p.add_argument("--uri", help="set: the server address, the same as writing it after `set`")
    p.add_argument(
        "--experiment",
        help="set: the MLflow experiment runs go to (created when missing; default dlnet)",
    )
    p.add_argument("--token", help="set: bearer token of the server")
    p.add_argument("--username", help="set: user name (basic authentication)")
    p.add_argument("--password", help="set: password (basic authentication)")
    p.add_argument("--model", action=argparse.BooleanOptionalAction, default=None,
                   help="set: also upload the weights (model.pt) of each run (--no-model: do not)")  # fmt: skip
    return p


def text(s: dict) -> str:
    if not s["uri"]:
        return "MLflow: not set (dlnet mlflow set http://host:5000)"
    state = "on" if s["enabled"] else "off (dlnet mlflow set turns it on)"
    lines = [f"MLflow {state}: {s['uri']}, experiment {s['experiment'] or 'dlnet'}"
             + (f", sign-in by {s['auth']}" if s["auth"] else "") + (", weights uploaded" if s["model"] else "")]  # fmt: skip
    if s.get("reachable") is True:
        lines.append("  the server answers")
    elif s.get("reachable") is False:
        lines.append(f"  ! {s['error']}  [{s['error_id'] or 'E-MLFLOW-UNREACHABLE'}]")
    return "\n".join(lines)


def run(args) -> int:
    root = Path(args.workspace).expanduser().resolve()
    act = args.action
    if act == "set":
        given = {*args.ids, *([args.uri] if args.uri else [])}
        if len(given) > 1:
            raise ServiceError(
                f"give one server address, not {len(given)}: {', '.join(sorted(given))}",
                error_id="E-OPTION-VALUE",
            )
        configure(root, {"uri": next(iter(given), None), "experiment": args.experiment, "token": args.token,
                         "username": args.username, "password": args.password, "model": args.model})  # fmt: skip
        out = status(root)
    elif act == "off":
        s = load(root)
        if s:
            save(root, {**s, "enabled": False})
        out = status(root, check=False)
    elif act == "sync":
        out = sync(root, args.ids)
        if args.json:
            print(json.dumps(out, indent=1))
        else:
            for r in out["synced"]:
                print(f"{r['trial']}: run {r['run_id']} at epoch {r['last_step']}"
                      + (", finished" if r["finished"] else "") + f"  {r['url']}")  # fmt: skip
            for r in out["skipped"]:
                print(f"{r['trial']}: skipped ({r['reason']})")
            for r in out["failed"]:
                print(f"{r['trial']}: not recorded ({r['error']})")
            if not (out["synced"] or out["skipped"] or out["failed"]):
                print("nothing to record: no finished trial in this workspace")
        return 1 if out["failed"] else 0
    else:
        out = status(root)
    print(json.dumps(out, indent=1) if args.json else text(out))
    return 1 if out.get("reachable") is False else 0
