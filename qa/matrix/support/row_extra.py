"""The operations and failures added in v2.10.0 for `row.py` (example, toolbox, plot, vendor, project,
git, worktree, ide, mlflow; no gh, git conflict, hand edit, no IDE, no jupyter, low memory).

`OPS` says which command / MCP tool an operation uses. `prepare(ctx)` injects the failure BEFORE any
server starts (environment, PATH, repository state); `run(ctx, call, cli, Res)` performs the operation
through the entry point of the cell and returns a `Res`. The helpers at the top are the pure parts the
unit tests check (tests/test_qa_journey.py).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import lib


class Skip(Exception):
    """A precondition of the target is missing (reported `ROW SKIP`, exit 77)."""


EXAMPLE = "tabular/sample_classification"
HOLDER = "port_holder.py"

OPS = {
    "example-open": {"command": "example", "tool": "dlnet_example"},
    "example-check": {"command": "example", "tool": "dlnet_example"},
    "example-run": {"command": "example", "tool": "dlnet_example"},
    "toolbox-doc": {"command": "toolbox", "tool": "dlnet_toolbox"},
    "plot": {"command": "plot", "tool": None},
    "vendor-add": {"command": "vendor", "tool": None},
    "vendor-check": {"command": "vendor", "tool": None},
    "project-new": {"command": "project", "tool": None},
    "project-check": {"command": "project", "tool": None},
    "git-commit": {"command": "git", "tool": None},
    "worktree-add": {"command": "worktree", "tool": None},
    "ide-start": {"command": "ide", "tool": None},
    "mlflow-set": {"command": "mlflow", "tool": None},
    "mlflow-status": {"command": "mlflow", "tool": "dlnet_mlflow"},
}


# ------------------------------------------------------------------ pure helpers


def path_without(names: list[str], dest: Path, path: str | None = None) -> str:
    """A directory of symlinks to every program on PATH except `names`: a PATH where they are missing."""
    dest.mkdir(parents=True, exist_ok=True)
    for d in (path if path is not None else os.environ.get("PATH", "")).split(os.pathsep):
        base = Path(d)
        if not d or not base.is_dir():
            continue
        for p in base.iterdir():
            if p.name in names or (dest / p.name).exists() or not os.access(p, os.X_OK):
                continue
            try:
                (dest / p.name).symlink_to(p)
            except OSError:  # pragma: no cover - a racing duplicate
                continue
    return str(dest)


def fake_gh(dest: Path, signed_in: bool) -> str:
    """A `gh` that is installed but (not) signed in: `auth status` answers 1 with the usual words."""
    dest.mkdir(parents=True, exist_ok=True)
    gh = dest / "gh"
    if signed_in:  # pragma: no cover - the rows only need the signed-out one
        gh.write_text("#!/bin/sh\necho 'Logged in to github.com account qa'\nexit 0\n")
    else:
        gh.write_text(
            "#!/bin/sh\necho 'You are not logged into any GitHub hosts. To log in, run: gh auth login' >&2\nexit 1\n"
        )
    gh.chmod(0o755)
    return str(dest)


def make_conflict(repo: Path) -> None:
    """A git repository in the middle of a merge with a conflict in notes.txt (status `UU`)."""
    repo.mkdir(parents=True, exist_ok=True)

    def git(*a, check=True):
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=qa", "-c", "user.email=qa@example.invalid", *a],
            capture_output=True, text=True, check=check,
        )  # fmt: skip

    git("init", "-q", "-b", "main")
    (repo / "notes.txt").write_text("base\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    git("checkout", "-q", "-b", "other")
    (repo / "notes.txt").write_text("other\n")
    git("commit", "-q", "-am", "other")
    git("checkout", "-q", "main")
    (repo / "notes.txt").write_text("main\n")
    git("commit", "-q", "-am", "main")
    git("merge", "other", check=False)


def shadow_missing(dest: Path, modules: list[str]) -> str:
    """A directory that makes `import <module>` fail (put first on PYTHONPATH)."""
    dest.mkdir(parents=True, exist_ok=True)
    for m in modules:
        (dest / f"{m}.py").write_text(
            f"raise ModuleNotFoundError({'No module named ' + repr(m)!r})\n"
        )
    return str(dest)


# ------------------------------------------------------------------ failure injection


def prepare(ctx) -> None:
    """Called before the entry point starts; the failure goes into ctx.env / the repository."""
    a, f = ctx.a, ctx.a.failure
    ctx.proj = ctx.base / "proj"
    ctx.holder = None
    if f in ("gh-missing", "ide-missing"):
        hide = ["gh"] if f == "gh-missing" else ["openvscode-server", "code-server"]
        ctx.env["PATH"] = path_without(hide, ctx.base / "nobin") + os.pathsep + "/nonexistent"
    elif f == "gh-not-signed-in":
        ctx.env["PATH"] = (
            fake_gh(ctx.base / "ghbin", signed_in=False) + os.pathsep + ctx.env["PATH"]
        )
    elif f == "jupyter-missing":
        shadow = shadow_missing(
            ctx.base / "shadow", ["nbclient", "nbformat", "jupytext", "ipykernel"]
        )
        ctx.env["PYTHONPATH"] = shadow + os.pathsep + ctx.env.get("PYTHONPATH", "")
    elif f == "low-memory":
        ctx.limit_mem = True
    if a.operation in ("example-check", "example-run") and a.entry in ("cli", "ui"):
        # `example open` refuses a destination inside the workspace; the MCP entry copies it in (see run())
        r = lib.sh([lib.DLNET, "example", "open", EXAMPLE, "--to", str(ctx.base / "opened"), "--name", "ex1"],
                   env=ctx.env, cwd=ctx.cwd, timeout=120)  # fmt: skip
        if r[0] != 0:
            raise RuntimeError(f"could not open the example to check: {r[1][-300:]}")
        if a.operation == "example-run" and f == "jupyter-missing":
            (ctx.base / "opened" / "example.py").unlink(missing_ok=True)
            (ctx.base / "opened" / "example.ipynb").write_text(
                '{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}\n'
            )
    if a.operation in ("vendor-add", "vendor-check"):
        ctx.proj.mkdir(parents=True, exist_ok=True)
    if a.operation == "vendor-check":
        rc, out = lib.sh([lib.DLNET, "vendor", "add", "hsi.pca", "--project", str(ctx.proj)],
                         env=ctx.env, cwd=ctx.cwd, timeout=120)  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"could not vendor before the check: {out[-300:]}")
        if f == "vendor-hand-edited":
            files = sorted((ctx.proj / "lib").rglob("*.py"))
            target = next((p for p in files if p.name != "__init__.py"), files[0])
            target.write_text(target.read_text() + "\n# hand edited by the QA row\n")
    if a.operation in ("git-commit", "worktree-add"):
        if f == "git-conflict":
            make_conflict(ctx.proj)
        else:
            ctx.proj.mkdir(parents=True, exist_ok=True)
            for cmd in (["init", "-q", "-b", "main"],):
                subprocess.run(["git", "-C", str(ctx.proj), *cmd], check=True, capture_output=True)
            (ctx.proj / "a.txt").write_text("one\n")
            subprocess.run(["git", "-C", str(ctx.proj), "-c", "user.name=qa", "-c", "user.email=qa@example.invalid",
                            "commit", "-q", "--allow-empty", "-m", "init"], check=True, capture_output=True)  # fmt: skip
            (ctx.proj / "b.txt").write_text("two\n")
    if a.operation == "project-check":
        rc, out = lib.sh([lib.DLNET, "project", "new", "qa-proj", "--dest", str(ctx.base), "--git"],
                         env=ctx.env, cwd=ctx.cwd, timeout=120)  # fmt: skip
        if rc != 0:
            raise RuntimeError(f"could not create the project to check: {out[-300:]}")
        ctx.proj = ctx.base / "qa-proj"
    if f == "port-busy" and a.operation == "ide-start":
        import socket

        ctx.busy = socket.socket()
        ctx.busy.bind(("127.0.0.1", 0))
        ctx.busy.listen(1)
        ctx.busy_port = ctx.busy.getsockname()[1]
        stub = (
            ctx.base / "idebin"
        )  # a code-server that only sleeps: the busy port must be refused before it matters
        stub.mkdir(exist_ok=True)
        (stub / "code-server").write_text("#!/bin/sh\nexec sleep 30\n")
        (stub / "code-server").chmod(0o755)
        ctx.env["PATH"] = str(stub) + os.pathsep + ctx.env["PATH"]
    if a.operation.startswith("mlflow"):
        ctx.mlflow = subprocess.Popen(
            lib.script_argv(Path(__file__).with_name("fake_mlflow.py"), "--port", lib.free_port()),
            stdout=subprocess.PIPE, text=True, start_new_session=True,
        )  # fmt: skip
        ctx.mlflow_url = f"http://127.0.0.1:{ctx.mlflow.stdout.readline().split()[1]}"
        if a.operation == "mlflow-status":
            rc, out = lib.sh([lib.DLNET, "mlflow", "set", "--uri", ctx.mlflow_url, "--experiment", "qa",
                              "--workspace", str(ctx.ws)], env=ctx.env, cwd=ctx.cwd, timeout=60)  # fmt: skip
            if rc != 0:
                raise RuntimeError(f"could not set MLflow before the status: {out[-300:]}")


def cleanup(ctx) -> None:
    for name in ("mlflow",):
        proc = getattr(ctx, name, None)
        if proc is not None:
            lib.stop(proc)
    busy = getattr(ctx, "busy", None)
    if busy is not None:
        busy.close()
    lib.sh(
        [lib.DLNET, "ide", "stop", "--folder", str(ctx.ws)], env=ctx.env, cwd=ctx.cwd, timeout=30
    )


# ------------------------------------------------------------------ the operations


def _command(ctx, call, cli, Res, command: str, values: dict):
    """Run `dlnet <command> <values>` as the entry does: the CLI itself, or the dashboard's /api/command."""
    from dlnet import cli_schema

    if ctx.a.entry == "cli":
        argv = cli_schema.argv(command, values)
        return cli(ctx, [lib.DLNET, *argv], 300)
    return call.command(command, values)


def run(ctx, call, cli, Res):
    a = ctx.a
    op = a.operation
    entry = a.entry
    if op == "example-open":
        dest = ctx.base / "opened"
        if entry.startswith("mcp"):
            return call("dlnet_example", {"action": "copy", "example": EXAMPLE, "slug": "my/ex1"})
        vals = {"action": "open", "target": EXAMPLE, "dest": str(dest), "name": "ex1"}
        if a.failure in ("gh-missing", "gh-not-signed-in"):
            vals["github"] = "create"
        return _command(ctx, call, cli, Res, "example", vals)
    if op in ("example-check", "example-run"):  # the opened example is the folder itself (`--to`)
        act = "check" if op == "example-check" else "run"
        if entry.startswith("mcp"):
            cp = call("dlnet_example", {"action": "copy", "example": EXAMPLE, "slug": "my/ex1"})
            if not cp.ok:
                return Res(
                    False, "could not copy the example into the workspace: " + cp.text[-300:], cp.rc
                )
            path = "my/ex1"
            if a.operation == "example-run" and a.failure == "jupyter-missing":
                # a notebook of the row's own: the server runs changed code only from a folder that a
                # client cannot write (BUG-233), so the owner of the workspace puts it into runs/
                path = "runs/ex1"
                (ctx.ws / path).mkdir(parents=True)
                (ctx.ws / path / "example.ipynb").write_text(
                    '{"cells":[],"metadata":{},"nbformat":4,"nbformat_minor":5}\n'
                )
            r = call("dlnet_example", {"action": act, "path": path, "timeout": 240})
            r = _wait_job(call, r) if act == "run" and r.ok else r
            return _skip_without_notebook_extra(ctx, r)
        vals = {"action": act, "target": str(ctx.base / "opened")}
        if act == "run":
            vals.update({"timeout": 240, "out": str(ctx.base / "ex1-run.ipynb")})
        r = _command(ctx, call, cli, Res, "example", vals)
        return _skip_without_notebook_extra(ctx, r)
    if op == "toolbox-doc":
        if entry.startswith("mcp"):
            return call("dlnet_toolbox", {"action": "describe", "name": "hsi.pca"})
        return _command(ctx, call, cli, Res, "toolbox", {"action": "doc", "target": "hsi.pca"})
    if op == "plot":
        r = _command(ctx, call, cli, Res, "plot", {"action": "list"})
        if r.ok and "[" not in r.text and "plot" not in r.text.lower() and len(r.text.strip()) < 3:
            return Res(False, "plot list printed nothing", r.rc)
        return r
    if op in ("vendor-add", "vendor-check"):
        vals = (
            {"action": "add", "names": ["hsi.pca"]} if op == "vendor-add" else {"action": "check"}
        )
        r = _command(ctx, call, cli, Res, "vendor", {**vals, "project": str(ctx.proj)})
        if op == "vendor-add" and r.ok and not (ctx.proj / "lib").is_dir():
            return Res(False, "vendor add succeeded but wrote no lib/", r.rc)
        return r
    if op == "project-new":
        vals = {"action": "new", "target": "qa-proj", "dest": str(ctx.base), "git": True}
        if a.failure in ("gh-missing", "gh-not-signed-in"):
            vals.update({"github": "create", "visibility": "private"})
        return _command(ctx, call, cli, Res, "project", vals)
    if op == "project-check":
        return _command(ctx, call, cli, Res, "project", {"action": "check", "repo": str(ctx.proj)})
    if op == "git-commit":
        return _command(ctx, call, cli, Res, "git",
                        {"action": "commit", "repo": str(ctx.proj), "message": "qa commit", "all": True})  # fmt: skip
    if op == "worktree-add":
        return _command(ctx, call, cli, Res, "worktree",
                        {"action": "add", "name": "exp1", "repo": str(ctx.proj), "branch": "exp1"})  # fmt: skip
    if op == "ide-start":
        return _ide(ctx, call, cli, Res)
    if op == "mlflow-set":
        r = _command(ctx, call, cli, Res, "mlflow",
                     {"action": "set", "uri": ctx.mlflow_url, "experiment": "qa", "workspace": str(ctx.ws)})  # fmt: skip
        if not r.ok:
            return r
        st = lib.sh([lib.DLNET, "mlflow", "status", "--json", "--workspace", str(ctx.ws)], env=ctx.env, cwd=ctx.cwd, timeout=60)  # fmt: skip
        body = lib.json_in(st[1]) or {}
        if not (body.get("uri") == ctx.mlflow_url and body.get("reachable") is True):
            return Res(
                False,
                f"mlflow set did not stick or the server is not reached: {st[1][-300:]}",
                st[0],
            )
        return r
    if op == "mlflow-status":
        if entry.startswith("mcp"):
            r = call("dlnet_mlflow", {"action": "status"})
        else:
            r = _command(
                ctx,
                call,
                cli,
                Res,
                "mlflow",
                {"action": "status", "workspace": str(ctx.ws), "json": True},
            )
        if r.ok and ctx.mlflow_url not in r.text:
            return Res(
                False, f"status does not name the server {ctx.mlflow_url}: {r.text[-300:]}", r.rc
            )
        return r
    raise AssertionError(
        f"no form for {op}"
    )  # pragma: no cover - OPS and run() are tested together


def _skip_without_notebook_extra(ctx, r):
    """A target without nbclient cannot run an example: that is a missing precondition, not a failure,
    unless the row itself removes jupyter (then the clear message is exactly what it expects)."""
    if not r.ok and "E-NOTEBOOK-EXTRA" in r.text and ctx.a.failure != "jupyter-missing":
        raise Skip("the notebook extras (nbclient, nbformat) are not installed in the target")
    return r


def _wait_job(call, r):
    """A tool that returned a running job: poll dlnet_job until it ends (the same rule as row.job_result)."""
    import time

    body = lib.json_in(r.text) or {}
    jid = body.get("job_id")
    if not jid:
        return r
    end = time.time() + 300
    while time.time() < end:
        got = call("dlnet_job", {"job_id": jid, "wait": 5, "log_lines": 30})
        b = lib.json_in(got.text) or {}
        if b.get("status") in ("succeeded", "done", "failed", "error", "cancelled", "interrupted"):
            ok = b.get("status") in ("succeeded", "done") and b.get("ok") is not False
            return type(r)(ok, got.text, None, b)
    return type(r)(False, "[timeout] the job did not finish\n" + r.text, 124)


def _ide(ctx, call, cli, Res):
    port = getattr(ctx, "busy_port", 0)
    if not ctx.a.failure == "ide-missing" and not any(
        shutil.which(n, path=ctx.env["PATH"]) for n in ("openvscode-server", "code-server")
    ):
        raise Skip("no openvscode-server / code-server in the target: nothing to start")
    vals = {"action": "start", "folder": str(ctx.ws), "port": port, "json": True}
    # a busy port is refused with a one-line message (BUG-020: `ide start` does not name the holder like ui / serve do)
    r = _command(ctx, call, cli, Res, "ide", vals)
    if ctx.a.failure != "port-busy":
        return r
    # port-busy is judged like the ui / serve rows: the start on the held port must be refused, readably
    if r.ok:
        return Res(
            False, "ide start succeeded on a port another program holds: " + r.text[-300:], r.rc
        )
    if lib.TRACE in r.text or not r.text.strip():
        return Res(
            False, "the busy port was refused without a readable message: " + r.text[-300:], r.rc
        )
    if "in use by" not in r.text:
        return Res(
            False,
            "the refusal does not name the holder of the port (BUG-020): " + r.text[-300:],
            r.rc,
        )
    return Res(True, "refused: " + r.text.strip()[-300:], 0)


def judge_extra(ctx, res) -> str | None:
    """Extra checks a failure needs on top of `row.verdict` (None: nothing more to say)."""
    f = ctx.a.failure
    low = res.text.lower()
    if f in ("gh-missing", "gh-not-signed-in") and not res.ok:
        word = "not installed" if f == "gh-missing" else "log"
        if "gh" not in low or word not in low:
            return f"the refusal does not say what is wrong with gh ({word!r}): {res.text[-300:]}"
    if f == "git-conflict" and ctx.a.operation == "git-commit":
        if res.ok:
            return "git commit exited 0 in an unresolved merge (BUG-019): it must be refused"
        if "notes.txt" not in res.text or "resolve" not in low:
            return f"the refusal does not name the conflicted file and `dlnet git resolve`: {res.text[-300:]}"
    if (
        f == "vendor-hand-edited"
        and not res.ok
        and "hand" not in low
        and "edit" not in low
        and "modified" not in low
    ):
        return f"vendor check failed but does not say a file was edited: {res.text[-300:]}"
    if f == "ide-missing" and not res.ok and "code-server" not in low:
        return f"ide start without a server does not name code-server / openvscode-server: {res.text[-300:]}"
    if f == "jupyter-missing" and not res.ok and "notebook" not in low and "nbclient" not in low:
        return f"example run without jupyter does not say how to install it: {res.text[-300:]}"
    return None


def memory_limit_kb() -> int:
    """`ulimit -v` for the low-memory rows: 3 GiB of address space (torch itself maps about 1.5)."""
    return 3 * 1024 * 1024


def summary() -> str:  # pragma: no cover - debugging aid
    return json.dumps(sorted(OPS))
