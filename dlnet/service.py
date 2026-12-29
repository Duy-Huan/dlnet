"""What the DLNet service does behind its MCP tools: a workspace, background jobs, file access.

Used by both transports (`dlnet mcp --stdio`: dlnet/mcp_stdio.py; `dlnet serve`: HTTP,
dlnet/mcp_http.py; both on the protocol of dlnet/mcp_server.py). Nothing here speaks MCP.

Workspace (one folder, `--workspace`):
    data/    datasets and paper cards (uploaded, written by a tool, or copied in by the user)
    runs/    one folder per `design` run (leaderboard, packages, notebook)
    jobs/    one <id>.json (state) and <id>.log (stdout + stderr) per background job

Every path a tool receives is resolved inside the workspace (`Workspace.path`); with
`sandbox=False` (the stdio server on the user's own machine) absolute paths are accepted too.
Long work (design, train, predict, paper build) runs as a JOB: a subprocess of the same Python
(`python -m dlnet ...` or the package's own `train.py`), at most `max_jobs` at a time, the rest
queued. A tool waits a bounded time for its job and otherwise returns the job id, so a client
with a short tool timeout is never cut off in the middle of a run.
"""

from __future__ import annotations

import codecs
import contextlib
import json
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path

from . import envsetup, gpuenv, jsonsafe

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
TEXT_LIMIT = 200_000  # characters returned by read_file / log tails at most
WRITE_LIMIT = 5_000_000  # bytes a tool call may write (bigger files: HTTP upload)
FILE_LIMIT = 2 * 1024**3  # bytes of one file built from chunks
FINAL = ("succeeded", "failed", "cancelled", "lost")
ARCHIVE_MARK = b"DLNet archive"  # zip comment that marks an archive DLNet wrote, safe to refresh


def _ended(pid: int) -> bool:
    """Whether the process has ended and only its entry is left (a zombie: nobody waited for it). Its
    id still answers signal 0. This lasts for ever where process 1 collects no orphans: a container
    started without an init (`podman run` without `--init`)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:  # no /proc (macOS), or it went away just now
        return False
    return stat.rpartition(")")[2].split()[:1] in (["Z"], ["X"])


def pid_alive(pid) -> bool:
    """Whether a process with this id runs (without touching it)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name != "posix":  # pragma: no cover - Windows (coverage is measured on Linux)
        import ctypes

        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # owned by another user
        pass
    return not _ended(pid)


def process_start(pid) -> str | None:
    """What tells a process from a later one with the same id: the boot it runs in and its start time
    (clock ticks since that boot), or None where /proc cannot say. The wall clock is not used: it can
    be set while the process runs."""
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return f"{boot}:{stat.rpartition(')')[2].split()[19]}"  # field 22 of proc(5)
    except (OSError, IndexError):
        return None


def same_process(pid, start: str | None) -> bool:
    """Whether `pid` is still the process whose `process_start` was `start`. An old record without
    one, or a system that cannot say, gets the benefit of the doubt."""
    return not start or process_start(pid) in (None, start)


def at_terminal() -> bool:
    """Whether a command line was started by a person or an agent in a shell, not as a job of the
    dashboard or the MCP server: `Jobs` gives every job DLNET_JOB, and its child processes inherit it.
    Only then may a package outside `runs/` be trained (`trials.Trials.any_folder`)."""
    return not os.environ.get("DLNET_JOB")


class ServiceError(ValueError):
    """A problem the caller can fix (bad path, unknown job, ...): reported as a tool error.

    `error_id` (dlnet/errors.py) adds the catalogued cause and next step for the MCP text and the
    dashboard response."""

    def __init__(self, message: str = "", error_id: str | None = None):
        from .errors import lookup

        if error_id is not None:
            lookup(error_id)
        super().__init__(message)
        self.error_id = error_id


def attachment(name: str) -> str:
    """A Content-Disposition value that a file name cannot break (quotes, newlines, non-latin-1)."""
    plain = re.sub(r"[^A-Za-z0-9._-]", "_", name) or "download"
    return f"attachment; filename=\"{plain}\"; filename*=UTF-8''{urllib.parse.quote(name)}"


def own_folder(folder: Path) -> Path:
    """Create a folder that only DLNet writes (`jobs/`, `chats/`). A new one ignores itself in git
    (`.gitignore` with `*`, as a virtual environment does): a workspace may be a git project, whose
    `main` must not look changed because of a chat or a job. A folder that exists is left alone."""
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        return folder
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")
    return folder


class Workspace:
    def __init__(self, root, sandbox: bool = True):
        self.root = Path(root).expanduser().resolve()
        self.sandbox = sandbox
        for d in ("data", "runs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        own_folder(self.root / "jobs")

    # folders the service writes itself: a client may not put files there. runs/ holds exported
    # packages whose train.py / predict.py the service executes, so a client able to write there
    # could run its own code as the server user. models/ holds the networks of the user (plain PyTorch
    # files `dlnet benchmark` runs): the user puts them there, a client cannot.
    # `lab`: the Colab limits and the record of promoted weights (BUG-325)
    WRITE_PROTECTED = ("jobs", "runs", "trials", "sweeps", "studies", "benchmarks", "models",
                       "chats", "novelty", "packs", "lab")  # fmt: skip
    # hidden files and folders hold what runs by itself: the torch DLNet imports (`.env`), the hooks of
    # git and of an agent CLI (`.git`, `.claude`), the experiments' registry (`.dlnet`). A client may
    # write only these, and the worktree of an experiment (`.dlnet/worktrees/E012/...`).
    HIDDEN_OPEN = (".agents", ".gitignore", ".gitattributes")
    # files a client may not read: the dashboard state holds the MCP token, a chat's meta.json the
    # native session ids of the agent CLIs ("*" matches one folder name)
    PRIVATE = (
        ("jobs", "dashboard.json"),
        ("jobs", "ide.json"),
        ("jobs", "ide.token"),
        ("mlflow.json",),
        ("chats", "*", "meta.json"),
    )

    def _parts(self, full: Path) -> tuple[str, ...]:
        """The names below the workspace, in lower case: `Packs/` is `packs/` on Windows and macOS."""
        return tuple(p.casefold() for p in full.relative_to(self.root).parts)

    def write_protected(self, full: Path) -> bool:
        if not self.sandbox or full == self.root:
            return False
        parts = self._parts(full)
        if parts[0] in self.WRITE_PROTECTED or self.private(full):
            return (
                True  # a private file is a setting of the person too: where MLflow sends the runs
            )
        for i, p in enumerate(parts):
            in_worktree = (
                p == ".dlnet" and parts[i + 1 : i + 2] == ("worktrees",) and parts[i + 3 :]
            )
            if p.startswith(".") and p not in self.HIDDEN_OPEN and not in_worktree:
                return True
        # the torch builds DLNet imports, when they were put into the workspace under another name
        builds = [d.resolve() for d in (envsetup.env_dir(), gpuenv.env_dir())]
        return any(d == full or d in full.parents for d in builds)

    def _check_writable(self, full: Path) -> None:
        if self.write_protected(full):
            raise ServiceError(
                f"{self.rel(full)} cannot be written by a client: "
                f"{', '.join(d + '/' for d in self.WRITE_PROTECTED)} are written by the service only, mlflow.json is "
                "a setting of the person and hidden folders (.git, .env) hold what runs by itself; put your data in data/",
                error_id="E-PATH-REFUSED",
            )

    def private(self, full: Path) -> bool:
        parts = self._parts(full)
        return self.sandbox and any(
            len(parts) == len(rule) and all(r in ("*", p) for r, p in zip(rule, parts))
            for rule in self.PRIVATE
        )

    def path(self, p, must_exist: bool = False) -> Path:
        """Resolve a path given by a client. Relative paths are relative to the workspace; a path
        that leaves the workspace (.., absolute, symlink) is refused in sandbox mode."""
        if not isinstance(p, str) or not p.strip() or "\x00" in p:
            raise ServiceError("a path must be a non-empty string", error_id="E-PATH-REFUSED")
        raw = Path(p).expanduser()
        full = (raw if raw.is_absolute() else self.root / raw).resolve()
        if self.sandbox and full != self.root and self.root not in full.parents:
            raise ServiceError(
                f"path {p!r} is outside the workspace; use a path relative to it (see dlnet_files)",
                error_id="E-PATH-REFUSED",
            )
        if must_exist and not full.exists():
            raise ServiceError(
                f"no such file or folder: {self.rel(full)} (see dlnet_files)",
                error_id="E-PATH-REFUSED",
            )
        return full

    def rel(self, full: Path) -> str:
        full = Path(full)
        try:
            return full.resolve().relative_to(self.root).as_posix() or "."
        except ValueError:
            return str(full)

    def run_dir(self, name: str | None, prefix: str = "run") -> Path:
        """Folder of a NEW run under runs/ (a name is made up when none is given). The name is
        reserved (runs/.<name>.lock, created atomically) until the job that owns it ends or
        `release_run` is called, so two queued runs of one name cannot both pass."""
        if not name:
            name = f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"
        if not NAME.match(name):
            raise ServiceError(
                "a run name is 1-100 characters of letters, digits, '.', '_' and '-'",
                error_id="E-PATH-REFUSED",
            )
        out = self.root / "runs" / name
        if out.exists() and any(out.iterdir()):
            raise ServiceError(
                f"run {name!r} already exists; choose another name", error_id="E-EXISTS"
            )
        lock = self._run_lock(out)
        lock.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    text, _, start = lock.read_text(encoding="utf-8").strip().partition(" ")
                    owner = int(text or 0)
                except (OSError, ValueError):
                    owner, start = 0, ""
                if pid_alive(owner) and same_process(owner, start):
                    raise ServiceError(
                        f"run {name!r} is reserved by a queued or running job; choose another name",
                        error_id="E-JOB-BUSY",
                    ) from None
                lock.unlink(missing_ok=True)  # left by a process that is gone
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()} {process_start(os.getpid()) or ''}")
            return out
        raise ServiceError(
            f"run {name!r} is reserved; choose another name", error_id="E-PATH-REFUSED"
        )  # pragma: no cover - a race

    @staticmethod
    def _run_lock(out: Path) -> Path:
        return out.parent / f".{out.name}.lock"

    def release_run(self, out) -> None:
        """Give the reserved name of a run folder back (the job ended or never started)."""
        if out:
            self._run_lock(Path(out)).unlink(missing_ok=True)

    # ---------------------------------------------------------------- files

    def listing(self, folder: str = ".", depth: int = 2, limit: int = 300) -> dict:
        base = self.path(folder, must_exist=True)
        if base.is_file():
            st = base.stat()
            return {
                "folder": self.rel(base.parent),
                "entries": [self._entry(base, st)],
                "truncated": False,
            }
        entries, truncated = [], False
        for cur, dirs, files in os.walk(base):
            cur = Path(cur)
            level = len(cur.relative_to(base).parts)
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
            if level >= max(depth, 1):
                for d in dirs:
                    entries.append({"path": self.rel(cur / d) + "/", "type": "dir"})
                dirs[:] = []
            for f in sorted(files):
                if len(entries) >= limit:
                    truncated = True
                    break
                if self.private(cur / f):
                    continue
                with contextlib.suppress(OSError):
                    entries.append(self._entry(cur / f, (cur / f).stat()))
            if truncated:
                break
        return {"folder": self.rel(base), "entries": entries, "truncated": truncated}

    def _entry(self, p: Path, st) -> dict:
        return {"path": self.rel(p), "type": "file", "bytes": st.st_size,
                "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}  # fmt: skip

    def read_text(self, p: str, offset: int = 0, limit: int = 20_000, tail: bool = False) -> dict:
        """A window of `limit` characters of a text file, read as a stream: a big log or CSV is
        never loaded whole (only its characters are counted)."""
        full = self.path(p, must_exist=True)
        if self.private(full):
            raise ServiceError(
                f"{self.rel(full)} is private (it holds the server's token)",
                error_id="E-PATH-REFUSED",
            )
        if not full.is_file():
            raise ServiceError(
                f"{self.rel(full)} is a folder; list it with dlnet_files", error_id="E-PATH-REFUSED"
            )
        limit = max(1, min(int(limit), TEXT_LIMIT))
        offset = max(int(offset), 0)
        size = full.stat().st_size
        with open(full, "rb") as f:
            head = f.read(4096)
            if b"\x00" in head:
                raise ServiceError(
                    f"{self.rel(full)} is a binary file ({size:,} bytes); download it over HTTP (GET /files/<path>)",
                    error_id="E-PATH-REFUSED",
                )
            f.seek(0)
            total, window = 0, ""
            start = None if tail else offset
            dec = codecs.getincrementaldecoder("utf-8")("replace")
            while True:
                raw = f.read(1 << 20)
                text = dec.decode(raw, final=not raw)
                if start is not None and total + len(text) > start and len(window) < limit:
                    window += text[
                        max(start - total, 0) : max(start - total, 0) + limit - len(window)
                    ]
                if tail:
                    window = (window + text)[-limit:]
                total += len(text)
                if not raw:
                    break
        if tail:
            start = total - len(window)
        return {"path": self.rel(full), "chars": total, "offset": start, "text": window,
                "more": start + len(window) < total}  # fmt: skip

    def write(self, p: str, data: bytes, overwrite: bool = False) -> dict:
        full = self.path(p)
        self._check_writable(full)
        if full.exists() and not overwrite:
            raise ServiceError(
                f"{self.rel(full)} exists; pass overwrite=true to replace it", error_id="E-EXISTS"
            )
        if full.is_dir():
            raise ServiceError(f"{self.rel(full)} is a folder", error_id="E-PATH-REFUSED")
        full.parent.mkdir(parents=True, exist_ok=True)
        tmp = full.with_name(full.name + f".part-{secrets.token_hex(3)}")
        tmp.write_bytes(data)
        tmp.replace(full)
        return {"path": self.rel(full), "bytes": len(data)}

    def write_chunk(
        self,
        p: str,
        data: bytes,
        offset: int | None = None,
        append: bool = False,
        overwrite: bool = False,
    ) -> dict:
        """Write one piece of a file that is uploaded in several calls: `offset` 0 starts the file (an
        existing one needs overwrite), any other `offset` (or append=true) must equal the bytes already
        there, so a lost or repeated piece is an error and never a corrupt file."""
        full = self.path(p)
        self._check_writable(full)
        if full.is_dir():
            raise ServiceError(f"{self.rel(full)} is a folder", error_id="E-PATH-REFUSED")
        have = full.stat().st_size if full.exists() else 0
        if offset is not None and offset < 0:
            raise ServiceError("offset must be 0 or more", error_id="E-ARGS-INVALID")
        offset = have if append else (offset or 0)
        if offset == 0:
            if full.exists() and not overwrite:
                raise ServiceError(
                    f"{self.rel(full)} exists; pass overwrite=true to replace it",
                    error_id="E-EXISTS",
                )
        elif offset != have:
            raise ServiceError(f"{self.rel(full)} has {have:,} bytes: the next piece starts at offset {have} "
                               f"(got {offset}); upload the pieces in order", error_id="E-ARGS-INVALID")  # fmt: skip
        if offset + len(data) > FILE_LIMIT:
            raise ServiceError(
                f"a file may not be larger than {FILE_LIMIT:,} bytes", error_id="E-LIMIT"
            )
        full.parent.mkdir(parents=True, exist_ok=True)
        with open(full, "wb" if offset == 0 else "ab") as f:
            f.write(data)
        return {"path": self.rel(full), "bytes": len(data), "size": offset + len(data),
                "next_offset": offset + len(data)}  # fmt: skip

    def _readable(self, f: Path) -> bool:
        real = f.resolve()
        return not self.sandbox or (self.root in real.parents and not self.private(real))

    def archive(self, p: str) -> dict:
        """Zip a folder of the workspace (a run, a package) next to it, for one download. What a
        client may not read (a private file, a link that leaves the workspace) is left out."""
        src = self.path(p, must_exist=True)
        if not src.is_dir():
            raise ServiceError(
                f"{self.rel(src)} is a file: download it directly", error_id="E-PATH-REFUSED"
            )
        if src == self.root:
            raise ServiceError(
                "refusing to zip the whole workspace; name a run or a package",
                error_id="E-PATH-REFUSED",
            )
        out = src.with_name(src.name + ".zip")
        # a previous DLNet archive may be refreshed, but any other file of that name is the client's
        # own (a download, or a real zip) and must never be clobbered. DLNet tags its archives with a
        # zip comment; a file without it (including an archive from <=2.19.1) is refused (BUG-278).
        if out.exists():
            mark = b""
            if out.is_file() and zipfile.is_zipfile(out):
                with zipfile.ZipFile(out) as z:
                    mark = z.comment
            if mark != ARCHIVE_MARK:
                raise ServiceError(
                    f"{self.rel(out)} already exists and was not written by DLNet; "
                    "move or remove it first",
                    error_id="E-EXISTS",
                )
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.comment = ARCHIVE_MARK
            for f in sorted(src.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and self._readable(f):
                    z.write(f, f.relative_to(src.parent).as_posix())
        return {"path": self.rel(out), "bytes": out.stat().st_size}


# --------------------------------------------------------------------------- jobs


class Job:
    FIELDS = ("id", "kind", "title", "status", "argv", "cwd", "out", "created", "started", "finished",
              "returncode", "error", "extra", "owner", "owner_start", "pid")  # fmt: skip

    def __init__(self, **kw):
        self.id = kw.get("id") or f"job-{time.strftime('%m%d%H%M%S')}-{secrets.token_hex(3)}"
        self.kind, self.title = kw["kind"], kw.get("title", kw["kind"])
        self.status = kw.get("status", "queued")
        self.argv, self.cwd, self.out = list(kw.get("argv", [])), kw.get("cwd"), kw.get("out")
        self.created = kw.get("created", time.time())
        self.started, self.finished = kw.get("started"), kw.get("finished")
        self.returncode, self.error = kw.get("returncode"), kw.get("error")
        self.extra = kw.get("extra") or {}
        self.owner = kw.get("owner", os.getpid())  # the server process that runs the job
        self.owner_start = kw.get("owner_start") if "owner" in kw else process_start(self.owner)
        self.pid = kw.get("pid")  # the job's own process while it runs
        self.proc: subprocess.Popen | None = None
        self.env: dict = {}
        self.done = threading.Event()
        self.cancel_requested = False
        self.error_note: str | None = None
        if self.status in FINAL:
            self.done.set()

    def state(self) -> dict:
        return {k: getattr(self, k) for k in self.FIELDS}

    def owned(self) -> bool:
        """Whether the server that runs this job is still there (not only its process id in use)."""
        return pid_alive(self.owner) and same_process(self.owner, self.owner_start)


REMOTE_SLOTS = 4


class Jobs:
    """A queue of subprocess jobs with `max_jobs` workers; state survives a restart of the server
    (a job that was running when the server stopped is reported as `lost`). Several servers may
    share one workspace (`dlnet ui` and the `dlnet serve` it started): a job still owned by
    another live process is left to it, untouched (see `on_disk` for a view of every job)."""

    def __init__(self, ws: Workspace, max_jobs: int = 1, env: dict | None = None):
        self.ws, self.dir = ws, ws.root / "jobs"
        self.env = env
        self.lock = threading.Lock()
        self.jobs: dict[str, Job] = {}
        self.queue: queue.Queue = queue.Queue()
        self.remote_queue: queue.Queue = (
            queue.Queue()
        )  # kind "colab": a driver that waits for a remote machine
        self.max_jobs = max(1, int(max_jobs))
        for f in sorted(self.dir.glob("*.json")):
            with contextlib.suppress(ValueError, KeyError, OSError):
                j = self._load(f, starting=True)
                if j.status in FINAL:  # else it runs in another server
                    self.jobs[j.id] = j
        self.workers = [threading.Thread(target=self._work, args=(self.queue,), daemon=True, name=f"dlnet-job-{i}")
                        for i in range(self.max_jobs)]  # fmt: skip
        # a remote training uses almost no local CPU: it does not take a local slot (the number of Colab
        # sessions is limited by the Colab settings, dlnet/colab.py)
        self.workers += [threading.Thread(target=self._work, args=(self.remote_queue,), daemon=True, name=f"dlnet-remote-{i}")
                         for i in range(REMOTE_SLOTS)]  # fmt: skip
        for w in self.workers:
            w.start()

    def _load(self, f: Path, starting: bool = False) -> Job:
        """The job of a state file. An unfinished one whose server is gone will never be ended by
        anybody: it is `lost` from now on. (`starting`: this server owns no job yet, so one that
        carries its process id belongs to an earlier process with the same id.)"""

        j = Job(**json.loads(f.read_text(encoding="utf-8")))
        earlier = starting and j.owner == os.getpid()
        if j.status in FINAL or (j.owned() and not earlier):
            return j
        j = Job(
            **json.loads(f.read_text(encoding="utf-8"))
        )  # its server may have written the end just before
        if j.status not in FINAL:
            j.status, j.error = "lost", "the server stopped while this job was queued or running"
            if self._stop_orphan(j):
                j.error += "; its process was still running and has been stopped"
            j.finished = j.finished or time.time()
            j.done.set()
            self._save(j)
            self._hand_back(j)
        return j

    def state_of(self, job_id: str) -> dict | None:
        """The state of a job, also of one that runs in another server on this workspace (which may
        have ended after this one started)."""
        j = self.jobs.get(job_id)
        if j is None:
            try:
                j = self._load(self.dir / f"{job_id}.json")
            except (ValueError, KeyError, OSError, TypeError):
                return None
        return j.state()

    @staticmethod
    def _stop_orphan(j: Job) -> bool:
        """The job's own process outlives a server that stopped (it has a session of its own): stop it,
        so the job is not `lost` while it still trains. The process is recognised by its command line
        (a reused process id must not be killed); only where /proc can tell (Linux)."""
        if os.name != "posix" or not pid_alive(j.pid) or not j.argv:
            return False
        try:
            cmd = Path(f"/proc/{j.pid}/cmdline").read_bytes().split(b"\0")
            if [c.decode(errors="replace") for c in cmd if c][: len(j.argv)] != j.argv:
                return False
            os.killpg(os.getpgid(j.pid), signal.SIGTERM)
        except (OSError, ProcessLookupError):
            return False
        return True

    def log_path(self, j: Job) -> Path:
        return self.dir / f"{j.id}.log"

    def _save(self, j: Job) -> None:
        tmp = self.dir / f"{j.id}.json.tmp"
        tmp.write_text(jsonsafe.dumps(j.state(), indent=1), encoding="utf-8")
        tmp.replace(self.dir / f"{j.id}.json")

    def submit(self, kind: str, argv: list[str], cwd: Path | None = None, out: Path | None = None,
               title: str | None = None, extra: dict | None = None, env: dict | None = None) -> Job:  # fmt: skip
        j = Job(kind=kind, argv=[str(a) for a in argv], cwd=str(cwd or self.ws.root),
                out=self.ws.rel(out) if out else None, title=title or kind, extra=extra)  # fmt: skip
        j.env = {
            str(k): str(v) for k, v in (env or {}).items()
        }  # environment of this job only (not saved)
        with self.lock:
            self.jobs[j.id] = j
            self._save(j)
        (self.remote_queue if kind == "colab" else self.queue).put(j.id)
        return j

    def _work(self, q: queue.Queue) -> None:
        while True:
            try:
                j = self.jobs[q.get()]
                self._run_one(j)
            except Exception:  # pragma: no cover  # noqa: BLE001, S112 - a worker thread must never die
                continue

    def _run_one(self, j: Job) -> None:
        with self.lock:
            if j.cancel_requested or j.status != "queued":
                return
            j.status, j.started = "running", time.time()
            with contextlib.suppress(Exception):  # a state file that cannot be written is not fatal
                self._save(j)
        code, err = None, None
        try:
            try:
                log = open(self.log_path(j), "ab")  # noqa: SIM115 - closed by `with log` below
                from . import mlflow_cli  # here: mlflow_cli itself imports this module

                env = {
                    **mlflow_cli.env(
                        self.ws.root
                    ),  # the MLflow server of this workspace (dlnet mlflow set)
                    **os.environ,
                    **envsetup.child_env(),
                    **(self.env or {}),
                    **j.env,
                    "PYTHONUNBUFFERED": "1",
                    "DLNET_JOB": j.id,  # see at_terminal
                }
                kw = {"start_new_session": True} if os.name == "posix" else {
                    "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}  # fmt: skip
                with log:
                    j.proc = subprocess.Popen(j.argv, cwd=j.cwd, stdout=log, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, env=env, **kw)  # fmt: skip
            except Exception as e:  # noqa: BLE001 - safety net
                err = f"could not start the job: {e}"
            if j.proc is not None and err is None:
                try:
                    with self.lock:
                        j.pid = j.proc.pid
                        self._save(j)
                except Exception as e:  # noqa: BLE001 - the child runs
                    j.error_note = f"could not save the job state: {e}"
                if j.cancel_requested:  # cancelled between the status change and the start
                    self._kill(j)
                code = j.proc.wait()
        except Exception as e:  # pragma: no cover  # noqa: BLE001 - last resort
            err = err or f"the job worker failed: {type(e).__name__}: {e}"
        finally:
            with self.lock:
                j.returncode, j.finished = code, time.time()
                j.status = (
                    "cancelled" if j.cancel_requested else "succeeded" if code == 0 else "failed"
                )
                j.error = err or (
                    None if code == 0 or j.cancel_requested else f"exit code {code}; see the log"
                )
                if err is None and j.error is None and j.error_note:
                    j.error = j.error_note  # finished fine, but say that its state was not saved
                try:
                    self._save(j)
                except Exception as e:  # noqa: BLE001 - safety net
                    j.error = j.error or f"could not save the job state: {e}"
                self._release(j)
                j.done.set()

    def _release(self, j: Job) -> None:
        """A finished job gives its reserved run name back (its output, if any, now blocks the name)."""
        if j.out:
            with contextlib.suppress(ServiceError, OSError):
                self.ws.release_run(self.ws.path(j.out))
        self._hand_back(j)

    def _hand_back(self, j: Job) -> None:
        """A sandboxed example ran in a copy no client can reach (`dlnet_example` run): move what it
        made into the folder of the example, and remove the copy however the job ended. The files
        the copy started with stay out: the client may have edited its own meanwhile."""
        extra = j.extra or {}
        if not extra.get("example_src"):
            return
        src, left = Path(extra["example_src"]), []
        try:
            dst = self.ws.path(extra["example_dst"], must_exist=True)
            for f in sorted(p for p in src.rglob("*") if p.is_file()):
                rel = f.relative_to(src)
                if rel.as_posix() in extra["example_inputs"]:
                    continue
                try:
                    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst / rel)
                except OSError:
                    left.append(rel.as_posix())
        except ServiceError as e:  # the folder was deleted while the job ran
            left.append(str(e))
        shutil.rmtree(src, ignore_errors=True)
        if left:
            note = f"results that could not be put into the example folder: {'; '.join(left)}"
            j.error = f"{j.error}; {note}" if j.error else note
            with contextlib.suppress(OSError):
                self._save(j)

    @staticmethod
    def _kill(j: Job) -> None:
        p = j.proc
        if p is None or p.poll() is not None:
            return
        with contextlib.suppress(OSError, ProcessLookupError):
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGTERM)
            else:  # pragma: no cover - Windows (coverage is measured on Linux)
                p.terminate()

    def get(self, job_id: str) -> Job:
        j = self.jobs.get(job_id)
        if j is None:
            raise ServiceError(f"unknown job {job_id!r} (see dlnet_jobs)", error_id="E-NOT-FOUND")
        return j

    def cancel(self, job_id: str) -> Job:
        j = self.get(job_id)
        with self.lock:
            if j.status in FINAL:
                return j
            j.cancel_requested = True
            if j.status == "queued":
                j.status, j.finished = "cancelled", time.time()
                self._save(j)
                self._release(j)
                j.done.set()
                return j
        self._kill(j)
        # a Colab driver needs time to stop its remote session before it may be killed
        if (
            not j.done.wait(120 if j.kind == "colab" else 10)
            and j.proc is not None
            and j.proc.poll() is None
        ):
            with contextlib.suppress(OSError, ProcessLookupError):
                if os.name == "posix":
                    os.killpg(j.proc.pid, signal.SIGKILL)
                else:  # pragma: no cover - Windows (coverage is measured on Linux)
                    j.proc.kill()
            j.done.wait(5)
        return j

    def log_tail(self, j: Job, lines: int = 40) -> list[str]:
        p = self.log_path(j)
        if not p.exists():
            return []
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(f.tell() - 64_000, 0))
            text = f.read().decode("utf-8", errors="replace")
        return [line[:500] for line in text.splitlines()[-max(1, int(lines)) :]]

    def log_from(self, j: Job, offset: int = 0, limit: int = 20_000) -> dict:
        """The log from byte `offset` (at most `limit` bytes); follow a job by calling again with `next_offset`."""
        p, offset, limit = (
            self.log_path(j),
            max(int(offset), 0),
            max(1, min(int(limit), TEXT_LIMIT)),
        )
        size = p.stat().st_size if p.exists() else 0
        data = b""
        if size > offset:
            with open(p, "rb") as f:
                f.seek(offset)
                data = f.read(limit)
        return {"offset": offset, "next_offset": offset + len(data), "size": size,
                "text": data.decode("utf-8", errors="replace"), "more": offset + len(data) < size}  # fmt: skip

    def describe(self, j: Job, log_lines: int = 20) -> dict:
        now = time.time()
        d = {"job_id": j.id, "kind": j.kind, "title": j.title, "status": j.status, "out": j.out,
             "queued_seconds": round((j.started or j.finished or now) - j.created, 1),
             "run_seconds": round((j.finished or now) - j.started, 1) if j.started else None,
             "returncode": j.returncode, "error": j.error, "log": self.ws.rel(self.log_path(j))}  # fmt: skip
        if j.status == "queued":
            d["queue_position"] = sum(
                1 for o in self.jobs.values() if o.status == "queued" and o.created <= j.created
            )
        if log_lines:
            d["log_tail"] = self.log_tail(j, log_lines)
        return d

    def listing(self, limit: int = 30) -> list[dict]:
        js = sorted(self.jobs.values(), key=lambda j: -j.created)[: max(1, int(limit))]
        return [self.describe(j, 0) for j in js]

    def everywhere(self) -> list[Job]:
        """Every job of the workspace, newest first, also those of other servers on it. One left
        unfinished by a process that is gone is `lost`."""
        out = {}
        for f in self.dir.glob("*.json"):
            with contextlib.suppress(ValueError, KeyError, OSError, TypeError):
                d = json.loads(f.read_text(encoding="utf-8"))
                j = Job(**d)
                if j.status not in FINAL and not j.owned():
                    j.status = "lost"
                out[d["id"]] = j
        out.update(self.jobs)
        return sorted(out.values(), key=lambda j: -j.created)

    def on_disk(self, limit: int = 200) -> list[dict]:
        """The newest `limit` jobs of `everywhere` and every unfinished one (a long design next to a
        sweep of short trials is soon older than those): what the `dlnet ui` dashboard lists."""
        rows = []
        for i, j in enumerate(self.everywhere()):
            if i >= max(1, int(limit)) and j.status in FINAL:
                continue
            d = self.describe(j, 0)
            d.update(created=j.created, started=j.started, finished=j.finished, argv=j.argv,
                     owner=j.owner, local=j.id in self.jobs)  # fmt: skip
            rows.append(d)
        return rows

    def shutdown(self) -> None:
        for j in list(self.jobs.values()):
            if j.status not in FINAL:
                self.cancel(j.id)


def python() -> list[str]:
    """How to start DLNet again as a subprocess: `python -m dlnet`, or the frozen program itself."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    from . import gpuenv

    handed_over = gpuenv.launcher()  # inside the GPU environment: the installed program decides
    if (
        handed_over
    ):  # (it stays itself for `update`, `uninstall`, `doctor`, `env`, else hands over again)
        return [handed_over]
    # -P: no current folder on sys.path (a project folder with a `dlnet/` or `random.py` in it)
    return [sys.executable, *(["-P"] if sys.version_info >= (3, 11) else []), "-m", "dlnet"]


def package_python() -> list[str]:
    """Interpreter for a package's own scripts (train.py, predict.py): the frozen program runs
    them through its `run-script` command, since it has no separate python."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "run-script"]
    return [sys.executable]
