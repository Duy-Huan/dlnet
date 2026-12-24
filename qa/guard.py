"""What keeps the QA of an INSTALLED DLNet from touching the owner's machine.

Three layers, all used by `qa/matrix/run_matrix.py --target installed` and `qa/release_qa.py`:

1. `audit_script(script)`: a static check of every shell script before it is sent into the
   container. It refuses package-manager changes (dnf/rpm/apt/pip... install, remove, upgrade,
   downgrade, reinstall), `sudo`, killing by pattern (`pkill`, `killall`, `pgrep`, `kill $(...)`)
   and a write (redirect, rm, mkdir, cp, mv, tee, ln, touch, chmod...) to a path that is not in the
   scratch folder.
2. `SHELL_GUARDS`: shell functions placed in front of every script, so a command that the static
   check could not see (built in a variable, called from a sourced file) is refused at run time.
3. `Snapshot` / `compare`: the files and package version the owner has, taken before and after a
   stage; any difference is a FAIL of the stage.

Plus `owner_processes()`: the DLNet processes of the owner that must not be disturbed by `update`.
Standard library only.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

PKG_MANAGERS = r"(?:dnf5?|yum|microdnf|rpm|rpm-ostree|apt|apt-get|aptitude|dpkg|zypper|pacman|flatpak|snap|pip3?|pipx|uv|npm|pnpm|yarn|cargo|conda)"
PKG_CHANGE = (
    r"(?:install|reinstall|remove|erase|upgrade|update|downgrade|localinstall|distro-sync|swap|"
    r"autoremove|uninstall|add|-i|-e|-U|-F|-ivh|-Uvh|--install|--erase|--upgrade|--freshen)"
)
PKG_RE = re.compile(
    rf"(?<![\w./-]){PKG_MANAGERS}(?![\w-])(?:\s+-{{1,2}}[\w=./-]+)*\s+{PKG_CHANGE}(?![\w-])"
)
KILL_RE = re.compile(
    r"(?<![\w./-])(?:pkill|killall|pgrep|skill)(?![\w-])|xargs\s+kill|kill\s+(?:-\w+\s+)*[`$]\("
)
SUDO_RE = re.compile(r"(?<![\w./$-])(?:sudo|su|doas|pkexec)(?![\w-])\s")
# verbs that write: the word after them (or after a redirect) is a path that must be in the scratch folder
WRITERS = {"rm", "mkdir", "rmdir", "touch", "tee", "chmod", "chown", "truncate", "mktemp", "mv"}
LAST_ARG_WRITERS = {"cp", "ln", "install", "rsync"}
REDIRECT_RE = re.compile(r"(?<![<>&\d])(?:\d?>>?|&>>?)\s*([^\s;&|)<>]+)")
# where a script may write: its scratch folder and what the runner puts there
ALLOWED_PREFIXES = (
    "$SCRATCH", "${SCRATCH}", "$HOME", "${HOME}", "$DLNET_WORKSPACE", "${DLNET_WORKSPACE}",
    "$QA_ART", "${QA_ART}", "$TMP", "${TMP}", "$PKG_DIR", "$SUPPORT", "${SUPPORT}", "$WORK",
    "/tmp/dlnet-qa", "/tmp/dlnet-qm-art", "/dev/null", "/dev/stderr", "/dev/stdout", "/dev/fd/",
    "/dev/tcp/", "$(mktemp", "$VENV", "$D", "$d", "$out", "$OUT", "$f", "$F",
)  # fmt: skip
# the owner's own folders: never a target, whatever the spelling
OWNER_RE = re.compile(r"(?:\$REAL_HOME|\$\{REAL_HOME\}|(?:^|/)\.\.(?:/|$))")


class GuardViolation(RuntimeError):
    """A script that the installed-target runner refuses to send."""


class AccountError(RuntimeError):
    """The user the QA would run as cannot be used (missing in the container, or root)."""


@dataclass
class Account:
    """The owner inside the container. `podman exec` runs as root there; the QA must not."""

    name: str
    uid: int
    home: str

    @property
    def non_root(self) -> bool:
        return self.uid != 0


def resolve_account(run, container: str, requested: str | None, host_user: str) -> Account:
    """The user of the container to run as: `requested` (--user), else the user who runs the script
    when `id -u` works for that name in the container. uid 0 only when `--user root` was given."""
    name = requested or host_user
    rc, out = run(exec_argv(container, Account(name, 1, ""), "id -u", home=False), 60)
    if rc != 0 or not out.strip().isdigit():
        raise AccountError(
            f"the container {container} has no user '{name}' (id -u failed): "
            "run as that user's name with --user NAME"
        )
    uid = int(out.strip())
    if uid == 0 and requested != "root":
        raise AccountError(
            f"'{name}' is uid 0 in {container}: the QA refuses to run as root there unless you "
            "pass --user root"
        )
    rc, out = run(
        exec_argv(
            container, Account(name, uid, ""), 'getent passwd "$(id -un)" | cut -d: -f6', home=False
        ),
        60,
    )
    home = out.strip().splitlines()[-1] if rc == 0 and out.strip() else f"/home/{name}"
    return Account(name, uid, home)


def exec_argv(container: str, account: Account | None, script: str, home: bool = True) -> list[str]:
    """`podman exec` as the owner, in their home, for one bash script (every exec goes through here)."""
    flags: list[str] = []
    if account is not None:
        flags = ["--user", account.name]
        if home and account.home:
            flags += ["--workdir", account.home, "--env", f"HOME={account.home}"]
    return ["podman", "exec", *flags, container, "bash", "-lc", script]


@dataclass
class Finding:
    rule: str
    text: str

    def __str__(self) -> str:
        return f"{self.rule}: {self.text}"


def _strip_comments(script: str) -> str:
    out = []
    for line in script.splitlines():
        # a `#` starts a comment only at a word boundary and outside quotes: be conservative and
        # cut only whole-line comments, so a quoted '#' never hides a command
        if not line.lstrip().startswith("#"):
            out.append(line)
    return "\n".join(out)


def _allowed_path(word: str) -> bool:
    word = word.strip("\"'")
    if not word:
        return True
    if OWNER_RE.search(word):
        return False
    if word.startswith(("/", "~", "$")):
        return word.startswith(ALLOWED_PREFIXES)
    return True  # a relative path: the runner cds into the scratch folder first


def _words(segment: str) -> list[str]:
    try:
        return shlex.split(segment, comments=False, posix=True)
    except ValueError:
        return segment.split()


def audit_script(script: str) -> list[Finding]:
    """Everything in `script` that the installed target must not run (empty list = clean)."""
    found: list[Finding] = []
    text = _strip_comments(script)
    flat = re.sub(r"\\\n", " ", text)  # a line continuation is one command
    for m in PKG_RE.finditer(flat):
        found.append(Finding("package change", m.group(0).strip()))
    for m in KILL_RE.finditer(flat):
        found.append(Finding("kill by pattern", m.group(0).strip()))
    for m in SUDO_RE.finditer(flat + " "):
        found.append(Finding("privilege change", m.group(0).strip()))
    for m in REDIRECT_RE.finditer(flat):
        if not _allowed_path(m.group(1)):
            found.append(Finding("write outside the scratch folder", f"> {m.group(1)}"))
    for line in re.split(r"[;\n]|&&|\|\||\|", flat):
        words = _words(line)
        while words and ("=" in words[0] and not words[0].startswith("-")):
            words = words[1:]  # leading VAR=value
        if not words:
            continue
        verb, args = os.path.basename(words[0]), [w for w in words[1:] if not w.startswith("-")]
        if verb in WRITERS:
            targets = args
        elif verb in LAST_ARG_WRITERS and args:
            targets = args[-1:]
        else:
            continue
        for t in targets:
            if not _allowed_path(t):
                found.append(Finding("write outside the scratch folder", f"{verb} {t}"))
    return found


def check_script(script: str) -> None:
    found = audit_script(script)
    if found:
        raise GuardViolation("; ".join(str(f) for f in found[:5]))


# run-time layer: placed first in every script of the installed target
SHELL_GUARDS = r"""
__qa_refuse() { echo "QA GUARD: refused on the installed product: $*" >&2; return 126; }
dnf() { __qa_refuse dnf "$@"; }; dnf5() { __qa_refuse dnf5 "$@"; }; yum() { __qa_refuse yum "$@"; }
microdnf() { __qa_refuse microdnf "$@"; }; apt() { __qa_refuse apt "$@"; }
apt-get() { __qa_refuse apt-get "$@"; }; dpkg() { __qa_refuse dpkg "$@"; }
rpm-ostree() { __qa_refuse rpm-ostree "$@"; }; flatpak() { __qa_refuse flatpak "$@"; }
sudo() { __qa_refuse sudo "$@"; }; su() { __qa_refuse su "$@"; }; doas() { __qa_refuse doas "$@"; }
pkill() { __qa_refuse pkill "$@"; }; killall() { __qa_refuse killall "$@"; }
pgrep() { __qa_refuse pgrep "$@"; }
rpm() { case "$1" in -q|-qa|-qi|-ql|-qf|-V|-Va|--query|--verify|--version) command rpm "$@";;
  *) __qa_refuse rpm "$@";; esac; }
"""


# ------------------------------------------------------------------ before / after

# folders and files of the owner that DLNet (or an AI agent CLI it drives) may write
WATCH = (
    ".dlnet", ".config", ".claude", ".claude.json", ".codex", ".gemini", ".agents", ".cursor",
    "dlnet-workspace", "dlnet-projects", ".local/share/dlnet", ".cache/dlnet", ".local/bin",
    ".local/share/applications", ".local/share/icons", "Desktop",
    ".bashrc", ".bash_profile", ".bash_login", ".profile", ".zshrc", ".zprofile", ".zshenv",
    ".gitconfig",
)  # fmt: skip
# What DLNet, a row, or an AI client config that DLNet writes can change: a change here is a FAIL.
# Everything else in the snapshot (a desktop program of the owner) is only listed, unless its name
# contains "dlnet". The snapshot itself stays complete, so nothing is hidden.
WATCHED = (
    ".dlnet", ".config/dlnet", ".cache/dlnet", ".local/share/dlnet", ".local/bin",
    ".local/share/applications", ".local/share/icons", "Desktop",
    "dlnet-workspace", "dlnet-projects",
    ".bashrc", ".bash_profile", ".bash_login", ".profile", ".zshrc", ".zprofile", ".zshenv",
    ".gitconfig", ".config/git", ".config/fish/config.fish",
    ".claude", ".claude.json", ".codex", ".gemini", ".agents", ".cursor",
    ".config/Code/User/mcp.json", ".config/Claude/claude_desktop_config.json",
)  # fmt: skip
OTHER_SHOWN = 20
PACKAGE_FILES = ("/usr/bin/dlnet", "/opt/dlnet")
# never treated as "changes by itself": a change here while no QA runs means a DLNet process of the
# owner is writing, and the guard can then prove nothing
PROTECTED = (
    ".dlnet",
    ".config/dlnet",
    "dlnet-workspace",
    "dlnet-projects",
    ".local/share/dlnet",
    ".cache/dlnet",
)

SNAPSHOT_SCRIPT = r"""
cd "$HOME" 2>/dev/null || exit 3
echo "#rpm $(rpm -q dlnet --qf '%{VERSION}-%{RELEASE}' 2>&1)"
for p in __WATCH__; do
  [ -e "$p" ] || { echo "#absent $p"; continue; }
  find "$p" -printf '%p\t%y\t%s\t%T@\n' 2>/dev/null
done
# The folders of the AI clients can lie outside the home. Only what DLNet writes is looked at: the
# hash of its own entry in the client config (never any other content) and its skills folders.
cl="${CLAUDE_CONFIG_DIR:-}"
if [ -n "$cl" ]; then cj="$cl/.claude.json"; else cl="$HOME/.claude"; cj="$HOME/.claude.json"; fi
cx="${CODEX_HOME:-$HOME/.codex}"
h=$(python3 -c 'import hashlib,json,sys
try:
    e=json.load(open(sys.argv[1])).get("mcpServers",{}).get("dlnet")
except Exception:
    e=None
print("absent" if e is None else hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest())' "$cj" 2>/dev/null || echo unknown)
printf '@claude:mcpServers.dlnet\tentry\t%s\t0\n' "$h"
h=$(awk '/^\[/{on=($0=="[mcp_servers.dlnet]"||index($0,"[mcp_servers.dlnet.")==1)} on' "$cx/config.toml" 2>/dev/null | sha256sum | cut -d' ' -f1)
[ "$h" = "$(printf '' | sha256sum | cut -d' ' -f1)" ] && h=absent
printf '@codex:mcp_servers.dlnet\tentry\t%s\t0\n' "$h"
for pair in "claude:$cl" "codex:$cx"; do
  find "${pair#*:}/skills" -maxdepth 1 -name 'dlnet*' -printf "@${pair%%:*}:skills/%f\t%y\t%s\t%T@\n" 2>/dev/null
done
for p in __PKGFILES__; do
  [ -e "$p" ] && find "$p" -maxdepth 1 -printf '%p\t%y\t%s\t%T@\n' 2>/dev/null
done
"""


def snapshot_script() -> str:
    return SNAPSHOT_SCRIPT.replace("__WATCH__", " ".join(shlex.quote(p) for p in WATCH)).replace(
        "__PKGFILES__", " ".join(shlex.quote(p) for p in PACKAGE_FILES)
    )


def parse_snapshot(text: str) -> dict[str, str]:
    """`{path: 'type size mtime'}` plus the keys `#rpm` and `#absent <path>`."""
    snap: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("#rpm "):
            snap["#rpm"] = line[5:].strip()
        elif line.startswith("#absent "):
            snap[line.strip()] = "absent"
        elif line.count("\t") == 3:
            path, kind, size, mtime = line.split("\t")
            snap[path] = f"{kind} {size} {mtime}"
    return snap


def compare(
    before: dict[str, str], after: dict[str, str], ignore: tuple[str, ...] = ()
) -> list[str]:
    """Differences between two snapshots, one line each. `ignore`: path prefixes that the owner
    named as changing by themselves (printed in the report, so a hidden leak cannot hide there)."""
    diffs: list[str] = []
    for key in sorted(set(before) | set(after)):
        if any(key == i or key.startswith(i.rstrip("/") + "/") for i in ignore):
            continue
        a, b = before.get(key), after.get(key)
        if a == b:
            continue
        what = "added" if a is None else "removed" if b is None else "changed"
        diffs.append(f"{what}: {key}" + (f" ({a} -> {b})" if what == "changed" else ""))
    return diffs


def home_relative(paths, home: str) -> list[str]:
    """The entries of `paths` that lie below `home`, relative to it (the owner's CLAUDE_CONFIG_DIR
    and CODEX_HOME are watched too when they are inside the home)."""
    base = home.rstrip("/") + "/"
    return [p[len(base) :].rstrip("/") for p in paths if p and p.startswith(base) and p != base]


def is_watched(key: str, watched: tuple[str, ...] = ()) -> bool:
    if key.startswith("#") or "dlnet" in key.lower():
        return True
    return any(key == w or key.startswith(w + "/") for w in (*WATCHED, *watched))


def compare_split(
    before: dict[str, str],
    after: dict[str, str],
    ignore: tuple[str, ...] = (),
    watched: tuple[str, ...] = (),
) -> tuple[list[str], list[str]]:
    """`(failing, other)`: the differences in a watched path or in a path named `dlnet` (a FAIL),
    and the differences made by other programs (listed, never a FAIL)."""
    failing: list[str] = []
    other: list[str] = []
    for line in compare(before, after, ignore):
        key = line.split(": ", 1)[1].split(" (")[0]
        (failing if is_watched(key, watched) else other).append(line)
    return failing, other


def other_metrics(other: list[str]) -> dict:
    paths = [o.split(": ", 1)[1].split(" (")[0] for o in other[:OTHER_SHOWN]]
    return {"other_changes": len(other), "other_paths": paths}


def owner_script() -> str:
    """Lists the DLNet processes of THIS container (without ps: only /proc): `pid<TAB>subcommand<TAB>argv0`.

    A Toolbx container shares the process ids of the host, so a `dlnet ui` of another container (a QA
    stress container) is visible here. /proc/<pid>/cgroup holds `libpod-<64 hex>`: a process whose id
    differs from the one in /proc/self/cgroup is not ours. With no id (a private cgroup namespace)
    nothing can be told apart and nothing is skipped. `QA_PROC` replaces /proc (for the tests).
    """
    return r"""
P=${QA_PROC:-/proc}
me=$$
mine=$(grep -o 'libpod-[0-9a-f]\{64\}' "$P/self/cgroup" 2>/dev/null | head -1)
for d in "$P"/[0-9]*; do
  pid=${d#"$P"/}; [ "$pid" = "$me" ] && continue
  [ -r "$d/cmdline" ] || continue
  if [ -n "$mine" ]; then
    theirs=$(grep -o 'libpod-[0-9a-f]\{64\}' "$d/cgroup" 2>/dev/null | head -1)
    [ "$theirs" = "$mine" ] || continue
  fi
  mapfile -d '' -t a < "$d/cmdline" 2>/dev/null || continue
  [ "${#a[@]}" -gt 0 ] || continue
  exe=$(readlink "$d/exe" 2>/dev/null)
  base=${a[0]##*/}
  case "$base" in dlnet|dlnet-*) ;; *) case "$exe" in /opt/dlnet/*) ;; *) continue;; esac;; esac
  sub=""; for w in "${a[@]:1}"; do case "$w" in -*) ;; *) sub=$w; break;; esac; done
  printf '%s\t%s\t%s\n' "$pid" "${sub:-?}" "$base"
done
"""


def parse_owner_processes(text: str) -> list[dict]:
    out = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].isdigit():
            kind = {
                "ui": "dashboard", "serve": "MCP server", "mcp": "MCP server",
                "trial": "training", "train": "training", "design": "design", "sweep": "sweep",
                "study": "study", "chat": "chat", "exp": "experiment",
            }.get(parts[1], parts[1])  # fmt: skip
            out.append({"pid": int(parts[0]), "kind": kind, "command": f"{parts[2]} {parts[1]}"})
    return out


# ------------------------------------------------------------------ one run at a time per container


class ContainerLock:
    """flock on a file named after the container: two QA runs on one container never overlap."""

    def __init__(self, container: str, directory: Path | None = None):
        safe = re.sub(r"[^\w.-]", "_", container)
        self.path = (directory or Path("/tmp")) / f"dlnet-release-qa-{safe}.lock"
        self.fd: int | None = None

    def acquire(self) -> bool:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"pid": os.getpid()}).encode())
        self.fd = fd
        return True

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)  # closing drops the flock; the file stays (harmless)
            self.fd = None
