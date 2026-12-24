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
    ".dlnet", ".config", ".claude", ".claude.json", ".codex", ".gemini", ".agents",
    "dlnet-workspace", "dlnet-projects", ".local/share/dlnet", ".cache/dlnet",
)  # fmt: skip
PACKAGE_FILES = ("/usr/bin/dlnet", "/opt/dlnet")

SNAPSHOT_SCRIPT = r"""
cd "$HOME" 2>/dev/null || exit 3
echo "#rpm $(rpm -q dlnet --qf '%{VERSION}-%{RELEASE}' 2>&1)"
for p in __WATCH__; do
  [ -e "$p" ] || { echo "#absent $p"; continue; }
  find "$p" -printf '%p\t%y\t%s\t%T@\n' 2>/dev/null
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


def owner_script() -> str:
    """Lists the DLNet processes (without ps: only /proc): `pid<TAB>subcommand<TAB>argv0`."""
    return r"""
me=$$
for d in /proc/[0-9]*; do
  pid=${d#/proc/}; [ "$pid" = "$me" ] && continue
  [ -r "$d/cmdline" ] || continue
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
