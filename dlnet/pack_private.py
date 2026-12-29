"""What must not leave in a research pack: tokens, home folders, user names, MLflow addresses, e-mails.

`dlnet pack` copies runs, packages, logs and notebooks that were written on the author's machine.
Any of them can hold a path under the author's home, the workspace folder, a token pasted into a
`--context`, the address of the MLflow server or the e-mail of a git author. `Private.collect` reads
the places those values live (the environment, `~/.dlnet/ui.json`, the workspace's `mlflow.json`,
`git config`, the folders being packed); `clean` replaces them with a placeholder in every text file
that is copied, in every form it is written in (as it is, inside a JSON string, escaped by LaTeX, with
forward slashes, in a URL); `leaks` looks at EVERY byte of the finished pack (binary files too) and the pack is
refused when anything is left. Python sources are cleaned of the known values only: a general
e-mail pattern would change code such as `a@b.mT`; and only their strings and comments are, because a
user name such as "student" can also be a name in the code (BUG-066). Settings that are ordinary words
or short numbers (`false`, `12000`, the name of an MLflow experiment) are not private.
"""

from __future__ import annotations

import contextlib
import getpass
import io
import json
import os
import re
import socket
import subprocess
import tokenize
import urllib.parse
from collections.abc import Iterable
from pathlib import Path

from . import latex

TEXT = {".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".ipynb", ".py", ".tex", ".bib", ".svg",
        ".csv", ".tsv", ".cfg", ".toml", ".lock", ".html", ".log", ".sha256", ""}  # fmt: skip
SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|AUTH|CREDENTIAL", re.IGNORECASE)
# the variables of MLflow that name a server or a person; the others are switches and numbers
MLFLOW_NAME = re.compile(r"^MLFLOW_.*(URI|URL|HOST|USER|PASS|TOKEN|SECRET|LOCATION)")
MLFLOW_KEYS = ("uri", "token", "username", "password")  # of `mlflow.json`: not `experiment`
ORDINARY = re.compile(
    r"true|false|none|null|yes|no|on|off|enabled?|disabled?|default|auto|basic|bearer|local|"
    r"[+-]?\d{1,7}(\.\d*)?",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/\s@\"']+@")
MLFLOW_PAGE = re.compile(r"https?://[^\s\"')]+/#/experiments/[^\s\"')]*")
SHORTEST = 5  # shorter values ("win", "me") are ordinary words: they go only inside the paths that hold them
WORD = 8  # a value shorter than this is only taken out as a whole word ("tom" but not "tomorrow")
NAMES = (
    "<user>",
    "<host>",
    "<name>",
)  # one word each: it can also be the name of a column or a file
BINARY = 8  # and only these long values are looked for in files that are not text


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _json_strings(path: Path, keys: tuple[str, ...] = ()) -> list[str]:
    """Every string of a JSON file (`keys`: only those fields of the object); [] without the file."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return _strings([doc.get(k) for k in keys] if keys else doc)
    except (OSError, ValueError, AttributeError):
        return []


def _git_identity() -> list[tuple[str, str]]:
    """`(value, placeholder)` of the git `user.email` (`<email>`) and `user.name` (`<name>`)."""
    try:
        run = subprocess.run(
            ["git", "config", "--get-regexp", r"^user\.(email|name)$"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return []
    found = []
    for line in run.stdout.splitlines():
        key, _, value = line.partition(" ")
        if value.strip():
            found.append((value.strip(), "<email>" if key == "user.email" else "<name>"))
    return found


def _forms(text: str) -> list[str]:
    """`text` as the files of a run write it: as it is, inside a JSON string (`\\\\` and `\\u00e9`), in
    LaTeX (`john\\_doe`), a Windows path with forward slashes, in a URL."""
    slashed = text.replace("\\", "/")
    forms = [text, text.replace("\\", "\\\\"), json.dumps(text)[1:-1], latex.esc(text), slashed]
    return list(dict.fromkeys([*forms, latex.esc(slashed), urllib.parse.quote(slashed, safe="/:")]))


def is_text(data: bytes) -> bool:
    """True for UTF-8 text without a NUL byte, whatever the file is called."""
    try:
        return "\x00" not in data.decode("utf-8")
    except UnicodeDecodeError:
        return False


def _code_mask(text: str) -> bytearray:
    """One byte per character of a Python source: 1 where the character belongs to a name of the
    code (not to a string or a comment). All 0 for a text that is not Python."""
    mask = bytearray(len(text))
    starts = [0]
    for line in text.split("\n"):
        starts.append(starts[-1] + len(line) + 1)
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.NAME:
                begin = starts[tok.start[0] - 1] + tok.start[1]
                mask[begin : begin + len(tok.string)] = b"\x01" * len(tok.string)
    except (tokenize.TokenError, SyntaxError):
        return bytearray(len(text))
    return mask


def _matches(value: str, text: str, suffix: str) -> list[re.Match[str]]:
    """Where `text` holds the private `value`; in a Python source not inside a name of the code."""
    hits = list(_pattern(value).finditer(text))
    if not hits or suffix != ".py" or not value.isidentifier():
        return hits
    mask = _code_mask(text)
    return [m for m in hits if not mask[m.start()]]


def _pattern(value: str) -> re.Pattern[str]:
    """`value` as it is, or as a whole word when it is short."""
    text = re.escape(value)
    return re.compile(text if len(value) >= WORD else rf"(?<![A-Za-z0-9]){text}(?![A-Za-z0-9])")


class Private:
    """The values to take out, longest first, each with its placeholder."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []
        self.origin: dict[str, str] = {}  # form -> the value it is a form of
        self.public: list[str] = []  # text DLNet itself writes (its URL): never taken out

    def add(self, value: str | None, placeholder: str) -> None:
        text = (value or "").strip()
        if ORDINARY.fullmatch(text) or len(text) < SHORTEST:
            return
        for v in _forms(text):
            if v not in self.origin:
                self.origin[v] = text
                self.pairs.append((v, placeholder))
        self.pairs.sort(key=lambda p: -len(p[0]))

    def keep(self, words: Iterable[object]) -> list[str]:
        """Leave the user, host or git name in this pack when one of `words` holds it: the names a
        check reads (the target column, a data file, a file of your network) must stay as they are,
        and a pack that shows the word there hides nothing by taking it out elsewhere. Paths,
        tokens and addresses are never left. Returns one line per name that stays."""
        said = []
        for text in dict.fromkeys(str(w) for w in words if w):
            for value, holder in list(self.pairs):
                if (
                    holder in NAMES
                    and (value, holder) in self.pairs
                    and _matches(value, text, ".txt")
                ):
                    own = self.origin[value]
                    self.pairs = [p for p in self.pairs if self.origin[p[0]] != own]
                    said.append(
                        f"{text!r} holds your {holder[1:-1]} name and the checks need it, so that word "
                        "stays in the pack; rename it and run again if it must not be seen"
                    )
        return said

    @classmethod
    def collect(cls, folders: list[Path], workspace: Path | None = None) -> Private:
        """Everything this machine knows that a pack must not carry. `folders`: the folders being
        packed (their absolute and resolved paths are removed)."""
        me = cls()
        for folder in folders:
            for form in {str(Path(folder).absolute()), str(Path(folder).resolve())}:
                me.add(form, "<folder>")
        home = Path.home()
        for form in {str(home), str(home.resolve())}:
            me.add(form, "<home>")
        with contextlib.suppress(Exception):  # no passwd entry in a minimal container
            me.add(getpass.getuser(), "<user>")
        for name in ("USER", "USERNAME", "LOGNAME"):
            me.add(os.environ.get(name), "<user>")
        me.add(socket.gethostname(), "<host>")
        for name, value in os.environ.items():
            if MLFLOW_NAME.search(name):
                me.add(value, "<mlflow>")
            elif SECRET_NAME.search(name):
                me.add(value, "<token>")
        for source, holder in (
            (home / ".dlnet" / "ui.json", "<token>"),
            (Path(os.environ.get("DLNET_UI_STATE") or "/nonexistent"), "<token>"),
        ):
            for value in _json_strings(source):
                me.add(value, holder)
        for root in [workspace, *folders]:
            if root is not None:
                for value in _json_strings(Path(root) / "mlflow.json", MLFLOW_KEYS):
                    me.add(value, "<mlflow>")
        for value, holder in _git_identity():
            me.add(value, holder)
        me.add(os.environ.get("EMAIL"), "<email>")
        return me

    def clean(self, text: str, suffix: str = ".txt") -> str:
        """`text` with every known value, URL credentials, MLflow pages and (outside Python
        sources) e-mail addresses replaced."""
        for i, keep in enumerate(self.public):  # the library's own public text is set aside
            text = text.replace(keep, f"\x00{i}\x00")
        for value, placeholder in self.pairs:
            for m in reversed(_matches(value, text, suffix)):
                text = text[: m.start()] + placeholder + text[m.end() :]
        for i, keep in enumerate(self.public):
            text = text.replace(f"\x00{i}\x00", keep)
        text = USERINFO.sub(lambda m: m.group("scheme"), text)
        text = MLFLOW_PAGE.sub("<mlflow>", text)
        return text if suffix == ".py" else EMAIL.sub("<email>", text)

    def found_in(self, text: str, suffix: str = ".txt") -> list[str]:
        """The kinds of private text in `text` (placeholders: `<home>`, `<email>`...), each once;
        nothing is changed."""
        for keep in self.public:
            text = text.replace(keep, "")
        kinds = [what for v, what in self.pairs if _matches(v, text, suffix)]
        if EMAIL.search(text):
            kinds.append("<email>")
        return list(dict.fromkeys(kinds))

    def leaks(self, folder: Path, skip: tuple[str, ...] = ()) -> list[str]:
        """The files of `folder` that still hold a known value (any file, text or not), except the
        `skip` files (the library's own public text) and the public strings."""
        found = []
        raw_needles = [(v.encode("utf-8"), what) for v, what in self.pairs if len(v) >= BINARY]
        for path in sorted(Path(folder).rglob("*")):
            if not path.is_file() or path.relative_to(folder).as_posix() in skip:
                continue
            data = path.read_bytes()
            if path.suffix.lower() in TEXT or is_text(data):
                text = data.decode("utf-8", errors="replace")
                for keep in self.public:
                    text = text.replace(keep, "")
                suffix = path.suffix.lower()
                hit = next((w for v, w in self.pairs if _matches(v, text, suffix)), None)
            else:
                hit = next((w for n, w in raw_needles if n in data), None)
            if hit:  # the kind of value (never the value) helps whoever has to report it
                found.append(f"{path.relative_to(folder).as_posix()} ({hit})")
        return found

    def copy(self, src: Path, dst: Path) -> None:
        """Copy one file; a text file is cleaned on the way, anything else is copied as it is."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if is_text(
            data
        ):  # whatever its suffix: run.sh and setup.ini are text, a weights file is not
            text = data.decode("utf-8")
            clean = self.clean(text, src.suffix.lower())
            if clean != text:
                data = clean.encode("utf-8")
        dst.write_bytes(data)
