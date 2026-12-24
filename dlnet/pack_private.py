"""What must not leave in a research pack: tokens, home folders, user names, MLflow addresses, e-mails.

`dlnet pack` copies runs, packages, logs and notebooks that were written on the author's machine.
Any of them can hold a path under the author's home, the workspace folder, a token pasted into a
`--context`, the address of the MLflow server or the e-mail of a git author. `Private.collect` reads
the places those values live (the environment, `~/.dlnet/ui.json`, the workspace's `mlflow.json`,
`git config`, the folders being packed); `clean` replaces them with a placeholder in every text file
that is copied; `leaks` looks at EVERY byte of the finished pack (binary files too) and the pack is
refused when anything is left. Python sources are cleaned of the known values only: a general
e-mail pattern would change code such as `a@b.mT`.
"""

from __future__ import annotations

import contextlib
import getpass
import json
import os
import re
import socket
import subprocess
from pathlib import Path

TEXT = {".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".ipynb", ".py", ".tex", ".bib", ".svg",
        ".csv", ".cfg", ".toml", ".lock", ".html", ".log", ".sha256", ""}  # fmt: skip
SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|AUTH|CREDENTIAL", re.IGNORECASE)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/\s@\"']+@")
MLFLOW_PAGE = re.compile(r"https?://[^\s\"')]+/#/experiments/[^\s\"')]*")
SHORTEST = 5  # shorter values ("win", "me") are ordinary words: they go only inside the paths that hold them
WORD = 8  # a value shorter than this is only taken out as a whole word ("tom" but not "tomorrow")
BINARY = 8  # and only these long values are looked for in files that are not text


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _json_strings(path: Path) -> list[str]:
    try:
        return _strings(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def _git_identity() -> list[tuple[str, str]]:
    """`(value, placeholder)` of the git `user.email` (`<email>`) and `user.name` (`<name>`)."""
    try:
        run = subprocess.run(
            ["git", "config", "--get-regexp", r"^user\.(email|name)$"],
            capture_output=True,
            text=True,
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


def _pattern(value: str) -> re.Pattern[str]:
    """`value` as it is, or as a whole word when it is short."""
    text = re.escape(value)
    return re.compile(text if len(value) >= WORD else rf"(?<![A-Za-z0-9]){text}(?![A-Za-z0-9])")


class Private:
    """The values to take out, longest first, each with its placeholder."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []
        self.public: list[str] = []  # text DLNet itself writes (its URL): never taken out

    def add(self, value: str | None, placeholder: str) -> None:
        text = (value or "").strip()
        if len(text) >= SHORTEST and all(text != v for v, _ in self.pairs):
            self.pairs.append((text, placeholder))
            self.pairs.sort(key=lambda p: -len(p[0]))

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
            if name.startswith("MLFLOW_") and name != "MLFLOW_EXPERIMENT_NAME":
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
                for value in _json_strings(Path(root) / "mlflow.json"):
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
            text = _pattern(value).sub(placeholder, text)
        for i, keep in enumerate(self.public):
            text = text.replace(f"\x00{i}\x00", keep)
        text = USERINFO.sub(lambda m: m.group("scheme"), text)
        text = MLFLOW_PAGE.sub("<mlflow>", text)
        return text if suffix == ".py" else EMAIL.sub("<email>", text)

    def found_in(self, text: str) -> list[str]:
        """The kinds of private text in `text` (placeholders: `<home>`, `<email>`...), each once;
        nothing is changed."""
        for keep in self.public:
            text = text.replace(keep, "")
        kinds = [what for v, what in self.pairs if _pattern(v).search(text)]
        if EMAIL.search(text):
            kinds.append("<email>")
        return list(dict.fromkeys(kinds))

    def leaks(self, folder: Path, skip: tuple[str, ...] = ()) -> list[str]:
        """The files of `folder` that still hold a known value (any file, text or not), except the
        `skip` files (the library's own public text) and the public strings."""
        found = []
        text_needles = [(_pattern(v), what) for v, what in self.pairs]
        raw_needles = [(v.encode("utf-8"), what) for v, what in self.pairs if len(v) >= BINARY]
        for path in sorted(Path(folder).rglob("*")):
            if not path.is_file() or path.relative_to(folder).as_posix() in skip:
                continue
            data = path.read_bytes()
            if path.suffix.lower() in TEXT:
                text = data.decode("utf-8", errors="replace")
                for keep in self.public:
                    text = text.replace(keep, "")
                hit = next((w for n, w in text_needles if n.search(text)), None)
            else:
                hit = next((w for n, w in raw_needles if n in data), None)
            if hit:  # the kind of value (never the value) helps whoever has to report it
                found.append(f"{path.relative_to(folder).as_posix()} ({hit})")
        return found

    def copy(self, src: Path, dst: Path) -> None:
        """Copy one file; a text file is cleaned on the way, anything else is copied as it is."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() not in TEXT:
            dst.write_bytes(src.read_bytes())
            return
        try:
            text = src.read_text(encoding="utf-8")
        except UnicodeDecodeError:  # not text after all (a weights file named .lock)
            dst.write_bytes(src.read_bytes())
            return
        dst.write_text(self.clean(text, src.suffix.lower()), encoding="utf-8", newline="\n")
