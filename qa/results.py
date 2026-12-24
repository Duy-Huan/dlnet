"""The machine-readable result of a QA run (`results.json`) and the one place that decides *stable*.

Everything that writes or reads `qa/reports/<version>/results.json` goes through this module: the
matrix and stress runners (rows), `qa/release_qa.py` (stages, host facts, the verdict) and
`qa/compare.py`-style tools. Standard library only.

Schema (`SCHEMA`, version 1) - one JSON object:

    schema        1
    run           id, level, started, finished (UTC ISO 8601), qa_commit (git of the QA tools),
                  product_version, product_build (rpm version-release), previous_version (or null),
                  host {os, kernel, cpus, memory_gb, gpu}, seed (sampling seed or null)
    stages        [{name, state, seconds, reason, log}]  in run order
    rows          [{id, stage, state, seconds, reason}]
    verdict       {state: "stable" | "not stable", missing: [text]}   (see `verdict`)

`state` is one of STATES. BLOCKED means the environment, not the product, stopped the row (proved by
a probe outside DLNet); it is never counted as PASS. NOT RUN is a human step. No field holds a user
name, host name, home folder, e-mail address, token or LAN address: `Scrubber` removes them from every
text before it is written.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA = 1
PASS, FAIL, SKIPPED, BLOCKED, NOT_RUN = "PASS", "FAIL", "SKIPPED", "BLOCKED", "NOT RUN"
STATES = (PASS, FAIL, SKIPPED, BLOCKED, NOT_RUN)
# the states a runner prints besides these map onto them (PENDING feature rows are SKIPPED with the reason)
STAGES = ("update", "checklist", "matrix", "regression", "stress", "gpu", "agent", "report")
# stages that must have run and passed before a version may be called stable
REQUIRED_STAGES = ("checklist", "matrix", "regression", "stress", "gpu", "agent")
LONG_STRESS_ROWS = ("S2", "S8")


@dataclass
class Row:
    id: str
    state: str
    seconds: float = 0.0
    reason: str = ""
    stage: str = ""
    metrics: dict = field(default_factory=dict)  # optional: measured values (stress rows)


@dataclass
class Stage:
    name: str
    state: str = NOT_RUN
    seconds: float = 0.0
    reason: str = ""
    log: str = ""


@dataclass
class Run:
    id: str = ""
    level: str = "quick"
    started: str = ""
    finished: str = ""
    qa_commit: str = ""
    product_version: str = ""
    product_build: str = ""
    previous_version: str | None = None
    host: dict = field(default_factory=dict)
    seed: int | None = None


# ------------------------------------------------------------------ privacy


class Scrubber:
    """Removes what must not reach a report: names, home folders, e-mail, tokens, LAN addresses."""

    PATTERNS = (
        (re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"), "<email>"),
        (re.compile(r"\b(gh[pousr]_|github_pat_|sk-|xox[bp]-)[A-Za-z0-9_-]{10,}"), "<token>"),
        (re.compile(r"(?i)\b(bearer|token)[ =:]+[A-Za-z0-9._~+/-]{16,}"), r"\1 <token>"),
        # a private IPv4 address has FOUR octets; "10.2.1" is a version number
        (re.compile(r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d]|\.\d)"), "<lan-address>"),
        (re.compile(r"/(?:var/)?home/[^/\s\"'`:]+"), "<home>"),
        (re.compile(r"/Users/[^/\s\"'`:]+"), "<home>"),
    )  # fmt: skip

    def __init__(self, *private: str):
        """`private`: literal strings to remove too (user name, host name, home path of host/target)."""
        terms = {p for p in private if p and len(p) >= 3 and p not in ("root", "tmp", "home")}
        self.terms = sorted(terms, key=len, reverse=True)

    def __call__(self, text: str) -> str:
        for pat, rep in self.PATTERNS:  # shapes first (an e-mail address, a home path) ...
            text = pat.sub(rep, text)
        for (
            term
        ) in self.terms:  # ... then the literal names, as whole words only ("win" is not "window")
            text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", "<private>", text)
        return text

    @classmethod
    def for_this_host(cls, *extra: str) -> Scrubber:
        import getpass
        import socket

        names = [os.environ.get("USER", ""), os.environ.get("LOGNAME", ""), str(Path.home())]
        with contextlib.suppress(Exception):  # no passwd entry in some containers
            names.append(getpass.getuser())
        names.append(socket.gethostname())
        return cls(*names, *extra)


def private_hits(text: str, *private: str) -> list[str]:
    """What a text still contains that the scrubber is meant to remove (used by the tests and the
    report stage as a last check before a file is written)."""
    again = Scrubber(*private)(text)
    return [] if again == text else ["private data"]


# ------------------------------------------------------------------ host facts


def host_facts(
    os_release: str = "",
    cpus: int | None = None,
    mem_kb: int = 0,
    gpu: str = "",
    non_root: bool = True,
) -> dict:
    """OS name and version, kernel release, CPU count, memory and GPU model; nothing that names a
    person or a machine. `os_release` is the text of /etc/os-release of the machine that is tested."""
    fields = dict(
        m.groups() for m in re.finditer(r'^(\w+)="?([^"\n]*)"?$', os_release, re.MULTILINE)
    )
    return {
        "os": (fields.get("PRETTY_NAME") or fields.get("NAME") or platform.system()).strip(),
        "kernel": platform.release().split("-")[0],
        "cpus": cpus if cpus is not None else (os.cpu_count() or 0),
        "memory_gb": round(mem_kb / 1048576, 1) if mem_kb else 0,
        "gpu": gpu.strip() or "none",
        "account": "non-root" if non_root else "root",  # never the name
    }


# ------------------------------------------------------------------ the document


def make_doc(run: Run, stages: list[Stage], rows: list[Row]) -> dict:
    doc = {
        "schema": SCHEMA,
        "run": asdict(run),
        "stages": [asdict(s) for s in stages],
        "rows": [asdict(r) for r in rows],
    }
    doc["verdict"] = verdict(doc)
    return doc


def validate(doc: dict) -> list[str]:
    """Problems with a results document (empty list = valid). Used by the tests and by `compare`."""
    bad: list[str] = []
    if doc.get("schema") != SCHEMA:
        bad.append(f"schema must be {SCHEMA}")
    for key in ("run", "stages", "rows", "verdict"):
        if key not in doc:
            bad.append(f"missing key {key!r}")
    if bad:
        return bad
    for key in Run.__dataclass_fields__:
        if key not in doc["run"]:
            bad.append(f"run.{key} missing")
    for host_key in ("os", "kernel", "cpus", "memory_gb", "gpu", "account"):
        if host_key not in doc["run"].get("host", {}):
            bad.append(f"run.host.{host_key} missing")
    for kind, items, fields in (
        ("stage", doc["stages"], ("name", "state", "seconds", "reason", "log")),
        ("row", doc["rows"], ("id", "state", "seconds", "reason", "stage")),
    ):
        for it in items:
            for f in fields:
                if f not in it:
                    bad.append(f"{kind} {it.get('id', it.get('name', '?'))}: {f} missing")
            if it.get("state") not in STATES:
                bad.append(f"{kind} {it.get('id', it.get('name', '?'))}: state {it.get('state')!r}")
    ids = [r["id"] for r in doc["rows"] if "id" in r]
    if len(ids) != len(set(ids)):
        bad.append("duplicate row ids")
    return bad


def write(path: Path, doc: dict, scrub: Scrubber) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(scrub(json.dumps(doc, indent=1, sort_keys=False)) + "\n", encoding="utf-8")


def read(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    problems = validate(doc)
    if problems:
        raise ValueError(f"{path}: not a valid results.json: {'; '.join(problems[:5])}")
    return doc


def stage_state(rows: list[Row]) -> str:
    """The state of a stage from its rows: FAIL beats BLOCKED beats PASS; no row that ran = SKIPPED."""
    states = {r.state for r in rows}
    if FAIL in states:
        return FAIL
    if BLOCKED in states:
        return BLOCKED
    if PASS in states:
        return PASS
    return SKIPPED if states else NOT_RUN


# ------------------------------------------------------------------ the verdict (the only rule)


def verdict(doc: dict) -> dict:
    """`stable` only if: no row FAIL, no row BLOCKED, every required stage passed, and the long
    stress rows (S2, S8) ran and passed. Otherwise `not stable` and the list of what is missing.

    This is the single place the rule lives. It has no parameters and no command-line option.
    """
    missing: list[str] = []
    rows = doc["rows"]
    for r in rows:
        if r["state"] == FAIL:
            missing.append(f"FAIL: {r['id']}")
    for r in rows:
        if r["state"] == BLOCKED:
            missing.append(f"BLOCKED (environment, run again): {r['id']}")
    by_stage = {s["name"]: s for s in doc["stages"]}
    for st in doc["stages"]:  # an update that failed or was blocked counts, a skipped one does not
        if st["name"] not in REQUIRED_STAGES and st["state"] in (FAIL, BLOCKED):
            missing.append(f"stage {st['name']}: {st['state']} ({st['reason'] or 'no reason'})")
    for name in REQUIRED_STAGES:
        st = by_stage.get(name)
        if st is None or st["state"] != PASS:
            state = st["state"] if st else NOT_RUN
            missing.append(f"stage {name}: {state} ({(st or {}).get('reason') or 'did not run'})")
    by_id = {r["id"]: r for r in rows}
    for sid in LONG_STRESS_ROWS:
        row = by_id.get(sid)
        if row is None or row["state"] != PASS:
            missing.append(f"long stress row {sid}: {row['state'] if row else NOT_RUN} (must pass)")
    return {"state": "not stable" if missing else "stable", "missing": missing}
