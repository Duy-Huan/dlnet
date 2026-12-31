"""Where the numbers of a suite or a benchmark come from: are its files still the ones that were trained on,
and which commands make the table again.

`of_suite` and `of_benchmark_files` compare the sha256 kept at training time with the files of today,
`{what: "same" | "changed" | "missing"}`; `dlnet/claims.py` turns that into words."""

from __future__ import annotations

import re
import shlex
from functools import lru_cache
from pathlib import Path

from . import benchmark_model as bm
from . import sr_start
from .project.manifest import sha256_file
from .service import ServiceError
from .trials import _read


@lru_cache(maxsize=512)
def _sha(path: str, when: int, size: int) -> str:
    return sha256_file(path)


def sha(path: Path) -> str | None:
    """The sha256 of a file, read again only when it was written since; None when it is not there. The
    dashboard asks for the page every few seconds and a scene has 100 MB."""
    if not path.is_file():
        return None
    st = path.stat()
    return _sha(str(path), st.st_mtime_ns, st.st_size)


def _now(ws, file: str | None) -> str | None:
    """The sha256 of a file of the workspace; None when it is gone or this process may not read it."""
    try:
        return sha(ws.path(file)) if file else None
    except ServiceError:
        return None


def _state(pairs: list[tuple[str | None, str | None]]) -> str:
    """Of `(before, now)` pairs."""
    if any(now is None for _, now in pairs):
        return "missing"
    return "changed" if any(before != now for before, now in pairs) else "same"


def network(ws, ref: str, before: dict[str, str]) -> str:
    """Your file and every file it imports against `{relative path: sha256}` of the training."""
    try:
        path, _ = bm.parse_ref(ref, ws.root)
        now = bm.local_files(path)
    except ServiceError:
        return "missing"
    return _state([(before.get(rel), sha(now[rel]) if rel in now else None) for rel in {*before, *now}])  # fmt: skip


def _yours(bench, name: str) -> list[dict]:
    """The nets of a benchmark that are yours, with what was copied of them."""
    state = _read(bench.dir / name / "state.json") or {"nets": []}
    return [n for n in state["nets"] if n["kind"] == "yours"]


def of_suite(suites, spec: dict, cells: list[dict]) -> dict[str, str]:
    """The scenes and your networks; what no finished cell has used is not compared."""
    ws, out = suites.ws, {}
    done = [c for c in cells if c["result"]]
    for s in spec["scenes"]:
        made = [c["result"]["about"].get("made_of") for c in done if c["scene"] == s["name"]]
        if made and made[0]:
            files = {"data": s["file"], "gt": s.get("gt")}
            before = made[0]["data"]
            out[f"scene {s['name']}"] = _state([(before[k], _now(ws, files.get(k))) for k in before])  # fmt: skip
    for m in spec["models"]:
        what = f"{Path(m['file'].rpartition(':')[0]).name}:{m['file'].rpartition(':')[2]}"
        used = [n for c in done for n in _yours(suites.bench, c["benchmark"] or "") if n["name"] == what]  # fmt: skip
        if used:
            out[f"network {m['file']}"] = network(ws, m["file"], used[0]["user"]["files"])
    return out


def of_benchmark_files(bench, state: dict) -> dict[str, str]:
    """The data of one benchmark, and your networks where they lie in `models/` (a benchmark keeps the name of
    the file and not its folder; a file that is somewhere else is not compared)."""
    ws = bench.ws
    files = {"data": state["data"], "gt": state["hparams"].get("gt")}
    out = {f"data {state['data']}": _state([(v, _now(ws, files.get(k))) for k, v in state["data_sha256"].items()])}  # fmt: skip
    for n in state["nets"]:
        ref = f"models/{n['name']}"
        if n["kind"] == "yours" and (ws.root / ref.rpartition(":")[0]).is_file():
            out[f"network {ref}"] = network(ws, ref, n["user"]["files"])
    return out


# ------------------------------------------------------------------ the commands


def _command(*parts: str) -> str:
    return " ".join(p if re.fullmatch(r"[\w./:=+,@%-]+", p) else shlex.quote(p) for p in parts)


def suite_commands(name: str, suffix: str = ".yaml") -> list[str]:
    """`suffix`: the kind of the suite file as it was given."""
    file = f"{name}{suffix}"
    return [_command("dlnet", "benchmark", "suite", what, arg)
            for what, arg in (("check", file), ("run", file), ("export", name))]  # fmt: skip


def benchmark_commands(state: dict, root: Path) -> list[str]:
    """The command of a benchmark from its settings (`root`: the workspace); a cell of a suite is made by it."""
    first = Path(state["reference"]["package"]).parts
    if first[0] == "benchmarks":
        kept = next((root / "benchmarks" / first[1]).glob("given.*"), Path("given.yaml"))
        return suite_commands(first[1], kept.suffix)
    parts = ["dlnet", "benchmark"]
    against: list[str] = []
    for n in state["nets"]:
        if n["kind"] == "yours":
            parts += ["--model", f"models/{n['name']}"]
            call = n["name"].rpartition(":")[2]
            for k, v in n["args"].items():
                parts += ["--model-arg", f"{call}:{k}={v}"]
        elif n["kind"] == "baseline":
            package = Path(n["source"])
            run = package.parent
            has_board = (root / run / "leaderboard.json").is_file()
            against.append(run.as_posix() if has_board else package.as_posix())
    for a in dict.fromkeys(against):
        parts += ["--against", a]
    parts += ["--data", state["data"], "--seeds", str(len(state["seeds"]))]
    for k, v in state["hparams"].items():
        parts += [f"--{k.replace('_', '-')}", str(v)]
    fixed = next((n for n in state["nets"] if n["kind"] == "yours" and (n["lr_how"] or "").startswith("fixed")), None)  # fmt: skip
    if fixed:
        parts += ["--lr", f"{fixed['lr']:g}"]
    if any((n["lr_how"] or "").startswith("recipe") for n in state["nets"]):
        parts.append("--no-tune")
    else:
        parts += ["--lr-grid", ",".join(f"{x:g}" for x in state["grid"])]
    if "sr_base" in state:
        parts += ["--sr-base", (state["sr_base"] or {}).get("kind", sr_start.BICUBIC)]
    return [_command(*parts, "--run-name", state["id"])]
