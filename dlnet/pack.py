"""`dlnet pack`: one folder (and zip) that a committee or a reviewer can check with one command (v2.17.0).

    dlnet pack runs/indian_pines --out pack/ip --zip         a design run (any plugin)
    dlnet pack ab-top1_mlp-38fdb32e --out pack/ablation      a study of the workspace (`dlnet study`)
    dlnet pack E012 --out pack/e012                          an experiment of a research project
    dlnet pack verify pack/ip [--data cube.mat --data gt.mat] [--quick]

What the pack holds (every file is listed with its sha256 in `MANIFEST.sha256.json`, the format of
`manifest.py`; `pack.json` describes the rest):

    REPRODUCE.md, reproduce.py, tools/   how to check it, for a person without DLNet
    pack.json                            kind, data hashes, split, units (package, flags, seeds,
                                         stored scores, environment, seconds), replay of a design
    run/ | packages/ + study/ | project/ the source: the run folder, the packages of a study, or the
                                         code, configs, logs and runs of an experiment
    units/<id>/model.pt, preprocess.json the weights of every trained unit
    protocol/                            split indices, data card, protocol and seeds
    results/                             results with statistics, tables
    data/DATA.json (+ files with --with-data)   hashes, shape, how to load; no raw data otherwise
    environment/                         Python, torch build, CUDA, DLNet and every installed version, git
    MODULES.md, modules.json, CITATION.bib   the library modules used: source, licence, cross-check

Nothing private leaves: `pack_private.py` takes out home folders, user names, tokens, MLflow
addresses and e-mails, and the pack is refused when any is left. See `pack_verify.py` for the checks
and the tolerance rules.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import manifest, pack_verify, service, view
from .core import SAMPLES
from .pack_private import Private, is_text
from .service import ServiceError
from .study_motifs import package_in

TOOLS = ("manifest.py", "pack_verify.py")
DLNET_URL = "https://github.com/Duy-Huan/DLNet"  # public text DLNet writes: never taken out
# written from the library's own data (catalog, THIRD_PARTY.md): the name of an author in them is
# public, even when it is also the git user.name of this machine
LIBRARY_FILES = ("CITATION.bib", "MODULES.md", "modules.json")
USER_CODE_LICENCE = "not known to DLNet"
USER_CODE_NOTICE = (
    "NOTE: the pack holds your network's files as they were trained; their licence is not known "
    "to DLNet (none was invented): add one before you share the pack"
)
SKIP_NAMES = {"__pycache__", ".git", ".ipynb_checkpoints"}
SKIP_SUFFIX = {".pyc", ".tmp", ".part"}
SKIP_FILES = {"last.pt"}  # the checkpoint of an interrupted run: optimizer state, not a result
WEIGHTS = ("model.pt", "preprocess.json")
RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
            *(f"lpt{i}" for i in range(1, 10))}  # fmt: skip
BAD_CHARS = set('<>:"|?*\\') | {chr(i) for i in range(32)}
MAX_PATH = 200  # a path inside the pack; Windows stops at 260 with the folder it is extracted to
FLAG_OF = {"target": "--target", "x_key": "--x-key", "y_key": "--y-key", "cube_key": "--cube-key",
           "gt_key": "--gt-key", "gt": "--gt"}  # fmt: skip


def _bad(text: str, error_id: str = "E-ARGS-INVALID") -> ServiceError:
    return ServiceError(text, error_id=error_id)


# ------------------------------------------------------------------ safe names and zip


def portable(rel: str) -> str | None:
    """Why `rel` (a path inside a pack) cannot be extracted on Windows, or None."""
    for part in rel.split("/"):
        if not part or part in (".", ".."):
            return f"{rel!r} has an empty or relative part"
        if BAD_CHARS & set(part):
            return f"{rel!r}: {part!r} has a character Windows does not allow ({':'} < > | ? * \\)"
        if part[-1] in ". ":
            return f"{rel!r}: {part!r} ends with a dot or a space"
        if part.split(".")[0].lower() in RESERVED:
            return f"{rel!r}: {part!r} is a reserved Windows name"
    if len(rel) > MAX_PATH:
        return f"{rel!r} is {len(rel)} characters long (the limit is {MAX_PATH})"
    return None


def check_portable(folder: Path) -> None:
    """Refuse a pack that would not open on Windows or on a case-insensitive disk."""
    seen: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder).as_posix()
        if path.is_symlink():
            raise _bad(f"{rel} is a symbolic link: a pack holds plain files only")
        why = portable(rel)
        if why:
            raise _bad(f"the pack cannot be opened on Windows: {why}")
        if rel.lower() in seen:
            raise _bad(f"{rel} and {seen[rel.lower()]} differ only in upper/lower case")
        seen[rel.lower()] = rel


def make_zip(folder: Path, target: Path) -> Path:
    """`target` (a .zip) holding `folder` as one top-level folder; names sorted, dates fixed, so
    the same pack always gives the same bytes."""
    top = folder.name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(
                f"{top}/{path.relative_to(folder).as_posix()}", date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (stat.S_IFREG | (0o755 if path.suffix == ".py" else 0o644)) << 16
            zf.writestr(info, path.read_bytes())
    return target


def safe_extract(archive: Path, dest: Path) -> Path:
    """Extract a pack zip into `dest`; returns the pack folder. Refuses a name that leaves `dest`
    (absolute, `..`, drive letter), a symbolic link, a name Windows cannot hold and a zip with more
    than one top-level folder."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        tops = set()
        for info in zf.infolist():
            name = info.filename
            parts = name.replace("\\", "/").split("/")
            if name.startswith(("/", "\\")) or ".." in parts or (parts[0][1:2] == ":"):
                raise _bad(f"{archive.name}: {name!r} would leave the folder it is extracted to")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise _bad(f"{archive.name}: {name!r} is a symbolic link")
            tops.add(parts[0])
            target = (dest / name).resolve()
            if dest != target and dest not in target.parents:  # pragma: no cover - defence in depth
                raise _bad(f"{archive.name}: {name!r} would leave the folder it is extracted to")
        if len(tops) != 1:
            raise _bad(f"{archive.name} is not a pack: it must hold one top-level folder")
        zf.extractall(dest)
    return dest / tops.pop()


# ------------------------------------------------------------------ copying


def copy_tree(
    src: Path,
    dst: Path,
    private: Private,
    skip_dirs: tuple[str, ...] = (),
    verbatim: frozenset[str] = frozenset(),
) -> int:
    """Copy `src` to `dst` (text cleaned by `private`, except the `verbatim` files: the user's own
    code is never edited); no links, caches or checkpoints. Returns the number of files."""
    count = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if (
            path.is_symlink()
            or not path.is_file()
            or SKIP_NAMES & set(rel.parts)
            or path.suffix in SKIP_SUFFIX
            or path.name in SKIP_FILES
            or any(rel.parts[: len(d.split("/"))] == tuple(d.split("/")) for d in skip_dirs)
        ):
            continue
        if rel.as_posix() in verbatim:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst / rel)
        else:
            private.copy(path, dst / rel)
        count += 1
    return count


def _pictures(with_data: bool) -> tuple[str, ...]:
    """The folder of the pictures (dlnet/view.py) when it stays out of the pack: the truth in it is a part of
    the data."""
    return () if with_data else (view.FOLDER,)


def _read(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ data


def describe(path: Path) -> dict:
    """Name, sha256, size and shape of a data file, and how to load it."""
    info: dict[str, Any] = {"name": path.name, "sha256": pack_verify._sha256(path),
                            "bytes": path.stat().st_size}  # fmt: skip
    suffix = path.suffix.lower()
    try:
        if suffix in (".csv", ".tsv"):
            from . import core

            how = core.table_format(path)
            header = [str(c) for c in core.read_table(path, nrows=0).columns]
            with open(path, encoding=how.get("encoding", "utf-8"), errors="replace") as fh:
                rows = sum(1 for line in fh if line.strip()) - 1
            info["shape"] = {"rows": rows, "columns": header}
            args = "".join(f", {key}={value!r}" for key, value in how.items())
            info["load"] = f"pandas.read_csv({path.name!r}{args})"
        elif suffix in (".npz", ".npy"):
            import numpy as np

            if suffix == ".npy":
                array = np.load(path, allow_pickle=False, mmap_mode="r")
                info["shape"] = {"array": [list(array.shape), str(array.dtype)]}
            else:
                with np.load(path, allow_pickle=False) as arrays:
                    info["shape"] = {k: [list(arrays[k].shape), str(arrays[k].dtype)]
                                     for k in arrays.files}  # fmt: skip
            info["load"] = f"numpy.load({path.name!r}, allow_pickle=False)"
        elif suffix == ".mat":
            from scipy.io import whosmat

            info["shape"] = {name: [list(shape), kind] for name, shape, kind in whosmat(path)}
            info["load"] = f"scipy.io.loadmat({path.name!r})"
    except Exception as exc:  # noqa: BLE001 - a file that cannot be described is still hashed
        info["shape_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _pick(options: list[Path], want: str | None, taken: Iterable[Path] = ()) -> Path | None:
    """The file of `options` with the sha256 `want`; when none has it (or the run stored none) the
    first one that is not `taken` by another role (a cube and a ground truth can share a name)."""
    files = [o.resolve() for o in options if o.is_file()]
    match = next((f for f in files if pack_verify._sha256(f) == want), None) if want else None
    return match or next((f for f in files if f not in taken), files[0] if files else None)


def _asked(given: list[Path], name: str, role: str, made_with: dict | None) -> list[Path]:
    """The `--data` files (or files of `--data` folders) called `name`, without those that the hashes
    the run stored give to another role."""
    files = [g for g in given if g.name == name] + [g / name for g in given if g.is_dir()]
    known = made_with or {}
    others = {sha for r, sha in known.items() if sha and r != role and sha != known.get(role)}
    return [f for f in files if f.is_file() and not (others and pack_verify._sha256(f) in others)]


def find_files(
    names: dict[str, str],
    given: list[Path],
    bases: list[Path],
    made_with: dict | None = None,
    look: Path | None = None,
) -> dict[str, Path]:
    """The file for each role (`{role: file name}`): among the `--data` files by name, else in
    `bases` (the places the run could have read it from), else anywhere below `look`; of several
    files with that name the one whose sha256 the run stored (`made_with`). `ServiceError` for a
    missing one."""
    found: dict[str, Path] = {}
    for role, name in names.items():
        want = (made_with or {}).get(role)
        asked = _asked(given, name, role, made_with)
        hit = _pick(asked or [b / name for b in bases], want, found.values())
        if asked:  # a file you name decides, also when it is the wrong one (then it is refused)
            look = None
        if hit is None and len(names) == 1 and len(given) == 1 and given[0].is_file():
            hit = given[0]  # one file wanted, one given: renamed since
        if look is not None and (hit is None or (want and pack_verify._sha256(hit) != want)):
            deep = sorted(p for p in look.rglob("*") if p.name == name and p.is_file())
            if want:
                deep = [p for p in deep if pack_verify._sha256(p) == want]
            if hit is None and len(deep) > 1 and not want:
                raise _bad(
                    f"{len(deep)} files are called {name} ({role}) below {look} and the run did not "
                    "store which one it read: pass it with --data FILE",
                    "E-DATA-MISSING",
                )
            hit = deep[0] if deep else hit
        if hit is None:
            raise _bad(
                f"the data file {name} ({role}) was not found: pass it with --data FILE (a "
                "pack stores its hash, so it needs the file once)",
                "E-DATA-MISSING",
            )
        found[role] = hit.resolve()
    return found


def _the_same(row: dict, path: Path, sha256: str | None) -> dict:
    """`row` (of `describe`), refused when the results were made with another version of the file
    (`sha256`: what the run stored; None when it stored nothing)."""
    if sha256 and row["sha256"] != sha256:
        raise _bad(
            f"{path} is not the file the results were made with: its sha256 is {row['sha256'][:16]}..., "
            f"the run used {sha256[:16]}.... Pass the original with --data FILE, or run it again on this file",
            "E-DATA-MISSING",
        )
    return row


def data_entries(
    found: dict[str, Path], out: Path, with_data: bool, made_with: dict | None = None
) -> list[dict]:
    """The `data` list of `pack.json`; the files are copied only with `--with-data`. `made_with`:
    the sha256 per role that the run stored (runs of 2.19.0 or later)."""
    rows: list[dict] = []
    held: dict[str, Path] = {}  # name in data/ -> file: a cube and a ground truth can share a name
    for role, path in found.items():
        same = _the_same(describe(path), path, (made_with or {}).get(role))
        row = {**same, "role": role, "key": role, "included": None}
        if with_data:
            rel = path.name if held.get(path.name, path) == path else f"{role}/{path.name}"
            held[rel] = path
            target = out / "data" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            row["included"] = f"data/{rel}"
        rows.append(row)
    return rows


# ------------------------------------------------------------------ environment, modules, bibtex


def environment() -> dict:
    """Python, platform, torch build, CUDA, DLNet and every installed distribution (no paths,
    no host or user name)."""
    from importlib import metadata

    from . import __version__

    env: dict[str, Any] = {"python": sys.version.split()[0], "implementation": platform.python_implementation(),
                           "platform": platform.platform(), "machine": platform.machine(),
                           "cpu_count": os.cpu_count(), "dlnet": __version__}  # fmt: skip
    try:
        import torch

        env["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(),
                        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}  # fmt: skip
    except ImportError:  # pragma: no cover - a pack is built where torch runs
        env["torch"] = None
    dists = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata["Name"]}
    env["packages"] = dict(sorted(dists.items(), key=lambda kv: kv[0].lower()))
    return env


def git_info(folder: Path) -> dict:
    """`{git, commit, dirty}` of the repository of `folder` (`git: false` outside one)."""
    from .project import runinfo

    if _in_bare_repository(folder):
        return {"git": False, "commit": "", "dirty": True}
    return runinfo.git_state(folder)


def _in_bare_repository(folder: Path) -> bool:
    """True when git would take plain files (`HEAD`, `config`, `objects/`, `refs/`) around `folder` for a
    repository. No code is kept like that, but a client of the server can write such files into the
    workspace, and the `config` of a repository names commands that `git status` runs."""
    for d in (folder, *folder.parents):
        if (d / ".git").exists():
            return False
        if (d / "HEAD").exists() and (d / "objects").is_dir():
            return True
    return False


def ops_of(packages: list[Path]) -> list[str]:
    """The zoo ops used by the networks of these package folders (their `config.yaml` specs)."""
    from .zoo import space

    names: set[str] = set()
    for pkg in packages:
        spec = ((_read(pkg / "config.yaml") or {}).get("arch") or {}).get("spec")
        if spec:
            names |= {n["op"] for _, n in space.walk(spec) if isinstance(n, dict) and "op" in n}
    return sorted(names)


def licence_class(licence: str | None) -> str:
    """`non-commercial`, `missing` (no licence file upstream or not recorded) or `ok`."""
    low = (licence or "").lower()
    if "non-commercial" in low or "noncommercial" in low:
        return "non-commercial"
    if not low or low.startswith(("none", "not recorded")):
        return "missing"
    return "ok"


def modules_used(packages: list[Path]) -> list[dict]:
    """One row per op the networks use: source, licence, class and the cross-check."""
    from .toolbox import crosscheck
    from .zoo import catalog
    from .zoo.core import COMBINATORS, OPS

    rows = []
    for name in ops_of(packages):
        if name in COMBINATORS:  # structure of DLNet's grammar, not a library module
            continue
        if name not in OPS:  # an op written by a newer DLNet
            rows.append(
                {
                    "op": name,
                    "source": "",
                    "licence": None,
                    "licence_class": "missing",
                    "cross_check": "unknown op in this DLNet",
                    "evidence": "",
                }
            )
            continue
        entry, check = catalog.entry(name), crosscheck.status_of(name)
        rows.append({"op": name, "source": entry["source"], "licence": entry["licence"],
                     "licence_class": licence_class(entry["licence"]),
                     "cross_check": check["status"], "evidence": check["evidence"]})  # fmt: skip
    return rows


def licence_notice(rows: list[dict]) -> str:
    """The sentence for the top of the pack's documents ('' when every licence is fine)."""
    parts = []
    for cls, words in (
        (
            "non-commercial",
            (
                "a NON-COMMERCIAL licence (the pack and the networks "
                "may not be used commercially without asking the owner)"
            ),
        ),
        (
            "missing",
            (
                "NO upstream licence file or none recorded (written from the paper, "
                "not copied; ask the owner before redistributing)"
            ),
        ),
    ):
        ops = [r["op"] for r in rows if r["licence_class"] == cls]
        if ops:
            parts.append(f"{len(ops)} module(s) have {words}: {', '.join(ops)}.")
    return "LICENCE NOTICE: " + " ".join(parts) if parts else ""


def bibtex(rows: list[dict]) -> str:
    """BibTeX for DLNet and for every distinct source of the modules used."""
    from . import __version__
    from .zoo import catalog

    year = time.strftime("%Y", time.gmtime())
    out = [
        (
            f"@software{{dlnet,\n  title = {{DLNet: design deep learning baselines from data}},\n"
            f"  author = {{{{DLNet contributors}}}},\n  version = {{{__version__}}},\n  year = {{{year}}},\n"
            "  url = {" + DLNET_URL + "}\n}\n"
        )
    ]
    by_source: dict[str, dict] = {}
    for row in rows:
        source = row["source"]
        if source:
            head = catalog.source_key(source) or re.split(r"[,(]", source)[0].strip()
            key = re.sub(r"[^A-Za-z0-9]+", "_", head.lower()).strip("_")[:60]
            by_source.setdefault(key, {"source": source, "head": head, "ops": []})["ops"].append(
                row["op"]
            )
    for key, one in by_source.items():
        repo = re.match(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", one["source"])
        arxiv = re.search(r"arXiv:\s?(\d{4}\.\d{4,5})", one["source"])
        url = (
            f"https://github.com/{repo.group(1)}"
            if repo
            else f"https://arxiv.org/abs/{arxiv.group(1)}"
            if arxiv
            else ""
        )
        title = one["head"] if repo else one["source"]
        ops = ", ".join(f"`{o}`" for o in one["ops"])
        out.append(
            f"@misc{{{key},\n  title = {{{title.replace('{', '(').replace('}', ')')}}},\n"
            + (f"  url = {{{url}}},\n" if url else "")
            + f"  note = {{used in this pack through the DLNet op(s) {ops}}}\n}}\n"
        )
    return "\n".join(out)


def modules_md(rows: list[dict], notice: str) -> str:
    lines = ["# Modules used", ""]
    if notice:
        lines += [f"**{notice}**", ""]
    lines += [
        (
            "Every library module the networks of this pack are built from, with the place it was "
            "taken from, its licence and what was checked against the original "
            "(`dlnet/data/crosscheck.json`, `THIRD_PARTY.md` of DLNet)."
        ),
        "",
        "| op | source | licence | cross-check |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| `{r['op']}` | {r['source'] or '-'} | {r['licence'] or 'unknown'} | {r['cross_check']} |"
        for r in rows
    ] or ["| (none: the networks use no zoo module) | | | |"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ a package and its splits


def supports(pkg: Path) -> bool:
    """True when the package's `core.py` has the `DLNET_PACK` hooks (exported by 2.17.0 or later)."""
    core = pkg / "core.py"
    return core.is_file() and "DLNET_PACK" in core.read_text(encoding="utf-8")


def package_flags(pkg: Path, hparams: dict) -> list[str]:
    """`train.py` flags (with `{data}` / `{gt}` for the files) for `hparams` of a run or trial:
    only the flags this package's `train.py` knows."""
    text = (pkg / "train.py").read_text(encoding="utf-8")
    flags = ["--data", "{data}"]
    for key, flag in FLAG_OF.items():
        value = hparams.get(key)
        if value and flag in text:
            flags += [flag, "{gt}" if key == "gt" else str(value)]
    return flags


def _checked(pkg: Path) -> Path:
    """`pkg`, refused when it was changed after its export: the pack runs its `train.py`. A package
    without a manifest (an old one) is only taken from a person at a terminal."""
    if (pkg / manifest.NAME).exists() or not service.at_terminal():
        manifest.verify(pkg)
    return pkg


def _learned_names(pkg: Path) -> list[str]:
    """The column and class names a package needs again to score its weights (`preprocess.json`)."""
    meta = _read(pkg / "preprocess.json") or {}
    columns = (meta.get("preprocess") or {}).get("columns") or []
    return [str(x) for x in [*(meta.get("classes") or []), *columns]]


def split_of(pkg: Path, flags: list[str], paths: dict[str, Path]) -> dict | None:
    """The split a package builds from the data (`{unit, train, val, test}`), or None when the
    package or its data kind cannot say."""
    if not supports(pkg):
        return None
    with tempfile.TemporaryDirectory(prefix="dlnet-split-") as tmp:
        work, out = Path(tmp) / "pkg", Path(tmp) / "split.json"
        shutil.copytree(pkg, work)
        run = subprocess.run(
            [*pack_verify.python_cmd(), "train.py", *pack_verify.fill_flags(flags, paths, "cpu")],
            cwd=work,
            env=pack_verify.child_env({"DLNET_PACK": f"splits:{out}"}),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if run.returncode != 0 or not out.is_file():
            tail = (run.stderr or run.stdout).strip().splitlines()[-3:]
            raise _bad(
                f"{pkg.name}: could not build the split from the data: {' | '.join(tail)}",
                "E-PACKAGE-INVALID",
            )
        doc = json.loads(out.read_text(encoding="utf-8"))
    return None if doc.get("unit") is None else doc


def write_splits(
    out: Path, rel_pkg: str, flags: list[str], doc: dict | None, protocol: dict
) -> dict:
    """`protocol/splits.json` and the `splits` entry of `pack.json`."""
    file = "protocol/splits.json"
    body = {
        "protocol": protocol,
        "unit": doc and doc["unit"],
        "indices": doc and {k: doc[k] for k in ("train", "val", "test")},
    }
    _write(out / file, body)
    return {"file": file, "package": rel_pkg, "flags": flags,
            "indices": body["indices"] and {k: len(v) for k, v in body["indices"].items()}}  # fmt: skip


# ------------------------------------------------------------------ the three kinds


def _seconds(folder: Path) -> float:
    from . import trials

    return round(float(trials.summarize(folder)["seconds"] or 0), 3)


def _stats(units: list[dict]) -> dict:
    """Mean and sample standard deviation of every stored number per group (one statistics: the
    one that sets the tolerance in `pack_verify`)."""
    groups: dict[str, list[dict]] = {}
    for u in units:
        groups.setdefault(u["group"], []).append(pack_verify.flatten(u["stored"]))
    out: dict[str, Any] = {}
    for group, rows in groups.items():
        out[group] = {"n": len(rows)}
        for key in rows[0]:
            values = [r[key] for r in rows if key in r]
            out[group][key] = {"mean": sum(values) / len(values),
                               "std": pack_verify.spread_of(values)}  # fmt: skip
    return out


def build_run(
    run: Path, out: Path, private: Private, given: list[Path], with_data: bool, ws_root: Path
) -> dict:
    """A design run: the folder, the data, the split of the top-1 package and the replay of the design."""
    board = _read(run / "leaderboard.json")
    if not isinstance(board, dict) or not board.get("top_k"):
        raise _bad(
            f"{run} has no leaderboard.json with a Top-K: is it a run folder of `dlnet design`?",
            "E-ARGS-INVALID",
        )
    values = board.get("replay") or {}
    source = (board.get("notebook") or {}).get("source") or {}
    raw = {
        "data": values.get("data") or source.get("data"),
        "gt": values.get("gt") or source.get("gt"),
    }
    names = {role: Path(str(n)).name for role, n in raw.items() if n}
    hparams = {k: values.get(k) or source.get(k) for k in FLAG_OF}
    warnings = private.keep([*names.values(), *(v for k, v in hparams.items() if k != "gt")])
    copy_tree(run, out / "run", private, skip_dirs=("reference/cache", *_pictures(with_data)))
    raw_parents = [
        p for n in raw.values() if n for p in (Path(str(n)).parent, ws_root / Path(str(n)).parent)
    ]
    made_with = (board.get("replay_info") or {}).get("data_sha256")
    bases = [*raw_parents, Path.cwd(), run.parent, run, ws_root, ws_root / "data"]
    found = find_files(names, given, bases, made_with, ws_root / "data")
    data = data_entries(found, out, with_data, made_with)
    top = _checked(package_in(run, board["top_k"][0]["name"]))
    flags = package_flags(top, hparams)
    protocol = _protocol(top, board, values)
    splits = write_splits(out, f"run/{top.name}", flags, split_of(top, flags, found), protocol)
    profile = run / "profile.json"
    if profile.is_file():
        private.copy(profile, out / "protocol" / "datacard.json")
    replay = _replay(board, values)
    summary = {"verdict": board.get("verdict"), "metric": board.get("metric"),
               "top_k": [{k: r.get(k) for k in ("rank", "name", "params", "val_mean", "val_std",
                                                 "test", "test_std", "n_runs", "roles")}
                         for r in board["top_k"]],
               "reference": board.get("reference"), "warnings": board.get("warnings"),
               "novelty": board.get("novelty")}  # fmt: skip
    if summary["novelty"] is None:
        del summary["novelty"]  # the `novelty` block (v2.16.0) is carried when it is there
    _write(out / "results" / "summary.json", summary)
    return {"name": run.name, "data": data, "splits": splits, "units": [], "replay": replay,
            "packages": sorted(p for p in (out / "run").glob("top*") if p.is_dir()),
            "protocol": protocol, "source_folders": [run], "git_from": run,
            "warnings": warnings}  # fmt: skip


def _protocol(pkg: Path, board: dict, values: dict) -> dict:
    cfg = _read(pkg / "config.yaml") or {}
    return {"plugin": cfg.get("plugin"), "task": cfg.get("task") or board.get("task"),
            "metric": board.get("metric"), "split_seed": cfg.get("split_seed"),
            "data": cfg.get("data"), "recipe": cfg.get("recipe"),
            "hyperparameters": cfg.get("hyperparameters"), "design_seed": values.get("seed"),
            "seeds": values.get("seeds"), "cv_splits": values.get("cv_splits"),
            "problem_spec": (_read(pkg.parent / "profile.json") or {}).get("problem_spec")}  # fmt: skip


def _replay(board: dict, values: dict) -> dict:
    """How to run the design again and what it gave: `argv` with `{data}`, `{gt}` and `{out}`."""
    from . import cli_schema
    from .mcp_schema import SR_SENSORS

    budget = board.get("budget") or {}
    reasons = []
    if not values:
        reasons.append("the run was made before DLNet 2.17.0, which stores no replay command")
    else:
        loaded = (board.get("replay_info") or {}).get("cache_loaded") or 0
        if loaded:
            reasons.append(
                f"it started from the cache of an earlier run in the same folder ({loaded} "
                "finished training(s)), which a new folder does not have"
            )
        if budget.get("mode") != "work":
            reasons.append(
                f"the budget is {budget.get('budget')!r}, a time budget: the search does "
                "not repeat; only an epoch budget (--budget 400ep) does"
            )
        for key, why in (
            ("advisor", "an AI advisor was used"),
            ("meta_store", "a meta store file was used"),
            ("extra_specs", "extra specs were used"),
            ("papers", "paper cards were trained"),
            ("msi_response", "a response file was used"),
            ("wavelengths", "a wavelength file was used"),
            ("split_file", "a split file was used"),
        ):
            sensor = key == "msi_response" and values.get(key) in SR_SENSORS  # a name, not a file
            if values.get(key) and not sensor:
                reasons.append(why + " (not part of the pack)")
    argv: list[str] = []
    if not reasons:
        form = {
            **values,
            "data": "{data}",
            "gt": "{gt}" if values.get("gt") else None,
            "out": "{out}",
            "device": None,
        }
        argv = cli_schema.argv("design", form)
    stored = []
    for row in board["top_k"]:
        stored.append({"name": row["name"], "numbers": pack_verify.candidate_numbers(row)})
    return {
        "replayable": not reasons,
        "reasons": reasons,
        "argv": argv,
        "budget": budget.get("budget"),
        "env": budget.get("env"),
        "seconds": budget.get("wall_seconds"),
        "stored": stored,
    }


def build_study(
    study: Path,
    out: Path,
    private: Private,
    given: list[Path],
    with_data: bool,
    ws_root: Path,
    kind: str = "study",
) -> dict:
    """A study (`dlnet study`) or a benchmark (`dlnet benchmark`, which runs on the same scheduler):
    its folder, one package per variant (net), the weights of every trial."""
    from . import trials as trials_mod

    bench = kind == "benchmark"
    state = _read(study / "state.json")
    doc = _read(study / ("benchmark.json" if bench else "study.json"))
    if not isinstance(state, dict) or doc is None:
        raise _bad(
            f"{study.name} is not a finished {kind}: it has no state.json and "
            + (
                f"benchmark.json (run `dlnet benchmark export {study.name}`)"
                if bench
                else "study.json (run `dlnet study ablate` again to finish it, or `dlnet study export`)"
            )
        )
    if bench and state.get("status") not in ("done", "failed"):
        raise _bad(f"benchmark {study.name} is not finished (status {state.get('status')!r})")
    asked = state.get("hparams") or {}
    needed = [Path(str(state.get("data") or "")).name, Path(str(asked.get("gt") or "")).name]
    needed += [str(asked.get(k) or "") for k in FLAG_OF if k != "gt"]
    for item in (i for i in state["items"] if i.get("trial")):
        needed += _learned_names(ws_root / "trials" / item["trial"] / "package")
    for net in state.get("nets", []):  # the files of your network import each other by name
        needed += (net.get("user") or {}).get("files") or []
    warnings = private.keep(needed)
    nets = "nets" if bench else "variants"
    copy_tree(study, out / kind, private, skip_dirs=(nets, *_pictures(with_data)))
    units: list[dict] = []
    packages: dict[str, Path] = {}
    names: dict[str, str] = {}
    views: dict[str, dict] = {}
    verbatim: set[str] = set()
    user_code: dict[str, dict] = {}
    bases: list[Path] = [Path.cwd(), ws_root, ws_root / "data"]
    for item in (i for i in state["items"] if i.get("trial")):
        tdir = ws_root / "trials" / item["trial"]
        trial, result = _read(tdir / "trial.json"), _read(tdir / "result.json")
        if bench:
            if not trial:
                raise _bad(
                    f"the trial {item['trial']} of benchmark {study.name} is not in the workspace"
                )
            done = trials_mod.summarize(tdir)
            views[item["trial"]] = {
                "status": trial.get("status"), "error": trial.get("error"), "final": done["final"],
                "best_val": done["best_val"], "seconds": done["seconds"],
                "epochs_done": done["epochs_done"],
            }  # fmt: skip
            if item.get("phase") != "eval":
                continue
            if (
                tdir / SAMPLES
            ).is_file():  # the table is built from it again (`Benchmarks._samples`)
                (out / kind / "samples").mkdir(exist_ok=True)
                shutil.copy2(tdir / SAMPLES, out / kind / "samples" / f"{item['trial']}.npz")
        if not trial or not result or trial.get("status") != "succeeded":
            continue
        names["data"] = Path(trial["data"]).name
        bases.append((ws_root / trial["data"]).parent)
        if trial["hparams"].get("gt"):
            names["gt"] = Path(trial["hparams"]["gt"]).name
            bases.append((ws_root / trial["hparams"]["gt"]).parent)
        variant = item["variant"]
        if variant not in packages:  # the package that trained: its files, without the weights
            packages[variant] = out / "packages" / variant
            mine = _user_files(tdir / "package") if bench else {}
            copy_tree(tdir / "package", packages[variant], private, verbatim=frozenset(mine))
            for name in (*WEIGHTS, "predictions.npy"):
                (packages[variant] / name).unlink(missing_ok=True)
            if mine:
                verbatim |= {f"packages/{variant}/{rel}" for rel in mine}
                user_code[variant] = {"files": mine, "digest": _user_digest(tdir / "package")}
        pkg = packages[variant]
        uid = f"u{len(units) + 1:04d}"
        held = (tdir / "package" / "model.pt").is_file() and supports(pkg)
        if held:
            (out / "units" / uid).mkdir(parents=True)
            shutil.copy2(tdir / "package" / "model.pt", out / "units" / uid / "model.pt")
            private.copy(
                tdir / "package" / "preprocess.json", out / "units" / uid / "preprocess.json"
            )
        hp = {k: v for k, v in trial["hparams"].items() if k != "device"}
        unit = {"id": uid, "group": variant, "seed": hp.get("seed"),
                "label": f"{variant} seed {hp.get('seed')}", "package": f"packages/{variant}",
                "flags": [*package_flags(pkg, hp), *_hp_flags(hp)],
                "weights": f"units/{uid}/model.pt" if held else None,
                "preprocess": f"units/{uid}/preprocess.json" if held else None,
                "stored": {"val": result["val"], "test": result["test"]},
                "env": result.get("env"), "seconds": _seconds(tdir)}  # fmt: skip
        if bench:
            unit.update(trial=item["trial"], lr=item.get("lr"))
        units.append(unit)
    if not units:
        raise _bad(f"{study.name} has no finished trial to pack", "E-ARGS-INVALID")
    made_with = state.get("data_sha256")
    found = find_files(names, given, bases, made_with, ws_root / "data")
    data = data_entries(found, out, with_data, made_with)
    first = out / units[0]["package"]
    protocol = _protocol(first, {"task": None, "metric": None}, {})
    keys = ("id", "kind", "seeds", "epochs", "ranked_epochs", "hparams", "package")
    protocol.update(**{kind: {k: state.get(k) for k in keys}})
    splits = write_splits(
        out,
        units[0]["package"],
        units[0]["flags"],
        split_of(first, units[0]["flags"], found),
        protocol,
    )
    _write(
        out / "results" / "summary.json", {"groups": _stats(units), "analysis": doc.get("analysis")}
    )
    part: dict[str, Any] = {"name": study.name, "data": data, "splits": splits, "units": units, "replay": None,
            "packages": sorted(packages.values()), "protocol": protocol,
            "source_folders": [study], "git_from": study, "warnings": warnings}  # fmt: skip
    if bench:
        part.update(benchmark=_benchmark_record(state, views, user_code, out, private))
        part["verbatim"] = sorted(verbatim)
        part["warnings"] += _code_warnings(part["benchmark"]["user_code"])
    return part


def _user_files(pkg: Path) -> dict[str, str]:
    """`{path in the package: sha256}` of the user's network files of a benchmark package (the
    sha256 the benchmark stored when it trained them; the main file is `user_model.py`)."""
    user = ((_read(pkg / "config.yaml") or {}).get("arch") or {}).get("user") or {}
    main = user.get("file")
    return {
        ("user_model.py" if rel == main else rel): sha
        for rel, sha in (user.get("files") or {}).items()
    }


def _user_digest(pkg: Path) -> str | None:
    user = ((_read(pkg / "config.yaml") or {}).get("arch") or {}).get("user") or {}
    return user.get("sha256")


def _benchmark_record(
    state: dict, views: dict, user_code: dict, out: Path, private: Private
) -> dict:
    """What a reader and the checks need of a benchmark besides its units: the views of every
    trial (as `Benchmarks` reads them), the learning-rate stage, the classical references and
    the user's files (found private text is reported, never removed)."""
    stage = {}
    for n in state["nets"]:
        if n.get("tune"):
            seeds = {
                it["seed"]
                for it in state["items"]
                if it["variant"] == n["id"] and it["phase"] == "tune"
            }
            stage[n["id"]] = {"grid": state["grid"], "seed": min(seeds), "scores": n["tune"],
                              "chosen": n["lr"], "how": n.get("lr_how")}  # fmt: skip
    refs = [{"id": n["id"], "name": n["name"], "val": n["val"], "test": n.get("test")}
            for n in state["nets"] if n["kind"] == "reference"]  # fmt: skip
    found = []
    for net, code in user_code.items():
        for rel in code["files"]:
            text = (out / "packages" / net / rel).read_text(encoding="utf-8", errors="replace")
            found += [
                {"net": net, "file": rel, "kind": k}
                for k in private.found_in(text, Path(rel).suffix)
            ]
    return {"name": state["id"], "state": "benchmark/state.json", "views": views,
            "lr_stage": stage, "lr_stage_repeated": False, "references": refs,
            "user_code": {"licence": USER_CODE_LICENCE, "nets": user_code, "private": found}}  # fmt: skip


def _code_warnings(code: dict) -> list[str]:
    """One line per user file that holds private text: it stays as it is, the reader is told."""
    return [
        f"your network's files hold private text ({f['kind']} in {f['net']}/{f['file']}): "
        "code is never edited, so it stays in the pack; edit the file and run the benchmark again, "
        "or remove it from the pack by hand and seal it again"
        for f in code["private"]
    ]


def _hp_flags(hp: dict) -> list[str]:
    """The hyperparameter flags of a trial (`epochs`, `seed`, `lr`...); data and keys are handled
    by `package_flags`."""
    from .trials import FLAGS

    skip = set(FLAG_OF)
    return [x for k, v in hp.items() if k not in skip and k in FLAGS for x in (FLAGS[k], str(v))]


def _below_data(rel: str) -> None:
    """Refuse a name of the data manifest of a project that leaves `data/`: a client of the server can
    write that file, and `--with-data` copies what it names."""
    if Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise _bad(
            f"the data manifest of the project names {rel!r}, which is not a file below data/",
            "E-PATH-REFUSED",
        )


def build_experiment(
    exp_id: str, out: Path, private: Private, given: list[Path], with_data: bool, project: Path
) -> dict:
    """An experiment of a research project: code at the branch tip, configs, log row, every run."""
    from . import exp
    from .exp import verdict
    from .project import manifest as data_manifest

    try:
        root = exp.project_root(project)
        entry = exp.registry.require(root, exp_id)
    except exp.ExpError as err:
        raise _bad(str(err), "E-EXP") from None
    runs_dir = next(
        (
            d
            for d in (
                root / entry["path"] / "runs" / exp_id,
                root / "runs" / exp_id,
                verdict.archive_dir(root, exp_id),
            )
            if list(d.rglob("run.json"))
        ),
        None,
    )
    if runs_dir is None:
        raise _bad(
            f"{exp_id} has no run yet (no run.json under runs/{exp_id}, runs/archive/{exp_id} "
            "or its worktree): train it first",
            "E-EXP",
        )
    files = data_manifest.load(root) or {}
    for rel in files:
        _below_data(rel)
    warnings = private.keep([Path(rel).name for rel in files])
    proj = out / "project"
    tmp = Path(tempfile.mkdtemp(prefix="dlnet-tip-"))
    try:
        tar = subprocess.run(
            ["git", "-C", str(root), "archive", "--format=tar", entry["branch"]],
            capture_output=True,
            check=False,
        )
        if tar.returncode != 0:
            raise _bad(
                f"cannot read the code of {exp_id}: branch {entry['branch']!r} is not in "
                "the repository",
                "E-EXP",
            )
        (tmp / "tip.tar").write_bytes(tar.stdout)
        shutil.unpack_archive(str(tmp / "tip.tar"), tmp / "tip", format="tar", filter="data")
        copy_tree(tmp / "tip", proj, private, skip_dirs=("data", ".github", "docs"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    copy_tree(runs_dir, proj / "runs" / exp_id, private)
    rows = [
        r for r in exp.log_rows(root) if r["ID"] == exp_id
    ]  # the log of main: a rejection is there
    seeds: list[dict[str, Any]] = []
    for run in sorted((proj / "runs" / exp_id).rglob("run.json")):
        info = _read(run) or {}
        seeds.append({"seed": info.get("seed"), "metrics": info.get("metrics") or {},
                      "env": info.get("env") or None, "status": info.get("status"),
                      "commit": info.get("commit"), "dirty": info.get("dirty"),
                      "seconds": (info.get("env") or {}).get("seconds") or 0})  # fmt: skip
    seeds = [s for s in seeds if s["status"] == "done"]
    if not seeds:
        raise _bad(f"{exp_id} has no finished run", "E-EXP")
    found: dict[str, Path] = {}
    data = []
    for rel in files:
        stored = {r: f.get("sha256") for r, f in files.items()}
        options = _asked(given, Path(rel).name, rel, stored) or [root / "data" / rel]
        path = _pick(options, stored[rel])
        if path is not None:
            found[rel] = path
            row = {
                **_the_same(describe(path), path, files[rel].get("sha256")),
                "name": rel,
                "role": "data",
                "key": rel,
                "rel": rel,
                "included": None,
            }
            if with_data:
                (out / "data" / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, out / "data" / rel)
                row["included"] = f"data/{rel}"
            data.append(row)
        else:
            raise _bad(
                f"the data file data/{rel} was not found in the project: pass it with --data "
                "FILE (a pack stores its hash, so it needs the file once)",
                "E-DATA-MISSING",
            )
    mean = {
        k: sum(s["metrics"][k] for s in seeds) / len(seeds)
        for k in seeds[0]["metrics"]
        if all(isinstance(s["metrics"].get(k), (int, float)) for s in seeds)
    }
    stats = {k: {"mean": v, "std": pack_verify.spread_of([s["metrics"][k] for s in seeds])}
             for k, v in mean.items()}  # fmt: skip
    keep = (
        "id",
        "hypothesis",
        "branch",
        "base",
        "base_sha",
        "state",
        "reason",
        "created",
        "closed_at",
        "validations",
    )
    _write(
        out / "results" / "experiment.json",
        {
            "entry": {k: entry.get(k) for k in keep},
            "log_row": rows[0] if rows else None,
            "seeds": seeds,
            "metrics": stats,
        },
    )
    _write(
        out / "results" / "summary.json",
        {
            "experiment": exp_id,
            "state": entry.get("state"),
            "reason": entry.get("reason"),
            "metrics": stats,
        },
    )
    protocol = {
        "experiment": exp_id,
        "state": entry.get("state"),
        "hypothesis": entry.get("hypothesis"),
        "splits": "project/splits/splits.json",
        "config": f"project/configs/exp/{exp_id}.yaml",
    }
    splits: dict[str, Any] = {
        "file": "project/splits/splits.json",
        "package": None,
        "flags": [],
        "indices": None,
        "note": "the split indices are the file splits/splits.json of the project, hashed with the pack",
    }
    _write(out / "protocol" / "protocol.json", protocol)
    return {"name": exp_id, "data": data, "splits": splits, "units": [], "replay": None,
            "packages": [], "protocol": protocol, "source_folders": [root],
            "git_from": root, "warnings": warnings, "project": {"root": "project", "exp": exp_id, "seeds": seeds,
                                          "state": entry.get("state")}}  # fmt: skip


# ------------------------------------------------------------------ documents


def reproduce_md(pack: dict, notice: str) -> str:
    """REPRODUCE.md: what to install, the command, what each result means, the commands by hand."""
    kind, lock = pack["kind"], pack["environment"]
    data = pack["data"]
    lines = [f"# Reproduce `{pack['name']}`", ""]
    if notice:
        lines += [f"> **{notice}**", ""]
    lines += [
        (
            f"This folder is a research pack ({kind}) made by DLNet {pack['dlnet']} ({DLNET_URL}). "
            "Everything a "
            "reviewer needs is in it. You do not need DLNet or an account to check the numbers; "
            "you need Python, PyTorch and the data file(s) below."
        ),
        "",
        "## 1. Install",
        "",
        (
            f"Python {lock['python']} and the packages in `environment/requirements.lock.txt` "
            "(`pip install -r environment/requirements.lock.txt`; the file lists everything that was "
            "installed, you may install only `torch numpy pandas scipy scikit-learn pyyaml`). "
            f"Torch of the run: {(lock.get('torch') or {}).get('version')} "
            f"(CUDA {(lock.get('torch') or {}).get('cuda')}). "
            "Other versions run, and the numbers then follow the second rule of section 4."
        ),
        "",
        "## 2. The data",
        "",
    ]
    for d in data:
        lines.append(
            f"- `{d['name']}` ({d['role']}): sha256 `{d['sha256']}`, {d['bytes']} bytes. "
            + (
                "It is in this pack (`" + d["included"] + "`)."
                if d.get("included")
                else "Not in the pack: get the file from its source and the check below compares "
                "its hash."
            )
            + (f" Load: `{d['load']}`." if d.get("load") else "")
        )
    lines += [
        "",
        "## 3. Check",
        "",
        "```",
        "python reproduce.py --data PATH_TO_DATA   # add --quick to skip retraining",
        "```",
        "",
        "It checks, in this order, and says PASS / FAIL / SKIP for each:",
        "",
        (
            "1. **hashes**: every file of this pack against `MANIFEST.sha256.json`. A changed result, "
            "split or package fails and is named. Nothing else runs on a changed pack."
        ),
        "2. **data**: your data file against the hash above. A different file stops the next steps.",
        (
            "3. **split**: the train / validation / test rows the code builds from your data against "
            "`protocol/splits.json`."
        ),
        "4. **re-evaluate**: the stored weights (`units/*/model.pt`) give the stored scores.",
        (
            "5. **retrain**: training again on the stored seeds gives the stored scores. The program "
            "tells you first how long this takes (the seconds the runs recorded)."
        ),
        "",
        "## 4. Which number is compared how",
        "",
        (
            "- **exact**: bit for bit, with the same torch build (device kind, torch version and CUDA "
            "version equal to those stored with the number): on the CPU with one thread, and for the "
            "stored weights also on the same GPU model. `reproduce.py` runs on the CPU with one "
            "thread by default."
        ),
        (
            "- **close**: the stored weights scored on any other machine. Only the rounding of the "
            "arithmetic differs, which can change the few predictions that were nearly undecided. "
            "Allowed: half a percentage point of a share (accuracy, F1, R2), at least two "
            "predictions of the split; two points for an average over classes (balanced accuracy, kappa, IoU); "
            "1 % of a number with a unit (RMSE, PSNR)."
        ),
        (
            "- **mean**: training again on a GPU (which does not repeat a training bit for bit) or on "
            "any other machine. Rounding grows during training, so a "
            "seed gives another network there, as another seed would. The mean over the seeds of "
            "each network is compared with the stored mean (two-sample t test at the level 0.01, "
            "divided by the number of numbers judged). With one seed there is nothing to test with: "
            "`unchecked`, not passed. A small number of seeds finds only large differences."
        ),
        "",
        (
            "The report names the rule of every number. A tolerance is never widened to make a "
            "check pass."
        ),
        "",
    ]
    if kind == "run":
        lines += [
            "## 5. By hand",
            "",
            (
                "A design run is checked by running the search again (`dlnet design`, needs "
                f"DLNet {pack['dlnet']}, the release of that number at {DLNET_URL}), because its "
                "numbers come from the search. "
                "The exported networks in `run/top*/` are standalone: `python train.py -h` in one of them."
            ),
            "",
        ]
    else:
        lines += ["## 5. By hand", ""]
        for u in pack["units"][:3]:
            lines.append(
                f"- `{u['label']}`: `cd {u['package']} && python train.py "
                + " ".join(f if f[:1] != "{" else f"PATH_{f[1:-1].upper()}" for f in u["flags"])
                + "`; stored scores in `pack.json`."
            )
        if kind == "experiment":
            lines.append(
                f"- `cd project && python scripts/train.py {pack['project']['exp']} --allow-dirty` "
                f"and `python scripts/eval.py {pack['project']['exp']}`."
            )
    if kind == "benchmark":
        lines += _benchmark_lines(pack)
    lines += [
        "",
        "## What the pack cannot guarantee",
        "",
        (
            "- Bit-identical numbers on a machine of another kind (other CPU thread count, other GPU "
            "or torch build): the rules `close` and `mean` apply there."
        ),
        (
            "- That the data you hold is the data of the authors beyond its hash, and that the "
            "hash was computed on the authors' file."
        ),
        (
            "- That the design is good: the pack shows that the numbers are what the code gives, "
            "not that the method is right. A weak validation or a small test set stays weak."
        ),
        (
            "- Anything outside the pack: the search of a design run needs DLNet, a time budget "
            "does not repeat, an AI advisor is not stored."
        ),
        "",
        "Layout: see `pack.json`, `MODULES.md` (library modules with licences), `CITATION.bib`.",
        "",
    ]
    return "\n".join(lines)


def _benchmark_lines(pack: dict) -> list[str]:
    """What is checked and what is not in the pack of a benchmark."""
    info = pack["benchmark"]
    private = info["user_code"]["private"]
    lines = [
        "",
        "## The benchmark",
        "",
        (
            "- **table**: `benchmark/benchmark.json`, `.md` and `.tex` are rebuilt from the stored "
            "per-seed scores with the same functions DLNet used (`benchmark_stats`, `study_stats`) "
            "and must be equal: the numbers and the words. This step needs DLNet "
            f"{pack['dlnet']}; without it the check is SKIP and the pack INCOMPLETE."
        ),
        (
            "- **lr stage**: every network was trained at each learning rate on one tuning seed "
            "(validation only); the scores are stored. The stage is not repeated: verify checks that "
            "the rate each network uses is the best of its stored scores, then repeats the "
            "evaluation seeds at that rate."
        ),
        (
            "- **references**: the classical baselines come from the design run and are stored "
            "numbers, not repeated here (their hash is checked)."
        ),
        (
            f"- **your network**: {len(info['user_code']['nets'])} package(s) hold your network's files "
            "as they were trained (`packages/<net>/user_model.py` and the files it imports); "
            "their licence is not known to DLNet and none was invented. Your code is never edited "
            "by the pack: "
            + (
                "private text was found in it and is listed in `pack.json` (`benchmark.user_code.private`)."
                if private
                else "no private text was found in it."
            )
        ),
    ]
    return lines


# ------------------------------------------------------------------ build


def resolve(target: str, ws_root: Path, project: Path) -> tuple[str, Path | str]:
    """`(kind, folder or id)` of what to pack: a run folder, a study or a benchmark (folder or
    name), an experiment id. In a job of the server an id is always the experiment: a client can
    make a folder with that name, and the packages of a run folder are run."""
    here = Path(target).expanduser()
    is_id = bool(re.fullmatch(r"E\d{3,}", target))
    if is_id and not service.at_terminal():
        return "experiment", target
    for base in (Path.cwd(), ws_root):
        folder = here if here.is_absolute() else base / here
        if (folder / "leaderboard.json").is_file():
            return "run", folder.resolve()
        if (folder / "state.json").is_file() and (folder / "study.json").is_file():
            return "study", folder.resolve()
        if (folder / "state.json").is_file() and (folder / "benchmark.json").is_file():
            return "benchmark", folder.resolve()
    for home, kind in (("studies", "study"), ("benchmarks", "benchmark")):
        named = ws_root / home / target  # also the full path of one that is not exported yet
        if (named / "state.json").is_file() and named.parent.name == home:
            return kind, named.resolve()
    if is_id:
        return "experiment", target
    raise _bad(
        f"{target!r} is not a run folder (leaderboard.json), a study (a folder of studies/ "
        "with state.json) or an experiment id like E012",
        "E-ARGS-INVALID",
    )


def build(
    target: str,
    out,
    *,
    workspace=".",
    project=".",
    data=(),
    with_data: bool = False,
    zip_it: bool = False,
    say=lambda text: None,
) -> dict:
    """Write the pack of `target` to the folder `out` (new or empty) and, with `zip_it`, `out`.zip.
    Returns `{out, zip, kind, name, files, notice}`."""
    ws_root, project = Path(workspace).expanduser().resolve(), Path(project).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise _bad(f"{out} exists and is not empty: choose a new folder for the pack")
    kind, what = resolve(target, ws_root, project)
    given = [Path(d).expanduser().resolve() for d in data]
    work = out.parent / f".{out.name}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        folders = [ws_root, project] + ([what] if isinstance(what, Path) else [])
        private = Private.collect(folders, ws_root)
        private.public = [DLNET_URL]
        say(f"packing {kind} {what.name if isinstance(what, Path) else what}")
        if kind == "run":
            part = build_run(what, work, private, given, with_data, ws_root)  # type: ignore[arg-type]
        elif kind in ("study", "benchmark"):
            part = build_study(what, work, private, given, with_data, ws_root, kind)  # type: ignore[arg-type]
        else:
            part = build_experiment(str(what), work, private, given, with_data, project)
        _finish(work, kind, part, private, ws_root)
        for warning in part["warnings"]:
            say(warning)
        if out.exists():
            out.rmdir()
        shutil.move(str(work), str(out))
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    result = {"out": str(out), "zip": None, "kind": kind, "name": part["name"],
              "files": sum(1 for p in out.rglob("*") if p.is_file()), "notice": part["notice"]}  # fmt: skip
    if zip_it:
        result["zip"] = str(make_zip(out, out.with_name(out.name + ".zip")))
    return result


def _finish(work: Path, kind: str, part: dict, private: Private, ws_root: Path) -> None:
    """Environment, modules, documents, tools and manifest of a pack under construction."""
    from . import __version__

    rows = modules_used(part["packages"])
    notice = licence_notice(rows)
    if part.get("benchmark"):  # the user's own code: its licence is not ours to say
        notice = f"{notice}; {USER_CODE_NOTICE}" if notice else USER_CODE_NOTICE
    part["notice"] = notice
    env = environment()
    env["git"] = git_info(part["git_from"])
    _write(work / "environment" / "lock.json", env)
    (work / "environment" / "requirements.lock.txt").write_text(
        "".join(f"{n}=={v}\n" for n, v in env["packages"].items()), encoding="utf-8"
    )
    _write(work / "modules.json", {"notice": notice, "modules": rows})
    (work / "MODULES.md").write_text(modules_md(rows, notice), encoding="utf-8")
    (work / "CITATION.bib").write_text(bibtex(rows), encoding="utf-8")
    pack = {"format": pack_verify.FORMAT, "kind": kind, "name": part["name"], "dlnet": __version__,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": {k: env[k] for k in ("python", "platform", "machine", "torch")},
            "data": part["data"], "splits": part["splits"], "units": part["units"],
            "replay": part["replay"], "project": part.get("project"), "licences": notice}  # fmt: skip
    if part.get("benchmark"):
        pack["benchmark"] = part["benchmark"]
    _write(work / "protocol" / "protocol.json", part["protocol"])
    _write(work / "pack.json", pack)
    (work / "REPRODUCE.md").write_text(
        reproduce_md({**pack, "environment": env}, notice), encoding="utf-8"
    )
    tools = work / "tools"
    tools.mkdir()
    for name in TOOLS:
        shutil.copy2(Path(__file__).with_name(name), tools / name)
    (work / "reproduce.py").write_text(
        '"""Check this pack: python reproduce.py [--data FILE] [--quick]. Needs Python and torch only."""\n'
        "import sys\nfrom pathlib import Path\n\n"
        "sys.dont_write_bytecode = True  # a .pyc in tools/ would be an added file\n"
        "HERE = Path(__file__).resolve().parent\n"
        'sys.path.insert(0, str(HERE / "tools"))\nimport pack_verify  # noqa: E402\n\n'
        'if __name__ == "__main__":\n    raise SystemExit(pack_verify.main(root=HERE))\n',
        encoding="utf-8",
    )
    # the data is checked by its hash, so it is never rewritten: what is found in it is said
    raw = [d["included"] for d in part["data"] if d["included"]]
    for file in raw:
        content = (work / file).read_bytes()
        kinds = private.found_in(content.decode("utf-8")) if is_text(content) else []
        if kinds:
            part["warnings"].append(f"{file} holds private text ({', '.join(kinds)}): --with-data puts "
                                    "the file in the pack byte for byte, look at it before you share the pack")  # fmt: skip
    # public text; the user's own code; the data
    untouched = (*LIBRARY_FILES, *part.get("verbatim", ()), *raw)
    for path in sorted(
        work.rglob("*")
    ):  # what DLNet wrote itself is cleaned too (a --context text)
        rel = path.relative_to(work)
        if path.is_file() and rel.parts[0] != "tools" and rel.as_posix() not in untouched:
            private.copy(path, path)  # (a file that is not text is left as it is)
    for pkg in work.rglob(
        "MANIFEST.sha256.json"
    ):  # text was cleaned: the packages are sealed again
        manifest.seal(pkg.parent)
    leaks = private.leaks(work, skip=untouched)
    if leaks:
        raise _bad(
            "private text was left in " + ", ".join(leaks[:5]) + ": the pack was not written "
            "(report it: a value DLNet did not know how to take out)",
            "E-ARGS-INVALID",
        )
    named = [p.relative_to(work).as_posix() for p in sorted(work.rglob("*"))]
    named = [
        f"{rel} ({', '.join(private.found_in(rel))})" for rel in named if private.found_in(rel)
    ]
    if named:
        part["warnings"].append(f"{len(named)} file name(s) of the pack hold private text: {', '.join(named[:5])}. "
                                "Names are not changed; rename the source if they must not be seen")  # fmt: skip
    check_portable(work)
    manifest.seal_tree(work)
    del ws_root


# ------------------------------------------------------------------ verify


def verify(
    target, *, data=(), quick: bool = False, device: str = "cpu", say=lambda text: None
) -> dict:
    """`dlnet pack verify`: a pack folder, or its zip (extracted safely to a scratch folder)."""
    target = Path(target).expanduser()
    if not target.exists():
        raise _bad(f"{target} does not exist", "E-ARGS-INVALID")
    if target.is_file():
        with tempfile.TemporaryDirectory(prefix="dlnet-unzip-") as tmp:
            return pack_verify.verify(safe_extract(target, Path(tmp)), data, quick, device, say)
    return pack_verify.verify(target, data, quick, device, say)
