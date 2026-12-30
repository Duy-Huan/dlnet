"""`dlnet project new NAME`: write the long-running research project layout."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import keyword
import os
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

from .. import __version__
from ..cli_util import ascii_letters
from ..gitops import project as gitproject
from ..gitops.check import REQUIRED_GITIGNORE
from ..notebook.gitops_bridge import init_project_repo, setup_github
from ..notebook.open_project import GITATTRIBUTES
from . import LIB_MODULES, explog, skeleton, skeleton_hsi_sr

TEMPLATES = ("research", "hsi-sr")
LOCK_PACKAGES = ("numpy", "PyYAML", "torch", "pytest")
ALIAS = "_dlnet_new_project"  # the package of a new project while DLNet runs a part of it


def package_name(name: str) -> str:
    """The import name for project `name`: lower case, letters, digits and underscores."""
    pkg = re.sub(r"[^a-z0-9]+", "_", ascii_letters(name).strip().lower()).strip("_")
    if not pkg:
        raise ValueError(f"cannot make a package name from {name!r}")
    if pkg[0].isdigit() or keyword.iskeyword(pkg):
        pkg = f"p_{pkg}"
    return pkg


def lock_text(more: tuple[str, ...] = ()) -> str:
    """`requirements.lock`: the versions installed where the project was created."""
    lines = [skeleton.REQUIREMENTS_NOTE.rstrip("\n")]
    for dist in (*LOCK_PACKAGES, *more):
        try:
            lines.append(f"{dist}=={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"# {dist}: not installed when the project was created")
    return "\n".join(lines) + "\n"


def _lib_source(module: str) -> str:
    path = Path(__file__).with_name(f"{module}.py")
    if module == "mlflow_log":  # the same file every exported package gets
        path = Path(__file__).parent.with_name("mlflow_log.py")
    return path.read_text(encoding="utf-8")


def _link_claude(target: Path) -> None:
    """`CLAUDE.md` -> `AGENTS.md`: a symlink, or a one-line import where links are refused."""
    link = target / "CLAUDE.md"
    try:
        os.symlink("AGENTS.md", link)
    except OSError:  # no symlinks (some Windows set-ups, some file systems)
        link.write_text(skeleton.CLAUDE, encoding="utf-8")


def _write(target: Path, rel: str, text: str) -> None:
    path = target / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@contextlib.contextmanager
def _module_of(target: Path, pkg: str, module: str) -> Iterator[ModuleType]:
    """A module of the new project itself, under a name of its own (`ALIAS`): a project may be called
    like a package that this process uses. Nothing of it stays, not even byte code."""
    folder, before = target / "src" / pkg, sys.dont_write_bytecode
    spec = importlib.util.spec_from_file_location(
        ALIAS, folder / "__init__.py", submodule_search_locations=[str(folder)]
    )
    assert spec is not None and spec.loader is not None
    sys.dont_write_bytecode = True
    try:
        sys.modules[ALIAS] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[ALIAS])
        yield importlib.import_module(f"{ALIAS}.{module}")
    finally:
        sys.dont_write_bytecode = before
        for name in [m for m in sys.modules if m.split(".")[0] == ALIAS]:
            del sys.modules[name]


@contextlib.contextmanager
def _all_or_nothing(target: Path) -> Iterator[None]:
    """Remove what was written into `target` (new or empty before) when the block fails."""
    was_there = target.exists()
    target.mkdir(parents=True, exist_ok=True)
    try:
        yield
    except BaseException:
        for path in target.iterdir():
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        if not was_there:
            target.rmdir()
        raise


def _first_scene(
    target: Path, pkg: str, data: str | Path | None, cube_key: str | None, scale: int | None
) -> str:
    """Fix the protocol of a super-resolution project (`scripts/make_split.py` of the project does it);
    what was done with the scene, in words."""
    with _module_of(target, pkg, "split") as split:
        try:
            lines = split.make_split(target, scene=data, cube_key=cube_key, scale=scale)
        except ValueError as exc:
            raise ValueError(
                f"{exc}. No project was created. More settings: create it without a scene, then "
                "`python scripts/make_split.py --scene FILE` in the project (--help lists them)"
            ) from None
    if data is None:
        return (
            "the scene is SYNTHETIC, its numbers are no result; put yours in with "
            "`python scripts/make_split.py --scene FILE --cube-key NAME`"
        )
    return "; ".join(lines[:2])


def _write_project(target: Path, pkg: str, template: str) -> list[str]:
    """Every file of a new project; returns the paths of the ones made from text of the template."""
    sr = template == "hsi-sr"
    written = (skeleton_hsi_sr if sr else skeleton).files(pkg, target.name, __version__)
    for rel, text in written.items():
        _write(target, rel, text)
    for module in LIB_MODULES:
        _write(target, f"src/{pkg}/lib/{module}.py", _lib_source(module))
    log = target / skeleton.LOG_FILE
    log.parent.mkdir()
    explog.new_log(log)
    if sr:  # the first baseline is ready to train
        row = {"ID": "E001", "hypothesis": skeleton_hsi_sr.HYPOTHESIS, "status": "planned"}
        explog.append_row(log, {**row, "config": "configs/exp/E001.yaml"})
    _write(target, "requirements.lock", lock_text(("scipy",) if sr else ()))
    ignore = [*REQUIRED_GITIGNORE, *skeleton.GITIGNORE_EXTRA]
    ignore.remove("data/")  # `data/*` plus two exceptions keeps README.md and manifest.json
    _write(target, ".gitignore", "\n".join(ignore) + "\n")
    _write(target, ".gitattributes", GITATTRIBUTES)
    for rel in skeleton.GITKEEP_DIRS:
        _write(target, f"{rel}/.gitkeep", "")
    (target / "runs").mkdir(exist_ok=True)
    _link_claude(target)
    cfg = {
        "name": target.name,
        "dlnet_version": __version__,
        "template": template,
        "package": pkg,
        "default_branch": "main",
        "work_branch": "dev",
    }
    if sr:  # what `dlnet exp validate` decides on; without it the first val_* name would win
        cfg["metric"] = "val_psnr"
    _write(target, gitproject.CONFIG_FILE, gitproject._dump_yaml(cfg))
    return list(written)


def create_project(
    name: str,
    dest: str | Path | None = None,
    *,
    git: bool = False,
    github: str | None = None,
    visibility: str = "public",
    registry: str | Path | None = None,
    template: str = "research",
    data: str | Path | None = None,
    cube_key: str | None = None,
    scale: int | None = None,
) -> dict[str, Any]:
    """Create `<dest>/<name>` (dest defaults to the current folder) and register it.

    `git` runs `git init` (first commit on `main`, work on `dev`); `github` (`create` or
    `owner/name`) implies `git` and never pushes. `template` `hsi-sr` is the same layout for
    hyperspectral super-resolution; `data` (a cube, its array `cube_key`) is copied into the project's
    `data/`, and `scale` is the upsampling factor (default 4). A refusal leaves no files behind.
    """
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; use {' or '.join(TEMPLATES)}")
    sr = template == "hsi-sr"
    if not sr and (data, cube_key, scale) != (None, None, None):
        raise ValueError("--data, --cube-key and --scale belong to --template hsi-sr")
    if cube_key and not data:
        raise ValueError("--cube-key names an array of the scene: give the file with --data")
    name = name.strip()
    target = (Path(dest or ".") / name).expanduser().resolve()
    pkg = package_name(target.name)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"destination {target} already exists and is not empty")
    with _all_or_nothing(target):
        written = _write_project(target, pkg, template)
        said = _first_scene(target, pkg, data, cube_key, scale) if sr else ""

    git_result = gh_result = None
    if git or github:
        git_result = init_project_repo(target)
    if github:
        gh_result = setup_github(target, github, visibility=visibility)
    gitproject._register(target, target.name, gitproject.registry_path(registry))
    return {
        "name": target.name,
        "package": pkg,
        "path": str(target),
        "template": template,
        "files": sorted([*written, f"src/{pkg}/lib/*", "experiments/LOG.md", "requirements.lock"]),
        "git": git_result,
        "github": gh_result,
        **({"data": said} if sr else {}),
    }
