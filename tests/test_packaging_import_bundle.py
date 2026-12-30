"""Tests for v2.21.0 Packaging: bundling Pillow, openpyxl, tifffile and h5py in installers & container."""

from __future__ import annotations

import importlib.util
import json
import re
import stat
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _parse_pins(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line and not line.startswith(("-", "http")):
            m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([\w.+]+)", line)
            assert m, f"{path.name}: {line!r} must be pinned as name==version"
            out[m[1].lower().replace("_", "-")] = m[2]
    return out


def test_requirements_bundle_pins_four_small_readers_and_excludes_large_ones():
    bundle_file = ROOT / "requirements-bundle.txt"
    assert bundle_file.is_file(), "requirements-bundle.txt must exist"
    pins = _parse_pins(bundle_file)
    assert set(pins) == {"pillow", "openpyxl", "tifffile", "h5py"}
    assert "pyarrow" not in pins and "nibabel" not in pins

    # requirements.txt stays small (minimal runtime footprint)
    runtime_pins = _parse_pins(ROOT / "requirements.txt")
    assert set(runtime_pins).isdisjoint(
        {"pillow", "openpyxl", "tifffile", "h5py", "pyarrow", "nibabel"}
    )

    # pyproject.toml keeps `design` minimal and `import` optional
    pyproj = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    design_block = re.search(r"^design = \[(.*?)\]", pyproj, re.DOTALL | re.MULTILINE).group(1)
    for pkg in ("Pillow", "openpyxl", "tifffile", "h5py", "pyarrow", "nibabel"):
        assert pkg not in design_block


def test_containerfile_and_installers_workflow_install_requirements_bundle():
    cf = (ROOT / "Containerfile").read_text(encoding="utf-8")
    assert "requirements-bundle.txt" in cf
    assert "pip install -r requirements.txt -r requirements-bundle.txt" in cf

    cf_dev = (ROOT / "Containerfile.dev").read_text(encoding="utf-8")
    assert "requirements-bundle.txt" in cf_dev

    req_dev = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "-r requirements-bundle.txt" in req_dev

    wf = (ROOT / ".github" / "workflows" / "installers.yml").read_text(encoding="utf-8")
    assert "requirements-bundle.txt" in wf
    assert "-r requirements-bundle.txt" in wf

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    env_req_section = ci.split("env-requirements:", 1)[1]
    assert "pip install -r requirements.txt" in env_req_section
    assert "requirements-bundle.txt" in env_req_section

    for ign_name in (".containerignore", ".dockerignore"):
        ignored = {
            ln.strip()
            for ln in (ROOT / ign_name).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        assert "requirements-bundle.txt" not in ignored


def test_pyinstaller_spec_collects_all_four_readers_and_fails_loudly_when_missing(monkeypatch):
    spec_path = ROOT / "packaging" / "dlnet.spec"
    src = spec_path.read_text(encoding="utf-8")
    for mod in ("PIL", "openpyxl", "tifffile", "h5py"):
        assert f'"{mod}"' in src
    assert "collect_all" in src
    assert "binaries=binaries" in src
    assert "h5py.libs" in src and ".dylibs" in src
    assert '"pyarrow"' in src and '"nibabel"' in src

    # Execute the spec's top guard with h5py missing and verify it fails loudly (SystemExit)
    guard_src = src.split("a = Analysis(", 1)[0]
    orig_find = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "h5py" else orig_find(name, *a, **kw),
    )
    ns = {"SPECPATH": str(spec_path.parent), "__file__": str(spec_path)}
    with pytest.raises(SystemExit) as exc:
        exec(compile(guard_src, str(spec_path), "exec"), ns)  # noqa: S102
    msg = str(exc.value)
    assert "h5py" in msg and "requirements-bundle.txt" in msg


def test_third_party_lists_licences_of_all_bundled_readers():
    tp = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
    assert "Bundled runtime dependencies" in tp
    for token in (
        "Pillow",
        "MIT-CMU",
        "openpyxl",
        "et-xmlfile",
        "tifffile",
        "h5py",
        "HDF5",
        "BSD-3-Clause",
    ):
        assert token in tp, f"missing {token!r} in THIRD_PARTY.md"


def test_deps_refusal_messages_for_frozen_container_and_pip(monkeypatch):
    from dlnet import gpuenv
    from dlnet.importers import _deps

    # 1. Frozen installed program (no GPU venv): no `pip install` advice; names conversion + pip install of DLNet
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    monkeypatch.setattr(gpuenv, "ready_python", lambda: None)

    pq_frozen = _deps.missing_message("pyarrow", "reading Parquet (.parquet) files")
    assert "pip install" not in pq_frozen
    assert "read_parquet" in pq_frozen and "to_csv" in pq_frozen
    assert "pip version of DLNet" in pq_frozen

    nii_frozen = _deps.missing_message("nibabel", "reading NIfTI (.nii/.nii.gz) volumes")
    assert "pip install" not in nii_frozen
    assert "nibabel" in nii_frozen and "savez" in nii_frozen
    assert "pip version of DLNet" in nii_frozen

    other_frozen = _deps.install_hint("somepkg")
    assert "pip install" not in other_frozen and "without pip" in other_frozen

    # Frozen WITH ready GPU venv: names GPU python pip command
    monkeypatch.setattr(gpuenv, "ready_python", lambda: "/home/u/.dlnet/gpu/bin/python")
    assert "/home/u/.dlnet/gpu/bin/python -m pip install pyarrow" in _deps.install_hint("pyarrow")

    # 2. Container image (DLNET_CONTAINER=1): read-only site-packages; names host conversion + pip install of DLNet
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setenv("DLNET_CONTAINER", "1")
    monkeypatch.setattr(gpuenv, "launcher", lambda: None)

    pq_cont = _deps.missing_message("pyarrow", "reading Parquet (.parquet) files")
    assert "container" in pq_cont.lower() and "read-only" in pq_cont.lower()
    assert "read_parquet" in pq_cont and "to_csv" in pq_cont
    assert "pip install" not in pq_cont

    nii_cont = _deps.missing_message("nibabel", "reading NIfTI (.nii/.nii.gz) volumes")
    assert "container" in nii_cont.lower() and "savez" in nii_cont
    assert "pip install" not in nii_cont

    other_cont = _deps.install_hint("somepkg")
    assert "container" in other_cont.lower() and "read-only" in other_cont.lower()

    # 3. Normal pip / source Python: prints exact sys.executable -m pip install command
    monkeypatch.delenv("DLNET_CONTAINER", raising=False)
    assert f"{sys.executable} -m pip install pyarrow" in _deps.install_hint("pyarrow")
    assert f"{sys.executable} -m pip install nibabel" in _deps.install_hint("nibabel")

    # Handed-over GPU environment
    monkeypatch.setattr(gpuenv, "launcher", lambda: "/usr/bin/dlnet")
    assert "GPU environment" in _deps.install_hint("pyarrow")
    assert f"{sys.executable} -m pip install pyarrow" in _deps.install_hint("pyarrow")


def test_installer_smoke_bundled_imports_helper_imports_all_four_formats(tmp_path):
    from dlnet.importers import _deps

    spec = importlib.util.spec_from_file_location(
        "build_installer", ROOT / "scripts" / "build_installer.py"
    )
    bi = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec.loader.exec_module(bi)
    finally:
        sys.path.remove(str(ROOT / "scripts"))

    assert callable(getattr(bi, "smoke_bundled_imports", None))
    if not all(_deps.has(mod) for mod in ("PIL", "openpyxl", "tifffile", "h5py")):
        return

    wrapper = tmp_path / "dlnet"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m dlnet "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    work = tmp_path / "work"
    work.mkdir()
    bi.smoke_bundled_imports(wrapper, work)


def test_docs_and_qa_matrix_cover_bundled_import_formats():
    install_md = (ROOT / "doc" / "install.md").read_text(encoding="utf-8")
    for tok in ("Excel", "TIFF", "HDF5", "JPEG", "Parquet", "NIfTI"):
        assert tok in install_md, f"doc/install.md missing {tok}"
    guide_md = (ROOT / "doc" / "user-guide.md").read_text(encoding="utf-8")
    assert "Installed / container" in guide_md or "Installer & container" in guide_md
    matrix = json.loads((ROOT / "qa" / "matrix" / "matrix.json").read_text(encoding="utf-8"))
    ids = {s["id"] for s in matrix["scenarios"]}
    assert "IMP-bundled-formats" in ids and "IMP-unbundled-refusals" in ids
