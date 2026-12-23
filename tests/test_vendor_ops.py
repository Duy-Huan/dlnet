"""Tests for dlnet.vendor add, sync, check, update, manifest, bootstrap, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_add_writes_manifest_licenses_requirements_and_lib(tmp_path: Path):
    from dlnet import __version__
    from dlnet.vendor import add, check
    from dlnet.vendor.manifest import sha256_lf

    res = add(tmp_path, ["hsi.pca"])
    assert res["dlnet_version"] == __version__
    assert "hsi.pca" in res["targets"]
    assert "numpy>=1.24" in res["requirements"]
    assert all(not r.startswith("scipy") for r in res["requirements"])

    manifest_path = tmp_path / "lib" / "MANIFEST.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["dlnet_version"] == __version__
    assert manifest["experimental"] is True
    assert "hsi/transform.py" in manifest["files"]
    assert "hsi/io.py" in manifest["files"]

    # Manifest hashes match LF-normalised file contents
    for rel, meta in manifest["files"].items():
        content = (tmp_path / "lib" / rel).read_text(encoding="utf-8")
        assert meta["sha256"] == sha256_lf(content)

    # License README exists and documents UNLICENSED + experimental
    lic = (tmp_path / "lib" / "LICENSES" / "README.md").read_text(encoding="utf-8")
    assert "UNLICENSED" in lic
    assert "experimental" in lic.lower()
    assert "Hotelling" in lic

    # requirements.txt generated with minimal deps
    reqs = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert "numpy>=1.24" in reqs
    assert "torch" not in reqs

    # Clean check reports zero problems
    assert check(tmp_path) == []


def test_check_detects_hand_edit_missing_file_stale_version_and_dlnet_import(tmp_path: Path):
    from dlnet.vendor import add, check

    add(tmp_path, ["hsi.pca"])

    # 1. Hand-edit detection
    tpath = tmp_path / "lib" / "hsi" / "transform.py"
    orig = tpath.read_text(encoding="utf-8")
    tpath.write_text(orig + "\n# hand edited\n", encoding="utf-8")
    probs = check(tmp_path)
    codes = {p.code for p in probs}
    assert "VENDOR_MODIFIED" in codes

    # Restore original
    tpath.write_text(orig, encoding="utf-8")
    assert check(tmp_path) == []

    # 2. Stale DLNet version
    mpath = tmp_path / "lib" / "MANIFEST.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["dlnet_version"] = "0.0.1"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    probs = check(tmp_path)
    assert any(p.code == "VENDOR_STALE" and p.severity == "warning" for p in probs)

    # Restore manifest
    add(tmp_path, ["hsi.pca"], force=True)

    # 3. Missing vendored file
    (tmp_path / "lib" / "hsi" / "io.py").unlink()
    probs = check(tmp_path)
    codes = {p.code for p in probs}
    assert "VENDOR_MISSING_FILE" in codes
    assert "VENDOR_BROKEN_IMPORT" in codes

    # 4. Forbidden dlnet import inside lib/
    add(tmp_path, ["hsi.pca"], force=True)
    (tmp_path / "lib" / "extra_bad.py").write_text("import dlnet\n", encoding="utf-8")
    probs = check(tmp_path)
    assert any(p.code == "VENDOR_DLNET_IMPORT" for p in probs)


def test_update_shows_diff_and_refuses_hand_edit_without_force(tmp_path: Path):
    from dlnet.vendor import VendorError, add, update

    # Update before any manifest fails
    with pytest.raises(VendorError, match="MANIFEST.json"):
        update(tmp_path)

    add(tmp_path, ["hsi.pca"])

    # No-op update when up to date
    res = update(tmp_path)
    assert res["updated"] == []
    assert "hsi/transform.py" in res["unchanged"]

    # Hand-edited file blocks update without --force
    tpath = tmp_path / "lib" / "hsi" / "transform.py"
    tpath.write_text(tpath.read_text(encoding="utf-8") + "\n# local edit\n", encoding="utf-8")
    with pytest.raises(VendorError, match="hand-edited"):
        update(tmp_path)

    # With --force, update overwrites and returns unified diff
    res2 = update(tmp_path, force=True)
    assert "hsi/transform.py" in res2["updated"]
    assert "-# local edit" in res2["diffs"]["hsi/transform.py"]


def test_sync_scans_python_scripts_and_notebooks(tmp_path: Path):
    from dlnet.vendor import check, sync

    # Python script referencing lib.hsi.pca and dlnet.hsi.sam
    (tmp_path / "run.py").write_text(
        "from lib import hsi\n"
        "from dlnet.toolbox.hsi import sam\n"
        "def f(c, ref):\n"
        "    return hsi.pca(c), sam(c, ref)\n",
        encoding="utf-8",
    )
    # Notebook referencing lib.hsi.colorize
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": ["# Demo\n"]},
            {
                "cell_type": "code",
                "metadata": {},
                "outputs": [],
                "execution_count": None,
                "source": ["from lib.hsi import colorize\n", "rgb = colorize(cube)\n"],
            },
        ],
    }
    (tmp_path / "demo.ipynb").write_text(json.dumps(nb), encoding="utf-8")

    # Before sync, check flags missing vendored symbols
    pre_probs = check(tmp_path)
    assert any(p.code == "VENDOR_MISSING_SYMBOL" for p in pre_probs)

    res = sync(tmp_path)
    assert sorted(res["added"]) == ["hsi.colorize", "hsi.pca", "hsi.sam"]
    assert res["scanned_files"] == 2

    # Second sync is a no-op
    res2 = sync(tmp_path)
    assert res2["added"] == []
    assert sorted(res2["already_present"]) == ["hsi.colorize", "hsi.pca", "hsi.sam"]


def test_bootstrap_cell_generator_and_env_check(tmp_path: Path):
    from dlnet.vendor import add, bootstrap_cells, bootstrap_percent

    cells = bootstrap_cells(["hsi"])
    assert len(cells) == 2
    assert cells[0]["cell_type"] == "code"
    assert "sys.path" in cells[0]["source"]
    assert "from lib import hsi" in cells[0]["source"]
    assert "lib.env_check()" in cells[1]["source"]

    pct = bootstrap_percent(["hsi", "zoo"], include_env_check=False)
    assert "# %%" in pct
    assert "from lib import hsi, zoo" in pct
    assert "env_check" not in pct

    # Generated lib/__init__.py exposes env_check()
    add(tmp_path, ["hsi.pca"])
    init_src = (tmp_path / "lib" / "__init__.py").read_text(encoding="utf-8")
    assert "def env_check(" in init_src


def test_cli_vendor_add_check_sync_update(tmp_path: Path, capsys):
    from dlnet import cli

    # add
    rc = cli.main(["vendor", "add", "hsi.pca", "--project", str(tmp_path), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert "hsi.pca" in out["targets"]

    # check (clean -> 0)
    rc = cli.main(["vendor", "check", "--project", str(tmp_path), "--json"])
    assert rc == 0
    probs = json.loads(capsys.readouterr().out)
    assert probs == []

    # hand edit -> check returns 1
    tpath = tmp_path / "lib" / "hsi" / "transform.py"
    tpath.write_text(tpath.read_text(encoding="utf-8") + "\n# edit\n", encoding="utf-8")
    rc = cli.main(["vendor", "check", "--project", str(tmp_path)])
    assert rc == 1
    assert "VENDOR_MODIFIED" in capsys.readouterr().out

    # update with --force -> 0
    rc = cli.main(["vendor", "update", "--project", str(tmp_path), "--force"])
    assert rc == 0
    assert "hsi/transform.py" in capsys.readouterr().out

    # sync -> 0
    rc = cli.main(["vendor", "sync", "--project", str(tmp_path)])
    assert rc == 0
    assert "up to date" in capsys.readouterr().out.lower()
