"""Tests for dlnet.vendor AST closure, target resolution, and import rewriting."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import pytest


def test_resolve_toolbox_and_zoo_and_model_targets(tmp_path: Path):
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import resolve_target

    t_hsi = resolve_target("hsi.pca")
    assert t_hsi.kind == "toolbox"
    assert t_hsi.name == "hsi.pca"
    assert t_hsi.module == "dlnet.toolbox.hsi.transform"
    assert t_hsi.symbol == "pca"
    assert t_hsi.public_name == "pca"
    assert t_hsi.lib_subpkg == "hsi"
    assert "Hotelling" in t_hsi.reference

    t_zoo = resolve_target("se")
    assert t_zoo.kind == "zoo"
    assert t_zoo.name == "zoo.se"
    assert t_zoo.module == "dlnet.zoo.ops_cnn"
    assert t_zoo.symbol == "_se"
    assert t_zoo.public_name == "se"
    assert t_zoo.lib_subpkg == "zoo"

    t_zoo2 = resolve_target("zoo.se")
    assert t_zoo2 == t_zoo

    # Standalone exported model
    model_dir = tmp_path / "runs" / "exp1" / "top1_net"
    model_dir.mkdir(parents=True)
    (model_dir / "model.py").write_text(
        '"""Standalone model."""\nimport torch\nfrom torch import nn\n'
        "def build_model(): return nn.Linear(4, 2)\n",
        encoding="utf-8",
    )
    t_model = resolve_target("model:runs/exp1/top1_net", project_dir=tmp_path)
    assert t_model.kind == "model"
    assert t_model.lib_subpkg == "models"
    assert t_model.public_name == "top1_net"
    assert t_model.model_path == model_dir / "model.py"

    # Also supports space syntax "model <run>/<design>" and direct .py path
    t_model2 = resolve_target(f"model {model_dir / 'model.py'}", project_dir=tmp_path)
    assert t_model2.model_path == model_dir / "model.py"

    # Model importing dlnet is rejected
    bad_dir = tmp_path / "runs" / "bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "model.py").write_text("import dlnet\ndef build_model(): pass\n", encoding="utf-8")
    with pytest.raises(VendorError, match="imports dlnet"):
        resolve_target("model:runs/bad", project_dir=tmp_path)

    # Missing model path
    with pytest.raises(VendorError, match="model file not found"):
        resolve_target("model:runs/missing", project_dir=tmp_path)

    # Unknown target
    with pytest.raises(VendorError, match="unknown vendor target"):
        resolve_target("totally.nonexistent_fn")


def test_closure_exact_dependencies_for_hsi_pca():
    """Vendoring hsi.pca pulls only pca, _canonical_sign, and _as_cube (no scipy, no mnf)."""
    from dlnet.vendor.closure import build_closure, resolve_target

    bundle = build_closure([resolve_target("hsi.pca")])

    assert sorted(bundle.files) == ["hsi/io.py", "hsi/transform.py"]
    transform_src = bundle.files["hsi/transform.py"].source
    io_src = bundle.files["hsi/io.py"].source

    # Exact symbols only: no mnf, no read_cube, no colorize, no scipy
    assert "def pca(" in transform_src
    assert "def _canonical_sign(" in transform_src
    assert "def mnf(" not in transform_src
    assert "scipy" not in transform_src
    assert "from .io import _as_cube" in transform_src

    assert "def _as_cube(" in io_src
    assert "def read_cube(" not in io_src
    assert "def colorize(" not in io_src

    # Header has origin, version, experimental UNLICENSED note
    assert "Origin: dlnet.toolbox.hsi.transform" in transform_src
    assert "EXPERIMENTAL" in transform_src
    assert "UNLICENSED" in transform_src

    # External requirements: numpy only (no torch, no scipy)
    assert bundle.external_packages == {"numpy"}

    # Static AST: zero dlnet imports
    for rel, vf in bundle.files.items():
        tree = ast.parse(vf.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("dlnet"), rel
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("dlnet"), rel


def test_closure_hsi_mnf_pulls_scipy():
    """Vendoring hsi.mnf pulls scipy in addition to numpy."""
    from dlnet.vendor.closure import build_closure, resolve_target

    bundle = build_closure([resolve_target("hsi.mnf")])
    assert "scipy" in bundle.external_packages
    assert "numpy" in bundle.external_packages
    assert "def mnf(" in bundle.files["hsi/transform.py"].source
    assert "def pca(" not in bundle.files["hsi/transform.py"].source


def test_closure_zoo_block_rewrites_imports_and_strips_op_decorator():
    """Vendoring a zoo block strips @op(...) and rewrites cross-module zoo imports."""
    from dlnet.vendor.closure import build_closure, resolve_target

    bundle = build_closure([resolve_target("se")])
    assert "zoo/ops_cnn.py" in bundle.files
    assert "zoo/ops_basic.py" in bundle.files
    assert "zoo/core.py" in bundle.files

    cnn_src = bundle.files["zoo/ops_cnn.py"].source
    assert "@op(" not in cnn_src
    assert "def _se(" in cnn_src
    assert "class SE(" in cnn_src
    assert "from .core import ND" in cnn_src
    assert "from .ops_basic import ACTS, CONV" in cnn_src
    assert "torch" in bundle.external_packages


def test_closure_fails_on_unresolvable_or_local_dlnet_import(tmp_path: Path, monkeypatch):
    """A function with a local dlnet import or module-level dlnet import fails cleanly."""
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import TargetSpec, build_closure

    # Create synthetic modules under dlnet._fake_vendor_test
    pkg_dir = tmp_path / "_fake_vendor"
    pkg_dir.mkdir()
    mod_local = pkg_dir / "local_imp.py"
    mod_local.write_text(
        "def bad_local():\n    import dlnet.cli\n    return dlnet.cli\n",
        encoding="utf-8",
    )
    mod_rel_local = pkg_dir / "rel_local.py"
    mod_rel_local.write_text(
        "def bad_rel():\n    from . import something\n    return something\n",
        encoding="utf-8",
    )
    mod_modimp = pkg_dir / "mod_imp.py"
    mod_modimp.write_text(
        "import dlnet.cli as c\ndef bad_mod():\n    return c\n",
        encoding="utf-8",
    )
    mod_missing_sym = pkg_dir / "missing_sym.py"
    mod_missing_sym.write_text(
        "from dlnet.toolbox.hsi.io import does_not_exist\ndef bad_sym():\n    return does_not_exist\n",
        encoding="utf-8",
    )

    for name, path in [
        ("dlnet._fake_local", mod_local),
        ("dlnet._fake_rel", mod_rel_local),
        ("dlnet._fake_mod", mod_modimp),
        ("dlnet._fake_sym", mod_missing_sym),
    ]:
        m = types.ModuleType(name)
        m.__file__ = str(path)
        monkeypatch.setitem(sys.modules, name, m)

    with pytest.raises(VendorError, match="dlnet"):
        build_closure(
            [
                TargetSpec(
                    "toolbox", "x.bad_local", "dlnet._fake_local", "bad_local", "bad_local", "x"
                )
            ]
        )

    with pytest.raises(VendorError, match="relative import"):
        build_closure(
            [TargetSpec("toolbox", "x.bad_rel", "dlnet._fake_rel", "bad_rel", "bad_rel", "x")]
        )

    with pytest.raises(VendorError, match="dlnet"):
        build_closure(
            [TargetSpec("toolbox", "x.bad_mod", "dlnet._fake_mod", "bad_mod", "bad_mod", "x")]
        )

    with pytest.raises(VendorError, match="could not resolve"):
        build_closure(
            [TargetSpec("toolbox", "x.bad_sym", "dlnet._fake_sym", "bad_sym", "bad_sym", "x")]
        )


def test_closure_supports_plot_toolbox_domain(monkeypatch):
    """Registered plot.* functions resolve and vendor under lib/plot/."""
    from dlnet.toolbox import DEFAULT_REGISTRY

    # Use an existing real function from dlnet.toolbox.hsi.spectral to avoid fake file issues
    from dlnet.toolbox.hsi.spectral import sam
    from dlnet.vendor.closure import build_closure, resolve_target

    monkeypatch.setitem(
        DEFAULT_REGISTRY._entries,
        "plot.demo_angle",
        DEFAULT_REGISTRY.register(
            "plot.demo_angle",
            domain="plot",
            summary="Demo plot entry.",
            citation="Demo (2025)",
        )(sam)
        and DEFAULT_REGISTRY._entries["plot.demo_angle"],
    )
    spec = resolve_target("plot.demo_angle")
    assert spec.lib_subpkg == "plot"
    assert spec.public_name == "demo_angle"
    bundle = build_closure([spec])
    assert any(p.endswith("spectral.py") for p in bundle.files)
