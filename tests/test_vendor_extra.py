"""Edge cases of dlnet.vendor: fake DLNet modules, model targets, scanning, errors and the CLI."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest


def _fake(tmp_path: Path, monkeypatch, name: str, source: str, package: bool = False):
    """Register a synthetic `dlnet.<x>` module whose source is `source`."""
    leaf = name.split(".")[-1]
    path = (
        tmp_path / "fake" / name.replace(".", "_") / "__init__.py"
        if package
        else (tmp_path / "fake" / f"{leaf}.py")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    monkeypatch.setitem(sys.modules, name, mod)


def _spec(module: str, symbol: str):
    from dlnet.vendor.closure import TargetSpec

    return TargetSpec("toolbox", f"x.{symbol}", module, symbol, symbol, "x", f"ref {symbol}")


FAKE_A = """\
from __future__ import annotations
import math
import os, json
from dlnet._fv_b import helper
from ._fv_c import renamed as ren
from numpy import sqrt as sq

LIMIT = 3
LIMIT += 1


def deco(fn):
    return fn


@deco
def used_global():
    global LIMIT
    import json as j
    from os import path
    def inner():
        return 1
    class K:
        pass
    return LIMIT, j, path, inner, K, helper, ren(1), os, sq, math, json


try:
    import optional
except ImportError:
    optional = None


def uses_optional():
    return optional
"""


def test_closure_over_synthetic_modules(tmp_path: Path, monkeypatch):
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import build_closure

    _fake(tmp_path, monkeypatch, "dlnet._fv_a", FAKE_A)
    _fake(tmp_path, monkeypatch, "dlnet._fv_b", "def helper():\n    return 1\n")
    _fake(tmp_path, monkeypatch, "dlnet._fv_c", "def renamed(x):\n    return x\n")

    bundle = build_closure([_spec("dlnet._fv_a", "used_global")])
    assert sorted(bundle.files) == ["_dlnet/_fv_a.py", "_dlnet/_fv_b.py", "_dlnet/_fv_c.py"]
    src = bundle.files["_dlnet/_fv_a.py"].source
    assert "import json as j" in src and "def inner" in src and "class K" in src
    assert "LIMIT += 1" in src and "@deco" in src
    assert "from ._fv_b import helper" in src
    assert "from ._fv_c import renamed as ren" in src
    assert "from numpy import sqrt as sq" in src
    assert "import math" in src and "import json" in src
    assert "optional" not in src
    assert bundle.external_packages == {"numpy"}
    assert "# Reference: ref used_global" in src

    # a used name that only exists inside try/if cannot be copied faithfully
    with pytest.raises(VendorError, match="if/try"):
        build_closure([_spec("dlnet._fv_a", "uses_optional")])
    with pytest.raises(VendorError, match="if/try"):
        build_closure([_spec("dlnet._fv_a", "optional")])


def test_closure_follows_reexports_and_rejects_package_definitions(tmp_path: Path, monkeypatch):
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import build_closure

    _fake(
        tmp_path,
        monkeypatch,
        "dlnet._fv_pkg",
        "from ._impl import work\n\n\ndef own():\n    return 2\n",
        package=True,
    )
    _fake(tmp_path, monkeypatch, "dlnet._fv_pkg._impl", "def work():\n    return 1\n")
    bundle = build_closure([_spec("dlnet._fv_pkg", "work")])
    assert list(bundle.files) == ["_dlnet/_fv_pkg/_impl.py"]
    assert bundle.exports["x"]["work"] == {"file": "_dlnet/_fv_pkg/_impl.py", "symbol": "work"}

    with pytest.raises(VendorError, match="package __init__"):
        build_closure([_spec("dlnet._fv_pkg", "own")])

    _fake(tmp_path, monkeypatch, "dlnet._fv_ext", "from numpy import sqrt\nimport json as jj\n")
    with pytest.raises(VendorError, match="not a DLNet definition"):
        build_closure([_spec("dlnet._fv_ext", "sqrt")])
    with pytest.raises(VendorError, match="not a DLNet definition"):
        build_closure([_spec("dlnet._fv_ext", "jj")])

    _fake(tmp_path, monkeypatch, "dlnet._fv_cy1", "from dlnet._fv_cy2 import q\n")
    _fake(tmp_path, monkeypatch, "dlnet._fv_cy2", "from dlnet._fv_cy1 import q\n")
    with pytest.raises(VendorError, match="not a DLNet definition"):
        build_closure([_spec("dlnet._fv_cy1", "q")])

    _fake(
        tmp_path,
        monkeypatch,
        "dlnet._fv_user",
        "from dlnet._fv_gone import z\n\n\ndef f():\n    return z\n",
    )
    with pytest.raises(VendorError, match="could not resolve module"):
        build_closure([_spec("dlnet._fv_user", "f")])


def test_closure_conditional_definitions_are_scanned(tmp_path: Path, monkeypatch):
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import build_closure

    src = (
        "if True:\n    A = 1\nelse:\n    A = 2\n\n"
        "try:\n    B = 1\nexcept ValueError:\n    B = 2\nfinally:\n    C = 3\n\n\n"
        "def f():\n    return B\n"
    )
    _fake(tmp_path, monkeypatch, "dlnet._fv_cond", src)
    with pytest.raises(VendorError, match="if/try"):
        build_closure([_spec("dlnet._fv_cond", "f")])


def test_resolve_target_registry_edge_cases(monkeypatch):
    from dlnet import toolbox
    from dlnet.toolbox import DEFAULT_REGISTRY, ToolboxEntry
    from dlnet.toolbox.hsi.spectral import sam
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import resolve_target

    toolbox.list_entries()  # load the built-ins before patching
    for name in ("a.dup", "b.dup"):
        entry = ToolboxEntry(name, name[0], "s", sam)
        monkeypatch.setitem(DEFAULT_REGISTRY._entries, name, entry)
    with pytest.raises(VendorError, match="ambiguous"):
        resolve_target("dup")

    outside = ToolboxEntry("ext.thing", "ext", "s", lambda: 0)
    monkeypatch.setitem(DEFAULT_REGISTRY._entries, "ext.thing", outside)
    with pytest.raises(VendorError, match="not from DLNet"):
        resolve_target("ext.thing")

    solo = ToolboxEntry("solo", "misc", "s", sam)
    monkeypatch.setitem(DEFAULT_REGISTRY._entries, "solo", solo)
    assert resolve_target("solo").public_name == "solo"


def _model_dir(root: Path, name: str, source: str) -> Path:
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "model.py").write_text(source, encoding="utf-8")
    return d


MODEL_SRC = "import numpy as np\nimport torch\nfrom torch import nn\n\n\ndef build_model():\n    return nn.Linear(4, 2)\n"


def test_model_target_end_to_end(tmp_path: Path):
    from dlnet.vendor import VendorError, add, check, update
    from dlnet.vendor.closure import build_closure, resolve_target

    _model_dir(tmp_path, "top1_net", MODEL_SRC.replace("\n", "\r\n"))
    _model_dir(tmp_path, "7up", "def build_model():\n    return None")
    spec = resolve_target("model:runs/top1_net", project_dir=tmp_path)
    assert spec.canonical == "model:runs/top1_net/model.py"
    assert resolve_target(spec.canonical, project_dir=tmp_path) == spec
    assert resolve_target("model:runs/7up", project_dir=tmp_path).public_name == "m_7up"
    bundle = build_closure([spec])
    src = bundle.files["models/top1_net.py"].source
    assert "\r" not in src and src.endswith("\n")
    assert bundle.external_packages == {"numpy", "torch"}
    assert bundle.exports["models"]["top1_net"]["symbol"] == ""

    res = add(tmp_path, ["model:runs/top1_net"])
    assert "models/top1_net.py" in res["files"]
    assert (tmp_path / "lib" / "models" / "__init__.py").is_file()
    assert check(tmp_path) == []
    assert update(tmp_path)["updated"] == []

    # a second model with the same public name in another place is refused
    other = tmp_path / "elsewhere" / "top1_net"
    other.mkdir(parents=True)
    (other / "model.py").write_text("def build_model():\n    return None\n", encoding="utf-8")
    with pytest.raises(VendorError, match="two targets"):
        build_closure([spec, resolve_target(f"model {other / 'model.py'}", project_dir=tmp_path)])

    # a model outside the project is written with its absolute path; a plain file uses its stem
    loose = tmp_path.parent / f"{tmp_path.name}_loose.py"
    loose.write_text("def build_model():\n    return None\n", encoding="utf-8")
    try:
        s = resolve_target(f"model:{loose}", project_dir=tmp_path)
        assert s.public_name == f"{tmp_path.name}_loose" and s.name == f"model:{loose.as_posix()}"
    finally:
        loose.unlink()

    # relative project path default (cwd) and a directory given directly
    assert resolve_target(f"model:{tmp_path / 'runs' / 'top1_net'}").model_path.name == "model.py"

    _model_dir(tmp_path, "rel", "from .zoo import x\n")
    with pytest.raises(VendorError, match="relative import"):
        resolve_target("model:runs/rel", project_dir=tmp_path)
    _model_dir(tmp_path, "fromdl", "from dlnet.zoo import x\n")
    with pytest.raises(VendorError, match="imports dlnet"):
        resolve_target("model:runs/fromdl", project_dir=tmp_path)


def test_add_protects_files_and_requirements(tmp_path: Path):
    from dlnet.vendor import VendorError, add, check, update
    from dlnet.vendor.manifest import sha256_lf

    (tmp_path / "requirements.txt").write_text("pandas\n", encoding="utf-8")
    res = add(tmp_path, ["hsi.pca"])
    assert res["requirements_file"] == "lib/requirements.txt"
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "pandas\n"

    # a file DLNet would write that the project already has (and is not tracked) is not overwritten
    other = tmp_path / "other"
    (other / "lib" / "hsi").mkdir(parents=True)
    (other / "lib" / "hsi" / "io.py").write_text("mine = 1\n", encoding="utf-8")
    with pytest.raises(VendorError, match="untracked|hand-edited"):
        add(other, ["hsi.pca"])
    add(other, ["hsi.pca"], force=True)
    assert "mine" not in (other / "lib" / "hsi" / "io.py").read_text(encoding="utf-8")

    # hand-edited file blocks an add of another target unless forced
    tpath = tmp_path / "lib" / "hsi" / "io.py"
    tpath.write_text(tpath.read_text(encoding="utf-8") + "# edit\n", encoding="utf-8")
    with pytest.raises(VendorError, match="hand-edited"):
        add(tmp_path, ["hsi.sam"])

    # files that left the closure are removed on update; an edited one blocks it
    tpath.write_text(tpath.read_text(encoding="utf-8").replace("# edit\n", ""), encoding="utf-8")
    mpath = tmp_path / "lib" / "MANIFEST.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    stale = tmp_path / "lib" / "gone.py"
    stale.write_text("x = 1\n", encoding="utf-8")
    manifest["files"]["gone.py"] = {
        "origin": "dlnet.old",
        "sha256": sha256_lf("x = 1\n"),
        "symbols": [],
        "references": [],
    }
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    stale.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(VendorError, match="gone.py"):
        update(tmp_path)
    res = update(tmp_path, force=True)
    assert res["removed"] == ["gone.py"] and not stale.exists()
    assert check(tmp_path) == []


def test_check_reports_every_problem_kind(tmp_path: Path):
    from dlnet.vendor import add, check

    add(tmp_path, ["hsi.pca"])
    lib = tmp_path / "lib"
    (lib / "broken.py").write_text("def (:\n", encoding="utf-8")
    (lib / "leaves.py").write_text("from ... import x\n", encoding="utf-8")
    (lib / "hsi" / "bad_rel.py").write_text(
        "from .missing_mod import q\nfrom .io import nonexistent\nfrom . import io\n"
        "from .. import hsi\nfrom dlnet.zoo import z\nimport dlnet.cli\n",
        encoding="utf-8",
    )
    (lib / "nolib.py").write_text("from . import hsi\nfrom .. import q\n", encoding="utf-8")
    msgs = {(p.code, p.path) for p in check(tmp_path)}
    assert ("VENDOR_SYNTAX", "broken.py") in msgs
    assert ("VENDOR_BROKEN_IMPORT", "leaves.py") in msgs
    codes = [p.code for p in check(tmp_path) if p.path == "hsi/bad_rel.py"]
    assert codes.count("VENDOR_BROKEN_IMPORT") == 2
    assert codes.count("VENDOR_DLNET_IMPORT") == 2
    assert str(check(tmp_path)[0]).startswith(("error", "warning"))

    # a usage the toolbox does not know is ignored; an unvendored real function is reported
    (tmp_path / "use.py").write_text(
        "from lib import hsi, models, env_check\n"
        "hsi.pca\nhsi.not_a_function\nmodels.whatever\nhsi.sam\n",
        encoding="utf-8",
    )
    missing = [p for p in check(tmp_path) if p.code == "VENDOR_MISSING_SYMBOL"]
    assert len(missing) == 1 and "hsi.sam" in missing[0].message


def test_check_bad_manifest_and_stray_lib(tmp_path: Path):
    from dlnet.vendor import VendorError, add, check, update

    (tmp_path / "lib").mkdir()
    assert check(tmp_path) == []  # a lib/ that is not ours is left alone
    mpath = tmp_path / "lib" / "MANIFEST.json"
    mpath.write_text("{not json", encoding="utf-8")
    assert check(tmp_path)[0].code == "VENDOR_BAD_MANIFEST"
    mpath.write_text("[]", encoding="utf-8")
    assert check(tmp_path)[0].code == "VENDOR_BAD_MANIFEST"
    with pytest.raises(VendorError, match="not a dlnet vendor manifest"):
        update(tmp_path)
    with pytest.raises(VendorError, match="unknown vendor target"):
        add(tmp_path / "x", ["no.such_thing"])


def test_scan_notebooks_scripts_and_import_forms(tmp_path: Path):
    from dlnet.vendor import sync
    from dlnet.vendor.scan import known_packages, scan_project, uses_in_source

    known = known_packages()
    src = (
        "import lib.hsi as h\nimport dlnet.toolbox.hsi as dh\nimport lib.unknown as u\n"
        "import dlnet.toolbox as tb\nimport numpy as np\nfrom dlnet.toolbox import hsi\n"
        "from dlnet.toolbox.hsi.transform import mnf\nfrom lib.unknown import nothing\n"
        "from . import rel\nfrom dlnet import cli\nfrom lib import env_check\n"
        "h.pca\ndh.sam\nu.x\nlib.hsi.sid\nlib.other.y\nhsi.fcls\nnp.zeros\n"
    )
    assert uses_in_source(src, known) == {
        ("hsi", "pca"),
        ("hsi", "sam"),
        ("hsi", "sid"),
        ("hsi", "fcls"),
        ("hsi", "mnf"),
    }
    with pytest.raises(SyntaxError):
        uses_in_source("def (:", known)

    (tmp_path / "ok.py").write_text("from lib.hsi import pca, not_a_function\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not python", encoding="utf-8")
    for skipped in (".git", "runs", ".hidden"):
        (tmp_path / skipped).mkdir()
        (tmp_path / skipped / "x.py").write_text("from lib.hsi import colorize\n", encoding="utf-8")
    cells = [
        {"cell_type": "markdown", "source": "from lib.hsi import sid"},
        {"cell_type": "code", "source": "%%bash\nfrom lib.hsi import sid"},
        {"cell_type": "code", "source": "%matplotlib inline\n!pip list\nfrom lib.hsi import mnf"},
        {"cell_type": "code", "source": ["from lib.hsi import sam\n", "x = (\n"]},
    ]
    (tmp_path / "nb.ipynb").write_text(json.dumps({"cells": cells}), encoding="utf-8")
    (tmp_path / "bad.ipynb").write_text("{broken", encoding="utf-8")
    (tmp_path / "list.ipynb").write_text("[]", encoding="utf-8")
    usage = scan_project(tmp_path)
    assert usage.uses == {("hsi", "pca"), ("hsi", "mnf"), ("hsi", "not_a_function")}
    assert usage.scanned_files == 4
    assert [u.split(":")[0] for u in usage.unread] == ["bad.ipynb", "list.ipynb", "nb.ipynb"]

    res = sync(tmp_path)
    assert res["added"] == ["hsi.mnf", "hsi.pca"] and res["scanned_files"] == 4


def test_cli_edge_cases(tmp_path: Path, capsys):
    from dlnet import cli

    with pytest.raises(SystemExit):
        cli.main(["vendor", "add", "--project", str(tmp_path)])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(["vendor", "update", "--project", str(tmp_path)])
    capsys.readouterr()

    _model_dir(tmp_path, "net", MODEL_SRC)
    assert (
        cli.main(["vendor", "add", "model", "runs/net", "hsi.pca", "--project", str(tmp_path)]) == 0
    )
    assert "model:runs/net/model.py" in capsys.readouterr().out
    assert cli.main(["vendor", "check", "--project", str(tmp_path)]) == 0
    assert "vendor check: ok" in capsys.readouterr().out

    manifest = tmp_path / "lib" / "MANIFEST.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["dlnet_version"] = "0.0.1"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["vendor", "check", "--project", str(tmp_path)]) == 0  # a warning only
    assert "VENDOR_STALE" in capsys.readouterr().out
    assert cli.main(["vendor", "check", "--project", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["code"] == "VENDOR_STALE"

    (tmp_path / "use.py").write_text("from lib.hsi import sam\n", encoding="utf-8")
    assert cli.main(["vendor", "sync", "--project", str(tmp_path)]) == 0
    assert "vendored: hsi.sam" in capsys.readouterr().out
    assert cli.main(["vendor", "update", "--project", str(tmp_path), "--json"]) == 0
    assert "updated" in json.loads(capsys.readouterr().out)
    assert cli.main(["vendor", "update", "--project", str(tmp_path)]) == 0
    assert "up to date" in capsys.readouterr().out

    stale = tmp_path / "lib" / "gone.py"
    stale.write_text("x = 1\n", encoding="utf-8")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    from dlnet.vendor.manifest import sha256_lf

    data["files"]["gone.py"] = {"origin": "x", "sha256": sha256_lf("x = 1\n")}
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["vendor", "update", "--project", str(tmp_path)]) == 0
    assert "removed: gone.py" in capsys.readouterr().out


def test_problem_string_and_bootstrap_without_packages():
    from dlnet.vendor import Problem, bootstrap_cells

    assert str(Problem("C", "error", "m", "a.py")) == "error C a.py: m"
    assert str(Problem("C", "warning", "m")) == "warning C m"
    cells = bootstrap_cells()
    assert len(cells) == 2 and "from lib import" not in cells[0]["source"]


def test_two_toolbox_targets_with_one_public_name_are_refused(monkeypatch):
    from dlnet import toolbox
    from dlnet.toolbox import DEFAULT_REGISTRY, ToolboxEntry
    from dlnet.toolbox.hsi.spectral import sam
    from dlnet.vendor import VendorError
    from dlnet.vendor.closure import build_closure, resolve_target

    toolbox.list_entries()
    monkeypatch.setitem(
        DEFAULT_REGISTRY._entries, "hsi2.pca", ToolboxEntry("hsi2.pca", "hsi", "s", sam)
    )
    with pytest.raises(VendorError, match="lib.hsi.pca"):
        build_closure([resolve_target("hsi.pca"), resolve_target("hsi2.pca")])
