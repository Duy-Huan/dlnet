"""Clean-clone and static AST verification tests for dlnet.vendor."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from dlnet.cli_util import child_env


def _git(cwd: Path, *args: str) -> None:
    env = child_env()
    env.setdefault("GIT_AUTHOR_NAME", "Test")
    env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    env.setdefault("GIT_COMMITTER_NAME", "Test")
    env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    r = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, f"git {' '.join(args)} failed:\n{r.stdout}\n{r.stderr}"


def test_clean_clone_runs_with_python_isolated_and_no_dlnet(tmp_path: Path):
    """Vendor a closure, commit to git, clone elsewhere, run with python -I and no dlnet."""
    from dlnet.vendor import add
    from dlnet.vendor.manifest import sha256_lf

    has_torch = importlib.util.find_spec("torch") is not None
    targets = ["hsi.pca", "se"] if has_torch else ["hsi.pca"]

    src_repo = tmp_path / "src_project"
    src_repo.mkdir()
    add(src_repo, targets)

    # Static AST check: zero dlnet imports under lib/
    for py_file in sorted((src_repo / "lib").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "dlnet" and not alias.name.startswith("dlnet."), py_file
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "dlnet" and not mod.startswith("dlnet."), py_file

    # Manifest hash check
    manifest = json.loads((src_repo / "lib" / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel, meta in manifest["files"].items():
        text = (src_repo / "lib" / rel).read_text(encoding="utf-8")
        assert sha256_lf(text) == meta["sha256"]

    # Write a standalone runner script using only lib/ (and asserting dlnet is NOT importable)
    runner_lines = [
        "import importlib.util, sys",
        "from pathlib import Path",
        "sys.path.insert(0, str(Path(__file__).resolve().parent))",
        "assert importlib.util.find_spec('dlnet') is None, 'dlnet must not be on sys.path'",
        "import numpy as np",
        "import lib",
        "from lib import hsi",
        "assert lib.env_check() == []",
        "cube = np.arange(4 * 4 * 5, dtype=np.float64).reshape(4, 4, 5)",
        "scores, comps, evr = hsi.pca(cube, n_components=2)",
        "assert scores.shape == (4, 4, 2)",
        "assert comps.shape == (2, 5)",
        "assert abs(float(evr.sum()) - 1.0) < 1e-6 or float(evr.sum()) <= 1.0",
    ]
    if has_torch:
        runner_lines += [
            "import torch",
            "from lib import zoo",
            "block = zoo.se((8, 4, 4), 'map', ratio=0.5)",
            "out = block(torch.zeros(2, 8, 4, 4))",
            "assert tuple(out.shape) == (2, 8, 4, 4)",
        ]
    runner_lines.append("print('CLEAN_CLONE_OK')")
    (src_repo / "run_check.py").write_text("\n".join(runner_lines) + "\n", encoding="utf-8")

    # Commit into git and clone into a brand new directory
    _git(src_repo, "init")
    _git(src_repo, "add", ".")
    _git(src_repo, "commit", "-m", "initial vendored project")

    clone_dir = tmp_path / "cloned_project"
    _git(tmp_path, "clone", str(src_repo), str(clone_dir))

    # Run with `python -I` (isolated mode: ignores PYTHONPATH, user site, cwd)
    # Also ensure dlnet is not importable by running from a clean cwd
    # If dlnet happens to be installed in site-packages of the test python, block it via a
    # sitecustomize-free wrapper that strips any path containing dlnet before importing.
    env = child_env()
    env.pop("PYTHONPATH", None)
    # Drop every sys.path entry that holds a dlnet package, and the import finders of an
    # editable install (`pip install -e .` puts a finder on sys.meta_path that `-I` keeps and
    # that ignores sys.path), then run the script in the clone.
    filter_cmd = (
        "import os, sys, runpy; "
        "sys.path[:] = [p for p in sys.path if not os.path.isdir(os.path.join(p, 'dlnet'))]; "
        "sys.meta_path[:] = [f for f in sys.meta_path "
        "if not getattr(f, '__module__', '').startswith('__editable__')]; "
        "sys.path_hooks[:] = [h for h in sys.path_hooks "
        "if not getattr(h, '__module__', '').startswith('__editable__')]; "
        "sys.path_importer_cache.clear(); "
        f"runpy.run_path({str(clone_dir / 'run_check.py')!r}, run_name='__main__')"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", filter_cmd],
        cwd=str(clone_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, f"clean clone run failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    assert "CLEAN_CLONE_OK" in r.stdout
    assert os.path.isdir(clone_dir / "lib")
