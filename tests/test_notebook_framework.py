"""Unit tests for the example/notebook framework (dlnet/notebook/*).

Written test-first: every module, branch, error path and fake-dependency path is exercised
without network access and without requiring the optional `dlnet[notebook]` extra.
"""

from __future__ import annotations

import builtins
import json
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest


def _block_imports(monkeypatch, blocked: set[str]):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked:
            raise ImportError(f"No module named '{top}'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def _fake_nb_modules(monkeypatch, *, fail_execute: bool = False):
    """Install lightweight in-memory fake nbformat, jupytext and nbclient modules."""
    nbformat = types.ModuleType("nbformat")
    nbformat.v4 = types.SimpleNamespace(
        new_notebook=lambda cells=None: {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": list(cells or []),
        }
    )

    def nb_read(fp, as_version=4):
        return json.loads(fp.read()) if hasattr(fp, "read") else json.loads(Path(fp).read_text())

    def nb_write(nb, fp):
        text = json.dumps(nb, indent=1)
        if hasattr(fp, "write"):
            fp.write(text)
        else:
            Path(fp).write_text(text, encoding="utf-8")

    nbformat.read = nb_read  # type: ignore[attr-defined]
    nbformat.write = nb_write  # type: ignore[attr-defined]

    jupytext = types.ModuleType("jupytext")

    def jt_read(path, fmt=None):
        from dlnet.notebook.sync import render_ipynb_from_percent

        return render_ipynb_from_percent(Path(path).read_text(encoding="utf-8"))

    def jt_write(nb, path, fmt=None):
        lines = []
        for c in nb.get("cells", []):
            if c.get("cell_type") == "markdown":
                lines.append("# %% [markdown]")
                for ln in "".join(c.get("source", [])).splitlines():
                    lines.append(f"# {ln}" if ln else "#")
            else:
                lines.append("# %%")
                lines.append("".join(c.get("source", [])))
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")

    jupytext.read = jt_read  # type: ignore[attr-defined]
    jupytext.write = jt_write  # type: ignore[attr-defined]

    nbclient = types.ModuleType("nbclient")

    class FakeClient:
        def __init__(self, nb, timeout=600, kernel_name="python3", resources=None):
            self.nb = nb
            self.timeout = timeout
            self.kernel_name = kernel_name
            self.resources = resources

        def execute(self):
            if fail_execute:
                raise RuntimeError("cell boom")
            n = 0
            for c in self.nb.get("cells", []):
                if c.get("cell_type") == "code":
                    n += 1
                    c["execution_count"] = n
            return self.nb

    nbclient.NotebookClient = FakeClient  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "nbformat", nbformat)
    monkeypatch.setitem(sys.modules, "jupytext", jupytext)
    monkeypatch.setitem(sys.modules, "nbclient", nbclient)
    return nbformat, jupytext, nbclient


# ---------------------------------------------------------------------------- sync


def test_sync_missing_extra_raises_clear_error(tmp_path, monkeypatch):
    from dlnet.notebook.sync import MissingNotebookExtra, ipynb_to_py, py_to_ipynb

    _block_imports(monkeypatch, {"jupytext", "nbformat"})
    p = tmp_path / "example.py"
    p.write_text("# %%\nprint(1)\n", encoding="utf-8")
    with pytest.raises(MissingNotebookExtra, match="pip install (jupytext|nbclient)"):
        py_to_ipynb(p)
    nb = tmp_path / "example.ipynb"
    nb.write_text("{}", encoding="utf-8")
    with pytest.raises(MissingNotebookExtra, match="pip install (jupytext|nbclient)"):
        ipynb_to_py(nb)


def test_sync_roundtrip_with_fake_jupytext_and_nbformat(tmp_path, monkeypatch):
    from dlnet.notebook.sync import (
        ipynb_to_py,
        parse_percent,
        py_to_ipynb,
        render_ipynb_from_percent,
    )

    _fake_nb_modules(monkeypatch)
    src = (
        "# preamble comment\n"
        "# %% [markdown]\n"
        "# # Title\n"
        "#\n"
        "# Body line\n"
        "raw md line\n"
        "# %%\n"
        "x = 1\n"
        "# %% [markdown]\n"
        "# ## Next\n"
    )
    cells = parse_percent(src)
    assert [c.cell_type for c in cells] == ["code", "markdown", "code", "markdown"]
    assert cells[0].source.strip() == "# preamble comment"
    assert "# Title" in cells[1].source and "Body line" in cells[1].source
    assert parse_percent("   \n") == []

    nb_dict = render_ipynb_from_percent(src)
    assert nb_dict["nbformat"] == 4 and len(nb_dict["cells"]) == 4

    py_path = tmp_path / "example.py"
    py_path.write_text(src, encoding="utf-8")
    out_nb = py_to_ipynb(py_path)
    assert out_nb == tmp_path / "example.ipynb" and out_nb.is_file()

    out_py = ipynb_to_py(out_nb, tmp_path / "roundtrip.py")
    assert out_py.is_file() and "# %% [markdown]" in out_py.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------- template + stats


def test_template_skeleton_and_verdict_and_results_sentence():
    from dlnet.notebook.template import (
        BOOTSTRAP_MARKER,
        REQUIRED_STEPS,
        benchmark_verdict,
        bootstrap_cell,
        format_results_sentence,
        skeleton,
    )

    assert len(REQUIRED_STEPS) == 8
    assert REQUIRED_STEPS[0] == "Load and visualize"
    assert REQUIRED_STEPS[-1] == "References"
    boot = bootstrap_cell("tabular/demo", seed=7)
    assert BOOTSTRAP_MARKER in boot and "SEED = 7" in boot

    src = skeleton("tabular", "demo", "Demo Example", "One-line summary.")
    assert BOOTSTRAP_MARKER in src
    pos = 0
    for step in REQUIRED_STEPS:
        idx = src.index(step, pos)
        assert idx > pos
        pos = idx

    # Multi-seed verdict with significant better, worse, and tied baselines
    bv = benchmark_verdict(
        designed_scores=[0.91, 0.92, 0.90, 0.915, 0.905],
        baseline_scores={
            "weak_baseline": [0.70, 0.72, 0.68, 0.71, 0.69],
            "strong_baseline": [0.98, 0.99, 0.97, 0.988, 0.972],
            "close_baseline": [0.909, 0.921, 0.899, 0.916, 0.904],
        },
        metric="accuracy",
    )
    assert bv["n_seeds"] == 5
    by_name = {c["baseline"]: c for c in bv["comparisons"]}
    assert by_name["weak_baseline"]["verdict"] == "better"
    assert by_name["strong_baseline"]["verdict"] == "worse"
    assert by_name["close_baseline"]["verdict"] == "no significant difference"
    sentence = format_results_sentence(bv)
    assert "accuracy" in sentence and "weak_baseline" in sentence and "5 seeds" in sentence

    # Single-seed verdict must flag Indicative, single seed
    bv1 = benchmark_verdict([0.85], {"ref": [0.80]}, metric="accuracy")
    assert bv1["n_seeds"] == 1
    assert bv1["comparisons"][0]["verdict"] == "not tested"
    s1 = format_results_sentence(bv1)
    assert "Indicative, single seed" in s1

    # Empty scores edge case and no-baselines edge case
    bv0 = benchmark_verdict([], {}, metric="accuracy")
    assert bv0["n_seeds"] == 0
    assert "no benchmark runs" in format_results_sentence(bv0).lower()

    bv_no_base = benchmark_verdict([0.85, 0.87], {}, metric="accuracy")
    assert "compared with" not in format_results_sentence(bv_no_base)


# ---------------------------------------------------------------------------- runner + results


def test_runner_missing_extra_and_fake_execution(tmp_path, monkeypatch):
    from dlnet.notebook.runner import collect_results, run_notebook
    from dlnet.notebook.sync import MissingNotebookExtra

    nb_path = tmp_path / "example.ipynb"
    nb_path.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {},
                "cells": [
                    {"cell_type": "code", "source": ["x = 1\n"], "metadata": {}, "outputs": []}
                ],
            }
        ),
        encoding="utf-8",
    )

    _block_imports(monkeypatch, {"nbclient", "nbformat"})
    with pytest.raises(MissingNotebookExtra, match="pip install (jupytext|nbclient)"):
        run_notebook(nb_path)

    _fake_nb_modules(monkeypatch, fail_execute=False)
    out_nb = tmp_path / "executed.ipynb"
    res = run_notebook(nb_path, out_path=out_nb, timeout=30)
    assert res["ok"] is True and res["cells_executed"] == 1 and out_nb.is_file()

    # Without out_path
    res2 = run_notebook(nb_path)
    assert res2["ok"] is True

    # Execution failure
    _fake_nb_modules(monkeypatch, fail_execute=True)
    res_fail = run_notebook(nb_path)
    assert res_fail["ok"] is False and "cell boom" in res_fail["error"]

    # Results collector: missing results.json
    c_missing = collect_results(tmp_path)
    assert c_missing["ok"] is False and "results.json" in c_missing["failures"][0]

    # Results collector: valid metrics within expected ranges
    (tmp_path / "results.json").write_text(
        json.dumps({"metrics": {"accuracy": 0.88, "f1": 0.86}, "sentence": "ok"}),
        encoding="utf-8",
    )
    (tmp_path / "expected.json").write_text(
        json.dumps({"metrics": {"accuracy": [0.75, 1.0], "f1": [0.70, 1.0]}}),
        encoding="utf-8",
    )
    c_ok = collect_results(tmp_path)
    assert c_ok["ok"] is True and not c_ok["failures"]

    # Out of range + missing metric
    (tmp_path / "expected.json").write_text(
        json.dumps({"metrics": {"accuracy": [0.95, 1.0], "missing_m": [0.0, 1.0]}}),
        encoding="utf-8",
    )
    c_bad = collect_results(tmp_path)
    assert c_bad["ok"] is False and len(c_bad["failures"]) == 2

    # No expected.json: ok as long as results.json exists
    (tmp_path / "expected.json").unlink()
    c_no_exp = collect_results(tmp_path)
    assert c_no_exp["ok"] is True


# ---------------------------------------------------------------------------- check + leakage


def test_check_example_structure_outputs_and_leakage(tmp_path):
    from dlnet.notebook.check import MAX_OUTPUT_BYTES, check_example, find_vietnamese
    from dlnet.notebook.sync import render_ipynb_from_percent
    from dlnet.notebook.template import skeleton

    ex = tmp_path / "good"
    ex.mkdir()
    src = skeleton("tabular", "good", "Good Example", "A clean example.")
    (ex / "example.py").write_text(src, encoding="utf-8")
    (ex / "example.ipynb").write_text(
        json.dumps(render_ipynb_from_percent(src), indent=1), encoding="utf-8"
    )
    (ex / "README.md").write_text("# Good Example\n\nRuns on synthetic data.\n", encoding="utf-8")
    (ex / "expected.json").write_text(
        json.dumps({"field": "tabular", "topic": "good", "metrics": {"accuracy": [0.5, 1.0]}}),
        encoding="utf-8",
    )

    # Clean split passes
    rng = np.random.default_rng(0)
    clean_split = {
        "Xtr": rng.normal(size=(40, 4)),
        "Xva": rng.normal(size=(10, 4)) + 10.0,
        "Xte": rng.normal(size=(10, 4)) - 10.0,
    }
    report = check_example(ex, data_split=clean_split)
    assert report["ok"] is True, report

    # Leaky split (exact duplicates) fails
    leaky_split = {
        "Xtr": clean_split["Xtr"],
        "Xva": clean_split["Xtr"][:10].copy(),
        "Xte": clean_split["Xte"],
    }
    leak_report = check_example(ex, data_split=leaky_split)
    assert leak_report["ok"] is False
    assert leak_report["leakage_warnings"]

    # Split loaded automatically from split.npz
    np.savez(ex / "split.npz", **leaky_split)
    auto_leak = check_example(ex)
    assert auto_leak["ok"] is False and auto_leak["leakage_warnings"]
    (ex / "split.npz").unlink()

    # Big stored output in example.ipynb fails
    nb = json.loads((ex / "example.ipynb").read_text(encoding="utf-8"))
    nb["cells"][0]["outputs"] = [{"output_type": "stream", "text": ["x" * (MAX_OUTPUT_BYTES + 10)]}]
    (ex / "example.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    big_report = check_example(ex)
    assert big_report["ok"] is False and any("output" in e.lower() for e in big_report["errors"])

    # Invalid JSON and invalid nbformat version in example.ipynb
    (ex / "example.ipynb").write_text("{not json", encoding="utf-8")
    bad_nb = check_example(ex)
    assert bad_nb["ok"] is False and any("ipynb" in e.lower() for e in bad_nb["errors"])

    (ex / "example.ipynb").write_text(json.dumps({"nbformat": 3, "cells": []}), encoding="utf-8")
    bad_ver = check_example(ex)
    assert bad_ver["ok"] is False and any("nbformat 4" in e for e in bad_ver["errors"])

    # Missing files, missing bootstrap, wrong step order, missing verdict
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "example.py").write_text(
        "# %%\nprint('\x6bhong \x64uoc')\n# %% [markdown]\n# ## References\n# ## Load and visualize\n",
        encoding="utf-8",
    )
    assert find_vietnamese((bad / "example.py").read_text(encoding="utf-8")) == [2]
    assert find_vietnamese("a\n# V\u00ed d\u1ee5\n") == [2]
    bad_rep = check_example(bad)
    assert bad_rep["ok"] is False
    errs = " | ".join(bad_rep["errors"]).lower()
    assert "expected.json" in errs
    assert "bootstrap" in errs
    assert "step" in errs or "order" in errs
    assert "verdict" in errs or "stats" in errs


# ---------------------------------------------------------------------------- gitops bridge & open


def test_gitops_bridge_inits_repo_and_sets_up_github(tmp_path, fake_bins, monkeypatch):
    import subprocess

    from dlnet.gitops import GhError, GitError
    from dlnet.notebook.gitops_bridge import init_project_repo, setup_github

    empty_cfg = tmp_path / "empty.gitconfig"
    empty_cfg.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty_cfg))  # no identity: DLNet sets a local one
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "a.txt").write_text("x\n", encoding="utf-8")
    res = init_project_repo(proj)
    assert res == {"initialized": True, "branch": "dev", "default_branch": "main"}
    branches = subprocess.run(
        ["git", "branch", "--show-current"], cwd=proj, capture_output=True, text=True, check=False
    ).stdout.strip()
    assert branches == "dev"
    # a second call on an existing repository changes nothing
    assert init_project_repo(proj) == {
        "initialized": False,
        "branch": "dev",
        "default_branch": "main",
    }

    # create: public by default, private on request; the repository is named after the folder
    fake_bins.script("gh", stdout="https://github.com/me/proj\n", args=["repo", "create"])
    pub = setup_github(proj, "create", "public")
    assert pub["visibility"] == "public" and pub["name"] == "proj" and pub["pushed"] is False
    assert "--public" in fake_bins.calls("gh")[-1]
    priv = setup_github(proj, "create", "private")
    assert priv["visibility"] == "private"
    assert "--private" in fake_bins.calls("gh")[-1]

    # link an existing repository: remote only, nothing is created or pushed
    fresh = tmp_path / "linked"
    fresh.mkdir()
    own_cfg = tmp_path / "own.gitconfig"
    own_cfg.write_text("[user]\n\tname = Me\n\temail = me@example.org\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(own_cfg))  # the user's identity is kept
    init_project_repo(fresh)
    linked = setup_github(fresh, "alice/linked", "public")
    assert linked == {"name": "alice/linked", "linked": True, "remote": "origin"}
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=fresh,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    assert url == "https://github.com/alice/linked.git"
    with pytest.raises(GitError, match="owner/name"):
        setup_github(fresh, "not a repo", "public")
    with pytest.raises(GitError, match="visibility"):
        setup_github(fresh, "create", "secret")
    assert GhError  # gh failures surface as GhError from dlnet.gitops


def test_open_example_writes_project_files_and_enforces_boundaries(
    tmp_path, monkeypatch, fake_bins
):
    from dlnet.notebook.open_project import open_example

    dest = tmp_path / "my-proj"
    repo_root = tmp_path / "dlnet-repo"
    ws_root = tmp_path / "dlnet-ws"
    repo_root.mkdir()
    ws_root.mkdir()

    # Refuses destination inside DLNet repo or workspace
    with pytest.raises(ValueError, match="inside"):
        open_example(
            "tabular/sample_classification",
            repo_root / "sub",
            repo_root=repo_root,
            workspace_root=ws_root,
        )
    with pytest.raises(ValueError, match="inside"):
        open_example(
            "tabular/sample_classification",
            ws_root / "sub",
            repo_root=repo_root,
            workspace_root=ws_root,
        )

    # Normal open outside repo & workspace
    res = open_example(
        "tabular/sample_classification",
        dest,
        repo_root=repo_root,
        workspace_root=ws_root,
    )
    assert Path(res["dest"]) == dest.resolve()
    for fname in (
        "example.py",
        "README.md",
        "expected.json",
        "AGENTS.md",
        ".agents/memory.md",
        ".gitignore",
        ".gitattributes",
        "dlnet.project.yaml",
    ):
        assert (dest / fname).is_file(), fname
    gitattr = (dest / ".gitattributes").read_text(encoding="utf-8")
    assert "filter=lfs" in gitattr
    proj_yaml = (dest / "dlnet.project.yaml").read_text(encoding="utf-8")
    assert "token" not in proj_yaml.lower()
    assert str(tmp_path) not in proj_yaml  # no absolute path!
    assert "tabular/sample_classification" in proj_yaml

    # Refuses non-empty destination
    with pytest.raises(FileExistsError):
        open_example(
            "tabular/sample_classification",
            dest,
            repo_root=repo_root,
            workspace_root=ws_root,
        )

    # --git initialises a real repository: main with the first commit, work on dev
    dest2 = tmp_path / "my-proj-git"
    res2 = open_example(
        "tabular/sample_classification",
        dest2,
        git=True,
        repo_root=repo_root,
        workspace_root=ws_root,
    )
    assert res2["git"]["branch"] == "dev" and (dest2 / ".git").exists()

    # --github create goes through the user's own gh (fake here); nothing is pushed
    fake_pkg = tmp_path / "fake_pkg"
    (fake_pkg / "tabular" / "mini").mkdir(parents=True)
    (fake_pkg / "tabular" / "mini" / "example.py").write_text("# %%\nx=1\n", encoding="utf-8")
    fake_bins.script("gh", stdout="https://github.com/me/my-proj-gh\n", args=["repo", "create"])
    dest3 = tmp_path / "my-proj-gh"
    res3 = open_example(
        "tabular/mini",
        dest3,
        github="create",
        visibility="private",
        repo_root=repo_root,
        workspace_root=ws_root,
        pkg_root=fake_pkg,
    )
    assert res3["git"]["initialized"] is True
    assert res3["github"]["visibility"] == "private" and res3["github"]["pushed"] is False


def test_import_source_m_mlx_ipynb_and_errors(tmp_path):
    from dlnet.notebook.catalog import import_source

    m_file = tmp_path / "demo.m"
    m_file.write_text("%% Load data\nx = 1;\n", encoding="utf-8")
    out_m = import_source(str(m_file))
    assert out_m["kind"] == "m" and "Load data" in out_m["text"]

    mlx_file = tmp_path / "demo.mlx"
    with zipfile.ZipFile(mlx_file, "w") as zf:
        zf.writestr("matlab/document.xml", "<doc><p>Step 1</p><code>y = 2;</code></doc>")
    out_mlx = import_source(str(mlx_file))
    assert out_mlx["kind"] == "mlx" and "Step 1" in out_mlx["text"] and "y = 2;" in out_mlx["text"]

    bad_mlx = tmp_path / "bad.mlx"
    with zipfile.ZipFile(bad_mlx, "w") as zf:
        zf.writestr("other.txt", "hi")
    with pytest.raises(ValueError, match="document.xml"):
        import_source(str(bad_mlx))

    nb_file = tmp_path / "demo.ipynb"
    nb_file.write_text(
        json.dumps({"nbformat": 4, "cells": [{"cell_type": "code", "source": ["z = 3\n"]}]}),
        encoding="utf-8",
    )
    out_nb = import_source(str(nb_file))
    assert out_nb["kind"] == "ipynb" and "z = 3" in out_nb["text"]

    out_text = import_source(None, text="x = 42")
    assert out_text["kind"] == "text" and "x = 42" in out_text["text"]

    with pytest.raises(ValueError, match="requires"):
        import_source(None, text=None)
    with pytest.raises(FileNotFoundError):
        import_source(str(tmp_path / "nope.m"))


def test_catalog_sync_staleness_discovery_and_workspace_edges(tmp_path):
    from dlnet.notebook.catalog import (
        check_packaged_stale,
        discover_notebook_examples,
        list_examples,
        register_example,
        sync_packaged_examples,
    )

    assert discover_notebook_examples(tmp_path / "missing") == []

    ex_root = tmp_path / "examples"
    # Depth-1 (ignored) and depth-2 (discovered, without README.md / expected.json)
    (ex_root / "top").mkdir(parents=True)
    (ex_root / "top" / "example.py").write_text("# %%\n", encoding="utf-8")
    (ex_root / "tabular" / "demo").mkdir(parents=True)
    (ex_root / "tabular" / "demo" / "example.py").write_text("# %%\n", encoding="utf-8")
    found = discover_notebook_examples(ex_root)
    assert [e.id for e in found] == ["tabular/demo"] and found[0].meta == {}

    pkg_root = tmp_path / "pkg"
    # Before sync: stale (missing index.json and example.py, pkg_root doesn't exist)
    diffs0 = check_packaged_stale(ex_root, pkg_root)
    assert any("index.json" in d for d in diffs0)

    # First sync and second sync (hits rmtree branch)
    sync_packaged_examples(ex_root, pkg_root)
    sync_packaged_examples(ex_root, pkg_root)
    assert check_packaged_stale(ex_root, pkg_root) == []

    # Bytecode Python writes next to a packaged example it ran is not a packaged file
    (pkg_root / "tabular" / "demo" / "__pycache__").mkdir()
    (pkg_root / "tabular" / "demo" / "__pycache__" / "example.cpython-312.pyc").write_bytes(b"x")
    assert check_packaged_stale(ex_root, pkg_root) == []

    # Extra unexpected file in pkg_root is caught
    (pkg_root / "stray.txt").write_text("junk", encoding="utf-8")
    diffs1 = check_packaged_stale(ex_root, pkg_root)
    assert any("unexpected packaged file" in d for d in diffs1)

    # Workspace registry pointing to a deleted folder is skipped cleanly
    ws = tmp_path / "ws"
    reg = ws / "examples" / "registry.json"
    reg.parent.mkdir(parents=True)
    reg.write_text(
        json.dumps(
            {
                "examples": [
                    {
                        "id": "tabular/gone",
                        "field": "tabular",
                        "topic": "gone",
                        "relpath": "examples/gone",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert all(e.id != "tabular/gone" for e in list_examples(workspace=ws, pkg_root=pkg_root))

    # register_example rejects invalid folder
    bad_dir = ws / "examples" / "bad"
    bad_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="failed check"):
        register_example(bad_dir, ws)


def test_data_fetch_sample_external_and_unknown(tmp_path):
    from dlnet.notebook.data_fetch import fetch_example_data

    res = fetch_example_data("tabular/sample_classification", dest=tmp_path)
    assert res["ok"] is True and Path(res["path"]).is_file()

    # External (non-sample_plugin) topic
    fake_pkg = tmp_path / "ext_pkg"
    (fake_pkg / "hsi" / "ext_demo").mkdir(parents=True)
    (fake_pkg / "hsi" / "ext_demo" / "example.py").write_text("# %%\n", encoding="utf-8")
    (fake_pkg / "hsi" / "ext_demo" / "expected.json").write_text(
        json.dumps({"data_source": "GIC Indian Pines"}), encoding="utf-8"
    )
    ext_res = fetch_example_data("hsi/ext_demo", dest=tmp_path / "out", pkg_root=fake_pkg)
    assert ext_res["mode"] == "external" and ext_res["data_source"] == "GIC Indian Pines"

    with pytest.raises(KeyError):
        fetch_example_data("tabular/no_such_topic", dest=tmp_path)
