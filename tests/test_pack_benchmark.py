"""v2.17.0 follow-up: `dlnet pack` of a benchmark (`dlnet benchmark`, v2.19.0), the main table of a
paper. Real CLI: a design, a benchmark of a network in TWO files against its baselines, the pack and
its checks. Real trainings (2 epochs, 3 seeds), a few minutes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile

import pytest
from test_pack_e2e import copy_pack, edited, reseal, run, table

pytestmark = pytest.mark.e2e

BLOCKS = '''"""The blocks of my network (plain PyTorch)."""
from torch import nn


def body(in_dim, width, out_dim):
    return nn.Sequential(nn.Linear(in_dim, width), nn.Tanh(), nn.Linear(width, out_dim))
'''
MYMODEL = """import blocks
from torch import nn


class Net(nn.Module):
    def __init__(self, in_dim, out_dim, width=16):
        super().__init__()
        self.body = blocks.body(in_dim, width, out_dim)

    def forward(self, x):
        return self.body(x)
"""


def verify(pk, capsys, *flags, data=None):
    args = ["pack", "verify", pk, *flags]
    if data:
        args += ["--data", data]
    code = run(*args)
    return code, capsys.readouterr().out


@pytest.fixture(scope="module")
def bm(tmp_path_factory):
    root = tmp_path_factory.mktemp("bm")
    (root / "data").mkdir()
    csv = root / "data" / "t.csv"
    csv.write_text(table())
    (root / "blocks.py").write_text(BLOCKS)
    (root / "mymodel.py").write_text(MYMODEL)
    fast = ["--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies", "--threads", "1",
            "--device", "cpu"]  # fmt: skip
    assert run("design", "--data", csv, "--target", "y", "--budget", "16ep", "--topk", "2",
               "--out", root / "runs" / "r", *fast) == 0  # fmt: skip
    assert run("benchmark", "--model", "mymodel.py:Net", "--against", "runs/r", "--data", "data/t.csv",
               "--target", "y", "--epochs", "2", "--seeds", "3", "--lr-grid", "0.003,0.001",
               "--device", "cpu", "--amp", "off", "--jobs", "2", "--run-name", "bm1",
               "--workspace", root) == 0  # fmt: skip
    out = root / "packs" / "bm1"
    assert run("pack", "bm1", "--workspace", root, "--out", out, "--zip") == 0
    return {"root": root, "csv": csv, "pack": out, "zip": out.with_name("bm1.zip")}


def test_the_pack_of_a_benchmark_holds_every_network_seed_and_the_stage_of_the_learning_rate(bm):
    pk = bm["pack"]
    doc = json.loads((pk / "pack.json").read_text())
    assert doc["kind"] == "benchmark" and doc["name"] == "bm1"
    nets = {u["group"] for u in doc["units"]}
    assert "original" in nets and len(nets) >= 2  # yours and at least one baseline
    assert len(doc["units"]) == 3 * len(nets)
    for u in doc["units"]:
        assert (pk / u["weights"]).is_file() and "--lr" in u["flags"] and u["trial"]
        assert u["flags"][u["flags"].index("--lr") + 1] == str(u["lr"])
    info = doc["benchmark"]
    stage = info["lr_stage"]["original"]
    assert stage["seed"] == 1000 and set(stage["scores"]) == {"0.001", "0.003"}
    assert stage["chosen"] in (0.001, 0.003) and "VERIFY" not in json.dumps(stage)
    assert (
        info["lr_stage_repeated"] is False
    )  # said in the pack: only the evaluation seeds are repeated
    assert info["references"] and all("val" in r for r in info["references"])
    for f in ("benchmark.json", "benchmark.md", "benchmark.tex", "state.json"):
        assert (pk / "benchmark" / f).is_file()
    assert not (pk / "benchmark" / "nets").exists()  # the packages are in packages/
    text = (pk / "REPRODUCE.md").read_text()
    assert "lr stage" in text.lower() and "not repeated" in text.lower()


def test_the_network_files_are_the_users_own_as_they_were_trained_and_their_licence_is_not_invented(
    bm,
):
    pk, root = bm["pack"], bm["root"]
    pkg = pk / "packages" / "original"
    assert (pkg / "user_model.py").read_bytes() == (root / "mymodel.py").read_bytes()
    assert (pkg / "blocks.py").read_bytes() == (root / "blocks.py").read_bytes()
    doc = json.loads((pk / "pack.json").read_text())
    code = doc["benchmark"]["user_code"]
    import hashlib

    assert (
        code["nets"]["original"]["files"]["blocks.py"]
        == hashlib.sha256((root / "blocks.py").read_bytes()).hexdigest()
    )
    assert code["licence"] == "not known to DLNet" and code["private"] == []
    assert "your network's files" in doc["licences"] and "licence is not known" in doc["licences"]
    assert "licence is not known" in (pk / "MODULES.md").read_text()
    assert "licence is not known" in (pk / "REPRODUCE.md").read_text()


def test_a_benchmark_pack_checks_out_quick_and_in_full_and_from_the_zip(bm, capsys):
    code, text = verify(bm["pack"], capsys, "--quick", data=bm["csv"])
    assert code == 0, text
    assert "PASS  table" in text and "PASS  lr stage" in text and "n/a   references" in text
    assert text.count("PASS  re-evaluate") == len(
        json.loads((bm["pack"] / "pack.json").read_text())["units"]
    )
    code, text = verify(bm["zip"], capsys, data=bm["csv"])
    assert code == 0, text
    assert "PASS  retrain" in text and "PASS  table" in text
    with zipfile.ZipFile(bm["zip"]) as zf:
        assert all(n.startswith("bm1/") for n in zf.namelist())


def test_the_checker_inside_the_pack_runs_without_dlnet_and_says_the_table_needs_it(bm, tmp_path):
    moved = copy_pack(bm["pack"], tmp_path / "else" / "pack")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "DLNET", "MLFLOW"))}
    env.update(HOME=str(tmp_path / "home"), USERPROFILE=str(tmp_path / "home"))
    # a machine without DLNet, also where it is installed (CI): the first `dlnet` found is this one
    (tmp_path / "without").mkdir()
    (tmp_path / "without" / "dlnet.py").write_text("raise ImportError('not on this machine')\n")
    env["PYTHONPATH"] = str(tmp_path / "without")
    p = subprocess.run([sys.executable, "-I", "reproduce.py", "--quick", "--data", str(bm["csv"])],
                       cwd=moved, env=env, capture_output=True, text=True, timeout=900, check=False)  # fmt: skip
    assert p.returncode == 3, p.stdout + p.stderr
    assert "PASS  lr stage" in p.stdout and "PASS  re-evaluate" in p.stdout
    assert "SKIP  table" in p.stdout and "needs DLNet" in p.stdout


# ---- a changed number is named


def test_a_changed_file_of_the_user_or_of_the_table_fails_and_is_named(bm, tmp_path, capsys):
    for victim in (
        "packages/original/blocks.py",
        "benchmark/benchmark.json",
        "benchmark/state.json",
    ):
        pk = copy_pack(bm["pack"], tmp_path / victim.replace("/", "-"))
        with open(pk / victim, "ab") as fh:
            fh.write(b" ")
        code, text = verify(pk, capsys, "--quick", data=bm["csv"])
        assert code == 1 and f"FAIL  hashes      {victim}: was modified" in text, text


def test_a_forged_score_with_a_new_manifest_is_caught_by_the_weights_and_by_the_table(
    bm, tmp_path, capsys
):
    def forge(doc):
        doc["units"][0]["stored"]["val"]["score"] += 0.4
        doc["units"][0]["stored"]["test"]["score"] += 0.4

    pk = edited(bm["pack"], tmp_path / "a", forge)
    code, text = verify(pk, capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  re-evaluate" in text and "FAIL  table" in text, text
    assert "the stored score of" in text  # the table inputs and the unit disagree: named


def test_a_forged_table_number_or_word_is_named(bm, tmp_path, capsys):
    pk = copy_pack(bm["pack"], tmp_path / "t")
    path = pk / "benchmark" / "benchmark.json"
    doc = json.loads(path.read_text())
    doc["analysis"]["rows"][0]["words"] = "yours is better than everything (beyond the seed noise)"
    path.write_text(json.dumps(doc, indent=2))
    reseal(pk)
    code, text = verify(pk, capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  table" in text and "words" in text, text

    pk = copy_pack(bm["pack"], tmp_path / "m")
    (pk / "benchmark" / "benchmark.md").write_text("# a better table\n")
    reseal(pk)
    code, text = verify(pk, capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  table" in text and "benchmark.md" in text, text


def test_a_learning_rate_that_is_not_the_best_of_the_stored_search_fails(bm, tmp_path, capsys):
    def swap(doc):
        stage = doc["benchmark"]["lr_stage"]["original"]
        stage["scores"] = {
            k: (0.9 if float(k) != stage["chosen"] else 0.1) for k in stage["scores"]
        }

    code, text = verify(edited(bm["pack"], tmp_path / "a", swap), capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  lr stage    original:" in text and "is not the best" in text


def test_a_benchmark_that_is_not_finished_or_not_exported_is_refused(bm, tmp_path, capsys):
    ws = tmp_path / "ws"
    shutil.copytree(bm["root"], ws, ignore=shutil.ignore_patterns("packs", "jobs"))
    (ws / "benchmarks" / "bm1" / "benchmark.json").unlink()
    assert run("pack", "bm1", "--workspace", ws, "--out", tmp_path / "p") == 2
    assert "dlnet benchmark export bm1" in capsys.readouterr().err
    state = json.loads((ws / "benchmarks" / "bm1" / "state.json").read_text())
    state["status"] = "running"
    (ws / "benchmarks" / "bm1" / "state.json").write_text(json.dumps(state))
    (ws / "benchmarks" / "bm1" / "benchmark.json").write_text("{}")
    assert run("pack", "bm1", "--workspace", ws, "--out", tmp_path / "q") == 2
    assert "is not finished" in capsys.readouterr().err
    state["status"] = "done"
    (ws / "benchmarks" / "bm1" / "state.json").write_text(json.dumps(state))
    shutil.rmtree(ws / "trials")
    assert run("pack", "bm1", "--workspace", ws, "--out", tmp_path / "r") == 2
    assert "trial" in capsys.readouterr().err


# ---- the user's code is never edited


def test_a_path_inside_the_users_code_is_reported_and_never_edited(
    bm, tmp_path, capsys, monkeypatch
):
    ws = tmp_path / "home-of-the-author" / "ws"
    shutil.copytree(bm["root"], ws, ignore=shutil.ignore_patterns("packs", "jobs"))
    monkeypatch.setenv("HOME", str(tmp_path / "home-of-the-author"))
    mine = ws / "benchmarks" / "bm1" / "nets" / "original" / "blocks.py"
    for tdir in (ws / "trials").glob("tr-*/package/blocks.py"):
        tdir.write_text(tdir.read_text() + f"\n# data was in {tmp_path}/home-of-the-author/data\n")
    del mine
    out = tmp_path / "pk"
    assert run("pack", "bm1", "--workspace", ws, "--out", out) == 0
    err = capsys.readouterr().err
    assert "your network's files hold private text" in err and "blocks.py" in err
    doc = json.loads((out / "pack.json").read_text())
    # one line per kind: where the temporary folder names the user (CI) that is a second kind
    kinds = {
        f["kind"] for f in doc["benchmark"]["user_code"]["private"] if f["file"] == "blocks.py"
    }
    assert kinds & {"<home>", "<folder>"}, kinds
    assert "home-of-the-author" in (out / "packages" / "original" / "blocks.py").read_text()
    assert "never edited" in (out / "REPRODUCE.md").read_text()
    # everything else of the pack is clean
    for f in out.rglob("*.json"):
        assert "home-of-the-author" not in f.read_text() or f.name == "MANIFEST.sha256.json", f


# ---- the MCP tool and the CLI help


def test_the_mcp_tool_packs_a_benchmark_by_its_name(bm, tmp_path):
    from dlnet import mcp_tools

    root = tmp_path / "ws"
    shutil.copytree(bm["root"], root, ignore=shutil.ignore_patterns("packs", "jobs"))
    svc = mcp_tools.Service(root)
    try:
        built = svc.call("dlnet_pack", {"target": "bm1", "out": "packs/bm1", "wait": 300})
        assert built["ok"] and built["kind"] == "benchmark"
    finally:
        svc.close()


def test_the_help_and_the_docs_name_the_benchmark():
    from dlnet import cli

    text = cli.build_parser().format_help()
    assert "pack" in text
    sub = next(
        a
        for a in cli.build_parser()._actions
        if getattr(a, "choices", None) and "pack" in a.choices
    )
    assert "benchmark" in sub.choices["pack"].format_help()


def test_a_benchmark_folder_can_be_given_as_a_path_and_a_checker_without_dlnet_skips_the_table(
    bm, tmp_path, capsys, monkeypatch
):
    from dlnet import pack_verify

    out = tmp_path / "by-path"
    assert (
        run("pack", bm["root"] / "benchmarks" / "bm1", "--workspace", bm["root"], "--out", out) == 0
    )
    assert json.loads((out / "pack.json").read_text())["kind"] == "benchmark"
    monkeypatch.setattr(pack_verify, "_no_dlnet", lambda: True)
    code, text = verify(out, capsys, "--quick", data=bm["csv"])
    assert code == 3 and "SKIP  table" in text and "needs DLNet" in text


# ---- the reader of another DLNet version


def test_a_p_value_changed_in_the_13th_digit_passes_and_a_forged_number_or_word_is_named(
    bm, tmp_path, capsys
):
    def with_table(name, change):
        pk = copy_pack(bm["pack"], tmp_path / name)
        path = pk / "benchmark" / "benchmark.json"
        doc = json.loads(path.read_text())
        change(doc["analysis"])
        path.write_text(json.dumps(doc, indent=2))
        reseal(pk)
        return pk

    def nudge(a):
        row = next(r for r in a["rows"] if r["p_adj"] is not None)
        row["p_adj"] *= 1 + 1e-13

    code, text = verify(with_table("a", nudge), capsys, "--quick", data=bm["csv"])
    assert code == 0, text  # an honest difference of the 13th digit: PASS (the .md is untouched)

    def forge(a):
        row = next(r for r in a["rows"] if r["p_adj"] is not None)
        row["p_adj"] *= 1.001
        forged["name"] = row["name"]

    forged: dict = {}
    code, text = verify(with_table("b", forge), capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  table" in text and "p_adj" in text and forged["name"] in text, text

    def word(a):
        a["rows"][0]["verdict"] = "better" if a["rows"][0]["verdict"] != "better" else "worse"

    code, text = verify(with_table("c", word), capsys, "--quick", data=bm["csv"])
    assert code == 1 and "FAIL  table" in text and "verdict" in text, text


def test_another_dlnet_version_does_not_fail_an_honest_pack_for_its_sentences(
    bm, tmp_path, capsys, monkeypatch
):
    import dlnet
    from dlnet import benchmark_stats

    real = benchmark_stats.headline
    monkeypatch.setattr(
        benchmark_stats, "headline", lambda *a, **k: ["a sentence of the next version"]
    )
    monkeypatch.setattr(dlnet, "__version__", "9.9.9")
    assert real is not benchmark_stats.headline
    code, text = verify(bm["pack"], capsys, "--quick", data=bm["csv"])
    assert code == 0, text
    assert "PASS  table       benchmark.json:" in text and "relative 1e-09" in text
    assert "n/a   table       benchmark.md, benchmark.tex: written by DLNet" in text
    assert "this is 9.9.9" in text
    monkeypatch.setattr(
        dlnet, "__version__", json.loads((bm["pack"] / "pack.json").read_text())["dlnet"]
    )
    code, text = verify(
        bm["pack"], capsys, "--quick", data=bm["csv"]
    )  # the same version: byte for byte
    assert code == 1 and "FAIL  table" in text and "headline" in text


def test_the_table_is_rebuilt_from_the_records_and_without_them_in_the_old_words(
    bm, tmp_path, capsys
):
    """The intervals of the table come from what every network did on every sample: the pack holds that.
    A benchmark trained before v2.20.0 has no such files: the seeds decide, and its pack is checked too."""
    held = sorted(p.stem for p in (bm["pack"] / "benchmark" / "samples").glob("*.npz"))
    units = json.loads((bm["pack"] / "pack.json").read_text())["units"]
    assert {u["trial"] for u in units} < set(held) and "r1" in held
    row = json.loads((bm["pack"] / "benchmark" / "benchmark.json").read_text())["analysis"]["rows"][
        0
    ]
    assert row["val_interval"]["units"] >= 10
    root = tmp_path / "old"
    shutil.copytree(bm["root"], root)
    for f in [*root.glob("trials/*/samples.npz"), *root.glob("benchmarks/bm1/samples/*.npz")]:
        f.unlink()
    (root / "benchmarks" / "bm1" / "samples").rmdir()
    assert run("benchmark", "export", "bm1", "--workspace", root) == 0
    assert run("pack", "bm1", "--workspace", root, "--out", tmp_path / "pk") == 0
    capsys.readouterr()
    assert not (tmp_path / "pk" / "benchmark" / "samples").exists()
    code, out = verify(tmp_path / "pk", capsys, "--quick", data=bm["csv"])
    assert code == 0 and "the words of every verdict equal" in out
    assert "No per-sample record" in (tmp_path / "pk" / "benchmark" / "benchmark.md").read_text()
