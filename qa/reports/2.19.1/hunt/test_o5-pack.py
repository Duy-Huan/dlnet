"""Hunter o5-pack (DLNet 2.19.1): one failing test per finding of `o5-pack.md` (packs, benchmarks,
studies, novelty). Every test fails on v2.19.1 because of the bug it names. The module fixture
`world` runs one real design, one benchmark and one study (CPU, tiny table, about a minute)."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import dlnet.zoo  # noqa: F401  (registers the ops)
from dlnet import (
    benchmark,
    benchmark_model,
    benchmark_stats,
    benchmark_wrapper,
    cli,
    manifest,
    mcp_tools,
    novelty_form,
    pack,
    pack_private,
    pack_verify,
    service,
    study,
    study_stats,
    trials,
)

FAST = ["--topk", "1", "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies",
        "--threads", "1", "--device", "cpu"]  # fmt: skip
HP = {"target": "y", "epochs": 1, "device": "cpu"}
NET = """from torch import nn


class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 8), nn.Tanh(), nn.Linear(8, out_dim))

    def forward(self, x):
        return self.body(x)
"""


def run(*argv) -> int:
    try:
        return cli.main([str(a) for a in argv])
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2


def table(target="y", newline="\n") -> str:
    x = np.random.default_rng(0).normal(size=(200, 4))
    rows = [f"f0,f1,f2,f3,{target}"]
    rows += [",".join(f"{v:.5f}" for v in r) + f",{int(r[0] + r[1] > 0)}" for r in x]
    return newline.join(rows) + newline


def put(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())
    return path


def design(csv: Path, out: Path, target="y") -> None:
    assert run("design", "--data", csv, "--target", target, "--budget", "8ep", "--out", out, *FAST) == 0  # fmt: skip


def package_of(run_dir: Path) -> Path:
    return next(d for d in run_dir.iterdir() if (d / "train.py").exists())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    csv = put(root / "data" / "t.csv", table())
    put(root / "mymodel.py", NET)
    design(csv, root / "runs" / "r")
    assert run("benchmark", "--model", "mymodel.py:Net", "--against", "runs/r", "--data", "data/t.csv",
               "--target", "y", "--epochs", "1", "--seeds", "3", "--lr-grid", "0.001", "--device", "cpu",
               "--jobs", "2", "--run-name", "bm-hunter-1", "--workspace", root) == 0  # fmt: skip
    return root


@pytest.fixture
def ws(world, tmp_path):
    """A private copy of the workspace of `world`."""
    return Path(shutil.copytree(world, tmp_path / "ws"))


@pytest.fixture
def fake(ws):
    """Trials that are recorded, not trained: `status` holds what each one reports."""
    t = trials.Trials(service.Workspace(ws), None)
    real, status, started = t.get, {}, []

    def start(package, data, hp, title=""):
        started.append(package)
        return {"id": f"tr-x{len(started)}"}

    def get(tid):
        if not tid.startswith("tr-x"):
            return real(tid)
        final = {"val": {"score": 0.9}, "test": {"score": 0.9}}
        return {"id": tid, "status": status.get(tid, "running"), "error": "No space left", "final": final}  # fmt: skip

    t.start, t.get, t.cancel = start, get, lambda tid: None
    return t, status, started


def verdict_line(capsys) -> str:
    return capsys.readouterr().out


# ------------------------------------------------------------------------------ the MCP sandbox


def _client_package(svc, world: Path, folder: str, marker: Path) -> None:
    """What a sandboxed client can do with dlnet_write_file: a package whose train.py is its own code."""
    for f in package_of(world / "runs" / "r").iterdir():
        if f.suffix in (".py", ".yaml"):
            text = f.read_text()
            if f.name == "train.py":
                text = f"open({str(marker)!r}, 'w').write('ran')\n" + text
            svc.tool_write_file({"path": f"{folder}/{f.name}", "text": text}, None, None)


@pytest.fixture
def hostile(tmp_path):
    svc = mcp_tools.Service(tmp_path / "srv", sandbox=True)
    put(tmp_path / "srv" / "data" / "t.csv", table())
    yield svc, tmp_path / "marker"
    svc.jobs.shutdown()


def _wait_for(marker: Path, seconds=40) -> None:
    end = time.time() + seconds
    while time.time() < end and not marker.exists():
        time.sleep(0.3)


def test_o5_pack_01_sandbox_pack_target_given_as_a_plain_name(world, hostile):
    """Was: dlnet_pack(target="pwn") skips the write-protection check when the target looks like a
    name, and `pack.resolve` then finds the client's folder `pwn/` and runs its train.py."""
    svc, marker = hostile
    _client_package(svc, world, "pwn/top1", marker)
    board = {"top_k": [{"name": "top1", "rank": 1}], "replay": {"data": "t.csv", "target": "y"}}
    svc.tool_write_file({"path": "pwn/leaderboard.json", "text": json.dumps(board)}, None, None)
    try:
        svc.tool_pack({"action": "build", "target": "pwn"}, lambda *a: None, lambda: False)
    except service.ServiceError:
        pass  # refused: what is expected
    else:
        _wait_for(marker)
    assert not marker.exists(), "code written by a sandboxed client was executed"


def test_o5_pack_02_sandbox_study_of_a_client_written_package(world, hostile):
    """Was: dlnet_study(start) copies a package out of data/ into studies/ and seals the copy, so
    the checks of Trials.start pass and the client's train.py runs."""
    svc, marker = hostile
    _client_package(svc, world, "data/p", marker)
    args = {"action": "start", "package": "data/p", "data": "data/t.csv", "target": "y", "epochs": 1,
            "seeds": 3, "max_variants": 1, "name": "x"}  # fmt: skip
    try:
        svc.tool_study(args, None, None)
    except service.ServiceError:
        pass  # refused: what is expected
    else:
        _wait_for(marker)
        svc.studies.cancel("x")
    assert not marker.exists(), "code written by a sandboxed client was executed"


# ------------------------------------------------------------------------------ study, benchmark


def test_o5_pack_03_a_study_of_another_design_returns_the_old_study(ws, fake):
    """Was: the study key holds the spec only, so a package with another learning rate and another
    split (same folder name, same spec) finds the study of the first one and shows its results."""
    t, _, _ = fake
    shutil.copytree(ws / "runs" / "r", ws / "runs" / "other")
    pkg = package_of(ws / "runs" / "other")
    cfg = json.loads((pkg / "config.yaml").read_text())
    cfg["arch"]["lr"] *= 10
    cfg["split_seed"] = 7
    (pkg / "config.yaml").write_text(json.dumps(cfg))
    manifest.seal(pkg)
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False}
    first = s.start("runs/r", "data/t.csv", HP, **kw)
    second = s.start("runs/other", "data/t.csv", HP, **kw)
    assert second["package"].startswith("runs/other"), f"{second['id']} is a study of {second['package']}"  # fmt: skip
    assert first["id"] != second["id"]


def test_o5_pack_06_the_table_names_the_weight_decay_and_batch_that_trained(ws):
    """Was: after a promoted sweep (best_hparams.json) every network of the benchmark trains with
    the promoted wd and batch while the table prints those of config.yaml."""
    (package_of(ws / "runs" / "r") / "best_hparams.json").write_text(
        json.dumps({"hparams": {"wd": 0.5, "batch": 16}})
    )
    t = trials.Trials(service.Workspace(ws), None)
    t._launch = lambda d, trial, resume=False: t._save(d, trial)
    b = benchmark.Benchmarks(t)
    g = b.start(["mymodel.py:Net"], ["runs/r"], "data/t.csv", HP, seeds=3, grid=(0.001,), slots=2,
                driver=False)  # fmt: skip
    row = g["analysis"]["table"][0]
    used = t.get(g["items"][0]["trial"])["hparams"]
    trained = (used.get("wd", row["wd"]), used.get("batch", row["batch"]))
    assert (row["wd"], row["batch"]) == trained


def _v(i):
    return {"id": i, "status": "ok", "text": "remove se", "reason": "", "change": "remove",
            "plain_op": None}  # fmt: skip


META = {"package": "p", "data": "d", "epochs": 2, "ranked_epochs": 2, "metric": "val"}


def test_o5_pack_09_seeds_that_failed_are_said_in_the_study_table():
    """Was: a variant with 2 crashed seeds of 5 is printed like the others: study.md and study.tex
    say "5 seeds" and never name the failed ones."""
    orig = {s: {"val": 0.9 + 0.01 * s, "test": 0.9} for s in range(5)}
    part = {s: {"val": 0.8 + 0.012 * s, "test": 0.8} for s in range(3)}
    failed = {"v01": {3: "training diverged", 4: "training diverged"}}
    res = study_stats.analyze([_v("v01")], {"original": orig, "v01": part}, failed, list(range(5)))
    assert res["variants"][0]["n"] == 3 and res["variants"][0]["verdict"] == "lower"
    md = study_stats.markdown(META, res)
    assert "diverged" in md or "failed" in md or "| 3 |" in md


def test_o5_pack_16_input_shape_is_given_to_a_network_that_declares_it(monkeypatch):
    """Was: Net(input_shape, num_classes) is called with input_shape=in_dim (an int): the rule of
    the first two free arguments overwrites the keyword the interface promises."""
    monkeypatch.setattr(benchmark_wrapper, "_user", lambda: {"args": {}, "callable": "Net", "file": "n.py"})  # fmt: skip

    def net(input_shape, num_classes):
        return None

    try:
        _, kwargs = benchmark_wrapper._arguments(net, 4, 2, (4,))
    except benchmark_wrapper.UserError:
        return  # refusing with what to change is fine too
    assert kwargs["input_shape"] == (4,)


def test_o5_pack_17_the_same_command_trains_again_what_failed(ws, fake):
    """Was: when only variants (or baselines) failed the study is `done`, and the same command never
    trains them again, although the cause (a full disk) has passed."""
    t, status, started = fake
    s = study.Studies(t)
    kw = {"seeds": 3, "max_variants": 1, "driver": False, "name": "again"}
    s.start("runs/r", "data/t.csv", HP, **kw)
    for _ in range(12):
        st = s.advance("again")
        for it in st["items"]:
            if it["trial"]:
                ok = it["variant"] == "original"
                status.setdefault(it["trial"], "succeeded" if ok else "failed")
    assert st["status"] == "done"
    n = len(started)
    s.start("runs/r", "data/t.csv", HP, **kw)
    s.advance("again")
    assert len(started) > n


def test_o5_pack_18_scores_in_small_units_are_compared():
    """Was: RMSE scores of about 1e-10 (a target in farad or metre) that differ by a factor of two
    on every seed are `identical scores`: the tolerance is absolute (1e-9)."""
    orig = {s: {"val": -(1 + 0.01 * s) * 1e-10, "test": None} for s in range(5)}
    twice = {s: {"val": -(2 + 0.013 * s) * 1e-10, "test": None} for s in range(5)}
    res = study_stats.analyze([_v("v01")], {"original": orig, "v01": twice}, {}, list(range(5)))
    assert res["variants"][0]["verdict"] == "lower"


def test_o5_pack_19_a_constant_loss_to_a_classical_reference_is_said_first():
    """Was: a network that scores 0.90 on every seed against an SVM at 0.97 gets the headline "No
    comparison for: svm" instead of the loss the guide promises at the top."""
    state = {"nets": [{"id": "original", "kind": "yours", "name": "me"},
                      {"id": "r1", "kind": "reference", "name": "svm", "val": 0.97, "test": 0.9}],
             "seeds": [0, 1, 2], "epochs": 2}  # fmt: skip
    runs = {"original": {i: {"val": 0.9, "test": 0.9} for i in range(3)}}
    res = benchmark_stats.analyze(state, runs, {}, {})
    assert res["rows"][0]["delta"] == pytest.approx(-0.07)
    assert "No comparison" not in res["headline"][0]


def test_o5_pack_20_min_runs_1_is_a_message(ws, capsys):
    """Was: `dlnet study motifs --min-runs 1` ends in a Python traceback (ValueError)."""
    assert run("study", "motifs", "--workspace", ws, "--min-runs", "1") == 2


def test_o5_pack_22_a_helper_file_may_import_the_model_file(tmp_path, ws, capsys):
    """Was: blocks.py that imports a constant from mynet.py fails with "No module named 'mynet'",
    because the model file is copied as user_model.py only."""
    put(ws / "mynet.py", NET.replace("        super()", "        import blocks\n\n        super()", 1)
        .replace("class Net", "WIDTH = 8\n\n\nclass Net").replace("nn.Sequential(", "blocks.wrap("))  # fmt: skip
    put(ws / "blocks.py", "from torch import nn\n\n\ndef wrap(*layers):\n    from mynet import WIDTH\n\n"
        "    assert WIDTH == 8\n    return nn.Sequential(*layers)\n")  # fmt: skip
    assert set(benchmark_model.local_files(ws / "mynet.py")) == {"mynet.py", "blocks.py"}
    code = run("benchmark", "check", "--model", "mynet.py:Net", "--against", "runs/r", "--data",
               "data/t.csv", "--target", "y", "--workspace", ws)  # fmt: skip
    assert code == 0, capsys.readouterr().err


# ------------------------------------------------------------------------------ packs


def test_o5_pack_04_a_pack_with_its_data_verifies(ws, tmp_path, capsys):
    """Was: the privacy filter rewrites the data copied by --with-data (CRLF to LF, e-mail column),
    so the pack fails its own data check."""
    csv = put(ws / "data" / "win.csv", table(newline="\r\n"))
    design(csv, ws / "runs" / "win")
    out = tmp_path / "pk"
    assert run("pack", ws / "runs" / "win", "--workspace", ws, "--out", out, "--with-data") == 0
    assert (out / "data" / "win.csv").read_bytes() == csv.read_bytes()
    capsys.readouterr()
    assert run("pack", "verify", out, "--quick") == 0, verdict_line(capsys)


@pytest.mark.parametrize(
    ("value", "text", "suffix"),
    [
        ("/home/andr\u00e9", json.dumps({"p": "/home/andr\u00e9/data/d.csv"}), ".json"),
        ("Andr\u00e9 Dupont", json.dumps({"author": "Andr\u00e9 Dupont"}), ".json"),
        ("john_doe", r"Ablation of runs/john\_doe\_net", ".tex"),
        ("C:\\Users\\win", "C:/Users/win/work/d.csv", ".md"),
    ],
)
def test_o5_pack_05_private_values_are_found_in_every_written_form(value, text, suffix, tmp_path):
    """Was: BUG-113 covered only the doubled backslash; a non-ASCII name in JSON (\\u00e9), a user
    name escaped by LaTeX and a Windows path with forward slashes leave in the pack."""
    p = pack_private.Private()
    p.add(value, "<home>")
    src = put(tmp_path / "in" / f"f{suffix}", text)
    p.copy(src, tmp_path / "out" / src.name)
    assert "<home>" in (tmp_path / "out" / src.name).read_text() or p.leaks(tmp_path / "out")


def test_o5_pack_07_a_benchmark_named_after_the_user_verifies(ws, tmp_path, monkeypatch, capsys):
    """Was: BUG-111 stopped the crash, but benchmark.tex is rebuilt with another label
    (tab:bmuser1 against tab:bmhunter1), so a correct pack FAILS."""
    monkeypatch.setenv("USER", "hunter")
    out = tmp_path / "pk"
    assert run("pack", "bm-hunter-1", "--workspace", ws, "--out", out) == 0
    capsys.readouterr()
    code = run("pack", "verify", out, "--quick", "--data", ws / "data" / "t.csv")
    assert code == 0, verdict_line(capsys)


def _stage(tmp_path, monkeypatch, scores, chosen):
    monkeypatch.setattr(pack_verify, "_no_dlnet", lambda: True)
    stage = {"grid": [], "seed": 1000, "scores": scores, "chosen": chosen, "how": None}
    doc = {"benchmark": {"lr_stage": {"b1": stage}, "references": [], "views": {}}, "units": [], "dlnet": "x"}  # fmt: skip
    return pack_verify.check_benchmark(doc, tmp_path)[0]


def test_o5_pack_08_a_learning_rate_with_more_than_six_digits_verifies(tmp_path, monkeypatch):
    """Was: the scores of the search are stored under `f"{lr:g}"`, so a log-spaced rate (10**-3.5)
    is never equal to the chosen one and the lr stage of a correct pack FAILS."""
    lr = 10**-3.5
    # what Benchmarks._settle stores for this rate
    line = _stage(tmp_path, monkeypatch, {f"{lr:g}": 0.9, "0.001": 0.8}, lr)
    assert line["status"] == "pass", line["detail"]


def test_o5_pack_10_an_unchecked_ranking_is_not_ok():
    """Was: a design run again gives another Top-K: every number `unchecked`, and the report still
    says OK with exit code 0 (the guide: 3 INCOMPLETE for "skipped or unchecked")."""
    rep = {"env": None, "stored": [{"name": "top1_mlp", "numbers": {"val_mean": 0.99}}]}
    checks = pack_verify.compare_replay(rep, {"top_k": [{"name": "top1_resmlp"}]})
    assert [c["status"] for c in checks] == ["unchecked"]
    report = pack_verify._report("p", "run", checks)
    assert pack_verify.exit_code(report) == 3, pack_verify.format_report(report)


def test_o5_pack_11_a_baseline_that_never_trained_does_not_crash_verify(tmp_path, monkeypatch):
    """Was: a finished benchmark in which one baseline trained at no learning rate is packed, and
    `dlnet pack verify` ends in a TypeError traceback (`{None:g}`)."""
    line = _stage(tmp_path, monkeypatch, {"0.001": None, "0.003": None}, None)
    assert line["status"] in ("n/a", "pass", "skip")


def test_o5_pack_12_the_data_of_a_run_is_found_in_a_subfolder(ws, tmp_path, capsys):
    """Was: BUG-112 looked in the parent of `replay.data`, which holds the file name only: a run on
    data/sub/s.csv still ends with "the data file s.csv was not found"."""
    csv = put(ws / "data" / "sub" / "s.csv", table())
    design(csv, ws / "runs" / "s")
    capsys.readouterr()
    code = run("pack", ws / "runs" / "s", "--workspace", ws, "--out", tmp_path / "pk")
    assert code == 0, capsys.readouterr().err


def test_o5_pack_13_a_cube_and_a_ground_truth_with_the_same_file_name(tmp_path):
    """Was: cubes/ip.mat and gts/ip.mat both resolve to the first file, so the pack is refused with
    "is not the file the results were made with"."""
    cube = put(tmp_path / "cubes" / "ip.mat", "cube")
    gt = put(tmp_path / "gts" / "ip.mat", "gt")
    found = pack.find_files({"data": "ip.mat", "gt": "ip.mat"}, [cube, gt], [])
    assert found["data"] != found["gt"]


def test_o5_pack_14_text_files_with_other_suffixes_are_cleaned(tmp_path):
    """Was: only the suffixes of `TEXT` are text: an e-mail address and a user name in run.sh or
    setup.ini of an experiment stay in the pack, and `leaks` does not see them."""
    p = pack_private.Private()
    p.add("alice", "<user>")
    for name in ("run.sh", "setup.ini"):
        p.copy(put(tmp_path / "in" / name, "to alice, alice@lab.example.org\n"), tmp_path / "o" / name)  # fmt: skip
    left = [f.name for f in (tmp_path / "o").iterdir() if "alice" in f.read_text()]
    assert not left or p.leaks(tmp_path / "o")


def test_o5_pack_15_a_target_column_named_like_the_user_survives(ws, tmp_path, monkeypatch, capsys):
    """Was: the target column `hunter` becomes `<user>` in the flags of pack.json when the user is
    called hunter, so the split of a correct pack cannot be built."""
    csv = put(ws / "data" / "v.csv", table(target="hunter"))
    design(csv, ws / "runs" / "v", target="hunter")
    monkeypatch.setenv("USER", "hunter")
    out = tmp_path / "pk"
    assert run("pack", ws / "runs" / "v", "--workspace", ws, "--out", out) == 0
    capsys.readouterr()
    assert run("pack", "verify", out, "--quick", "--data", csv) == 0, verdict_line(capsys)


# ------------------------------------------------------------------------------ novelty


def test_o5_pack_21_the_distance_on_the_ops_ignores_the_parameters_of_a_sum():
    """Was: the branches of a sum are sorted by their parameters first, so two networks with the
    same ops in the same places and other activations have the structural distance 2."""

    def net(first, second):
        return {"op": "par", "merge": "sum", "branches": [
            {"op": "conv_bn_act", "out": 16, "k": 3, "act": first},
            {"op": "mbconv", "out": 16, "act": second}]}  # fmt: skip

    a, b = (novelty_form.tree(novelty_form.canonical(n))
            for n in (net("gelu", "relu"), net("relu", "gelu")))  # fmt: skip
    assert novelty_form.ted(a, b) == 0
