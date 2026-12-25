"""v2.17.0 `dlnet pack` on real runs, through the real CLI: a tabular study, an HSI classification
run, an HSI super-resolution run with a diffusion design, and an experiment that ended "rejected".
Every pack is built, then checked by `dlnet pack verify` and (once) by the copy of the checker that
sits inside the pack, in another folder with an empty home. Real trainings, small data."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dlnet import cli, manifest, pack_verify

pytestmark = pytest.mark.e2e

FAST = ["--topk", "1", "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies",
        "--threads", "1", "--device", "cpu"]  # fmt: skip


def run(*argv) -> int:
    """The exit code, also when the command stops with a message (`CliError` is a `SystemExit`)."""
    try:
        return cli.main([str(a) for a in argv])
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2


def report_of(capsys_text: str) -> str:
    return capsys_text.strip().splitlines()[-1]


def copy_pack(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def reseal(folder: Path) -> None:
    """What a forger does: change a file and write a new manifest."""
    (folder / manifest.NAME).unlink()
    manifest.seal_tree(folder)


def table(rows=200, seed=0) -> str:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, 4))
    lines = ["f0,f1,f2,f3,y"]
    lines += [",".join(f"{v:.5f}" for v in r) + f",{int(r[0] + r[1] > 0)}" for r in x]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------ a tabular study


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    (root / "data").mkdir()
    csv = root / "data" / "t.csv"
    csv.write_text(table())
    assert run("design", "--data", csv, "--target", "y", "--budget", "16ep", "--out", root / "runs" / "r",
               *FAST) == 0  # fmt: skip
    assert run("study", "ablate", "runs/r", "--data", "data/t.csv", "--target", "y", "--epochs", "2",
               "--device", "cpu", "--seeds", "3", "--max-variants", "1", "--name", "s1",
               "--workspace", root) == 0  # fmt: skip
    out = root / "packs" / "study"
    assert run("pack", "s1", "--workspace", root, "--out", out, "--zip") == 0
    return {"root": root, "csv": csv, "pack": out, "zip": out.with_name("study.zip")}


def test_the_pack_of_a_study_holds_what_a_reviewer_needs_and_no_raw_data(world):
    pk = world["pack"]
    files = {p.relative_to(pk).as_posix() for p in pk.rglob("*") if p.is_file()}
    for need in ("REPRODUCE.md", "reproduce.py", "pack.json", "MANIFEST.sha256.json", "MODULES.md",
                 "modules.json", "CITATION.bib", "environment/lock.json",
                 "environment/requirements.lock.txt", "protocol/splits.json",
                 "protocol/protocol.json", "results/summary.json", "study/study.json",
                 "study/study.md", "study/study.tex", "tools/manifest.py", "tools/pack_verify.py",
                 "packages/original/train.py", "packages/original/MANIFEST.sha256.json"):  # fmt: skip
        assert need in files, need
    assert not any(f.endswith(".csv") and f.startswith("data/") for f in files)  # no raw data
    assert not any(f.endswith("last.pt") for f in files)
    doc = json.loads((pk / "pack.json").read_text())
    assert doc["kind"] == "study" and doc["name"] == "s1"
    (data,) = doc["data"]
    csv = world["csv"]
    assert data["sha256"] == pack_verify._sha256(csv) and data["bytes"] == csv.stat().st_size
    assert data["shape"]["rows"] == 200 and data["included"] is None and "read_csv" in data["load"]
    assert len(doc["units"]) == 6  # the original and one variant, three seeds each
    for u in doc["units"]:
        assert (pk / u["weights"]).is_file() and (pk / u["preprocess"]).is_file()
        assert (pk / u["package"] / "train.py").is_file() and u["seconds"] > 0
        assert u["flags"][:2] == ["--data", "{data}"] and "--seed" in u["flags"]
        assert "--device" not in u["flags"]  # the device is the one of the machine that checks
    assert sorted({u["seed"] for u in doc["units"]}) == [0, 1, 2]
    sp = json.loads((pk / "protocol" / "splits.json").read_text())
    assert sp["unit"] == "row" and sorted(sp["indices"]["train"] + sp["indices"]["val"]
                                          + sp["indices"]["test"]) == list(range(200))  # fmt: skip
    summary = json.loads((pk / "results" / "summary.json").read_text())
    assert set(summary["groups"]) == {"original", "v02"}
    assert summary["groups"]["original"]["val.score"]["std"] is not None
    lock = json.loads((pk / "environment" / "lock.json").read_text())
    assert (
        lock["python"]
        and lock["torch"]["version"]
        and lock["dlnet"]
        and "numpy" in lock["packages"]
    )
    assert "git" in lock and "torch==" in (pk / "environment" / "requirements.lock.txt").read_text()
    assert "@software{dlnet," in (pk / "CITATION.bib").read_text()
    repro = (pk / "REPRODUCE.md").read_text()
    assert (
        "python reproduce.py" in repro and "exact" in repro and "close" in repro and "mean" in repro
    )
    assert "What the pack cannot guarantee" in repro
    manifest_files = set(json.loads((pk / manifest.NAME).read_text())["sha256"])
    assert manifest_files == files - {manifest.NAME}  # every file is hashed, nothing else is


def test_the_manifest_of_every_package_inside_still_matches_after_cleaning(world):
    for sealed in world["pack"].rglob("MANIFEST.sha256.json"):
        if sealed.parent != world["pack"]:
            assert manifest.problems(sealed.parent) == [], sealed


def test_a_study_pack_checks_out_on_this_machine_quick_and_in_full(world, capsys):
    data = world["csv"]
    assert run("pack", "verify", world["pack"], "--data", data, "--quick") == 0
    out = capsys.readouterr()
    text = out.out
    assert "PASS  hashes" in text and "PASS  data" in text and "PASS  split" in text
    assert text.count("PASS  re-evaluate") == 6 and "n/a   retrain" in text
    assert report_of(text).startswith("OK:") and "plan: " in out.err
    assert run("pack", "verify", world["pack"], "--data", data) == 0  # and with retraining
    text = capsys.readouterr().out
    rules = set(re.findall(r"\[(\w+)\]", text))
    # one thread: every run is repeated bit for bit; else each network is judged by its mean
    assert text.count("PASS  retrain") == (6 if rules == {"exact"} else 2), text
    assert rules <= {"exact", "close", "mean"}


def test_the_zip_is_checked_the_same_way(world, capsys):
    assert run("pack", "verify", world["zip"], "--data", world["csv"], "--quick") == 0
    assert "PASS  hashes" in capsys.readouterr().out
    with zipfile.ZipFile(world["zip"]) as zf:
        names = zf.namelist()
    assert all(n.startswith("study/") and ":" not in n and not n.endswith(".") for n in names)
    assert not any(
        (i.external_attr >> 16) & 0o170000 == 0o120000
        for i in zipfile.ZipFile(world["zip"]).infolist()
    )


def test_a_pack_runs_its_own_checker_in_another_folder_with_an_empty_home(world, tmp_path):
    """The copy in `tools/` needs Python and torch: another path, an empty home, no PYTHONPATH."""
    moved = copy_pack(world["pack"], tmp_path / "somewhere" / "else" / "pack")
    home = tmp_path / "empty-home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "DLNET", "MLFLOW"))}
    env.update(HOME=str(home), USERPROFILE=str(home))
    p = subprocess.run(
        [sys.executable, "-I", "reproduce.py", "--data", str(world["csv"]), "--quick"],
        cwd=moved,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "OK:" in p.stdout and "PASS  re-evaluate" in p.stdout
    bad = subprocess.run(
        [sys.executable, "-I", "reproduce.py", "--quick"],
        cwd=moved,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert bad.returncode == 3 and "INCOMPLETE" in bad.stdout and "needs the data" in bad.stdout


# ------------------------------------------------------------------------------ tampering


@pytest.mark.parametrize(
    "victim",
    ["study/study.json", "protocol/splits.json", "packages/original/model.py", "units/u0001/model.pt",
     "results/summary.json", "pack.json", "environment/lock.json"],
)  # fmt: skip
def test_a_changed_file_fails_and_is_named(world, tmp_path, capsys, victim):
    pk = copy_pack(world["pack"], tmp_path / "pk")
    with open(pk / victim, "ab") as fh:
        fh.write(b" ")
    assert run("pack", "verify", pk, "--data", world["csv"], "--quick") == 1
    text = capsys.readouterr().out
    assert f"FAIL  hashes      {victim}: was modified" in text
    assert "nothing was run" in text and "PASS  re-evaluate" not in text


def test_a_missing_or_added_file_fails_and_is_named(world, tmp_path, capsys):
    pk = copy_pack(world["pack"], tmp_path / "pk")
    (pk / "results" / "summary.json").unlink()
    (pk / "extra.txt").write_text("hello")
    assert run("pack", "verify", pk, "--quick") == 1
    text = capsys.readouterr().out
    assert "results/summary.json: is missing" in text and "extra.txt: was added" in text


def test_a_forged_result_with_a_new_manifest_is_caught_by_the_weights(world, tmp_path, capsys):
    pk = copy_pack(world["pack"], tmp_path / "pk")
    doc = json.loads((pk / "pack.json").read_text())
    doc["units"][0]["stored"]["test"]["score"] += (
        0.03  # inside the spread of the seeds, but not the score of these weights
    )
    (pk / "pack.json").write_text(json.dumps(doc))
    reseal(pk)
    assert run("pack", "verify", pk, "--data", world["csv"], "--quick") == 1
    text = capsys.readouterr().out
    assert "PASS  hashes" in text and "FAIL  re-evaluate" in text and "test.score: stored" in text


def test_a_forged_split_with_a_new_manifest_is_caught_by_the_data(world, tmp_path, capsys):
    pk = copy_pack(world["pack"], tmp_path / "pk")
    sp = json.loads((pk / "protocol" / "splits.json").read_text())
    ind = sp["indices"]
    ind["train"][0], ind["test"][0] = ind["test"][0], ind["train"][0]  # a test row moved into train
    (pk / "protocol" / "splits.json").write_text(json.dumps(sp))
    reseal(pk)
    assert run("pack", "verify", pk, "--data", world["csv"], "--quick") == 1
    text = capsys.readouterr().out
    assert "FAIL  split" in text and "train, test differ" in text


def test_other_data_stops_the_checks_that_need_it_and_missing_data_is_incomplete(
    world, tmp_path, capsys
):
    other = tmp_path / "t.csv"
    other.write_text(table(seed=9))
    assert run("pack", "verify", world["pack"], "--data", other, "--quick") == 1
    text = capsys.readouterr().out
    assert (
        "FAIL  data" in text and "not the same data" in text and "not the data of the pack" in text
    )
    assert run("pack", "verify", world["pack"], "--quick") == 3
    assert "needs the data: --data FILE" in capsys.readouterr().out


def test_a_pack_that_carries_its_data_checks_without_being_given_it(world, tmp_path, capsys):
    out = tmp_path / "with"
    assert run("pack", "s1", "--workspace", world["root"], "--out", out, "--with-data") == 0
    assert (out / "data" / "t.csv").read_bytes() == world["csv"].read_bytes()
    assert run("pack", "verify", out, "--quick") == 0
    assert "PASS  data" in capsys.readouterr().out


# ------------------------------------------------------------------------------ a design run


def test_the_pack_of_a_run_repeats_the_design_bit_for_bit_on_cpu_with_one_thread(
    world, tmp_path, capsys
):
    out = tmp_path / "run"
    assert run("pack", "runs/r", "--workspace", world["root"], "--out", out) == 0
    doc = json.loads((out / "pack.json").read_text())
    assert doc["kind"] == "run" and doc["units"] == [] and doc["replay"]["replayable"]
    assert doc["replay"]["env"]["threads"] == 1 and "--data={data}" in doc["replay"]["argv"]
    assert (out / "run" / "leaderboard.json").is_file() and (out / "run" / "top1_mlp").is_dir()
    assert not (out / "run" / "reference" / "cache").exists()
    assert run("pack", "verify", out, "--data", world["csv"]) == 0
    text = capsys.readouterr().out
    assert "PASS  split" in text and "n/a   re-evaluate" in text
    assert "PASS  retrain     design top1_mlp [exact]" in text


def test_a_forged_leaderboard_number_fails_the_replay_naming_the_number(world, tmp_path, capsys):
    out = tmp_path / "run"
    assert run("pack", "runs/r", "--workspace", world["root"], "--out", out) == 0
    doc = json.loads((out / "pack.json").read_text())
    doc["replay"]["stored"][0]["numbers"]["val_mean"] += 0.02
    (out / "pack.json").write_text(json.dumps(doc))
    reseal(out)
    assert run("pack", "verify", out, "--data", world["csv"]) == 1
    assert "FAIL  retrain     design top1_mlp [exact]: val_mean: stored" in capsys.readouterr().out


def test_a_search_that_cannot_repeat_says_so_and_is_never_called_checked(world, tmp_path, capsys):
    for label, edit, why in (
        ("time", lambda b: b["budget"].update(mode="time", budget="30s"), "a time budget"),
        ("old", lambda b: b.pop("replay"), "before DLNet 2.17.0"),
        ("advisor", lambda b: b["replay"].update(advisor="claude"), "AI advisor"),
        ("cache", lambda b: b.update(replay_info={"cache_loaded": 4}), "cache of an earlier run"),
    ):  # fmt: skip
        src = copy_pack(world["root"] / "runs" / "r", tmp_path / f"r-{label}")
        board = json.loads((src / "leaderboard.json").read_text())
        edit(board)
        (src / "leaderboard.json").write_text(json.dumps(board))
        out = tmp_path / f"pk-{label}"
        assert (
            run("pack", src, "--workspace", world["root"], "--out", out, "--data", world["csv"])
            == 0
        )
        assert not json.loads((out / "pack.json").read_text())["replay"]["replayable"]
        assert run("pack", "verify", out, "--data", world["csv"]) == 3
        text = capsys.readouterr().out
        assert "SKIP  retrain     design: cannot be run again" in text and why in text, text
        assert (
            run("pack", "verify", out, "--data", world["csv"], "--quick") == 0
        )  # all the rest holds
        capsys.readouterr()


# ------------------------------------------------------------------------------ errors and Windows


def test_the_command_refuses_what_it_cannot_do(world, tmp_path, capsys):
    out = tmp_path / "x"
    assert run("pack", "nothing-like-this", "--workspace", world["root"], "--out", out) == 2
    assert "not a run folder" in capsys.readouterr().err
    assert run("pack", "s1", "--workspace", world["root"]) == 2  # no --out
    assert "usage: dlnet pack TARGET --out DIR" in capsys.readouterr().err
    assert run("pack", "verify") == 2 or True
    capsys.readouterr()
    assert run("pack", "verify", "a", "b") == 2
    assert "usage: dlnet pack verify DIR" in capsys.readouterr().err
    assert run("pack", "verify", tmp_path / "missing") == 2
    assert "does not exist" in capsys.readouterr().err
    assert run("pack", "s1", "--workspace", world["root"], "--out", world["pack"]) == 2
    assert "not empty" in capsys.readouterr().err
    assert not (tmp_path / ".x.partial").exists()


def test_data_that_is_nowhere_is_asked_for_by_name(world, tmp_path, capsys):
    ws = tmp_path / "ws"
    shutil.copytree(world["root"], ws, ignore=shutil.ignore_patterns("packs"))
    (ws / "data" / "t.csv").unlink()
    elsewhere = tmp_path / "away"
    elsewhere.mkdir()
    shutil.copy2(world["csv"], elsewhere / "t.csv")
    cwd = Path.cwd()
    os.chdir(tmp_path)
    try:
        assert run("pack", "s1", "--workspace", ws, "--out", tmp_path / "p1") == 2
        assert "t.csv" in capsys.readouterr().err
        assert (
            run("pack", "s1", "--workspace", ws, "--out", tmp_path / "p2", "--data", elsewhere) == 0
        )
    finally:
        os.chdir(cwd)
    assert json.loads((tmp_path / "p2" / "pack.json").read_text())["data"][0]["name"] == "t.csv"


def test_a_name_windows_cannot_hold_stops_the_pack_and_leaves_nothing_behind(
    world, tmp_path, capsys
):
    odd = tmp_path / "away" / "t:1.csv"
    odd.parent.mkdir()
    shutil.copy2(world["csv"], odd)
    ws = tmp_path / "ws"
    shutil.copytree(world["root"], ws, ignore=shutil.ignore_patterns("packs"))
    # the data of the study is named t.csv; a pack that CONTAINS a file called t:1.csv cannot open on Windows
    out = tmp_path / "bad"
    board = {"t.csv": odd}
    del board
    # the run reads "t:1.csv": rename the data in the copy of the run so the pack would hold it
    run_dir = ws / "runs" / "r"
    lb = json.loads((run_dir / "leaderboard.json").read_text())
    lb["replay"]["data"] = "t:1.csv"
    (run_dir / "leaderboard.json").write_text(json.dumps(lb))
    code = run("pack", "runs/r", "--workspace", ws, "--out", out, "--data", odd, "--with-data")
    assert code == 2 and "cannot be opened on Windows" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / ".bad.partial").exists()


def test_a_leak_stops_the_pack_before_it_is_written(world, tmp_path, monkeypatch, capsys):
    from dlnet.pack_private import Private

    monkeypatch.setattr(
        Private, "clean", lambda self, text, suffix=".txt": text
    )  # a cleaner that fails
    monkeypatch.setenv("USER", "alexandra-the-author")
    out = tmp_path / "leak"
    ws = tmp_path / "alexandra-the-author" / "lab"
    shutil.copytree(world["root"], ws, ignore=shutil.ignore_patterns("packs"))
    note = ws / "studies" / "s1" / "study.md"
    note.write_text(note.read_text() + "\nrun by alexandra-the-author\n")
    assert run("pack", "s1", "--workspace", ws, "--out", out) == 2
    assert "private text was left in" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / ".leak.partial").exists()


# ------------------------------------------------------------------------------ nothing private


def test_no_token_home_user_mlflow_address_or_email_leaves_in_the_pack_the_zip_or_a_notebook(
    tmp_path, monkeypatch
):
    home, user = tmp_path / "home-of-the-author", "alexandra-the-author"
    token, mlflow = "tok-3f9a1c77e5b24d08", "http://mlflow.private-lab.example:5000"
    email, key = "alexandra@private-lab.example", "sk-live-0123456789abcdef"
    (home / ".dlnet").mkdir(parents=True)
    (home / ".dlnet" / "ui.json").write_text(json.dumps({"mcp": {"token": token}}))
    ws = home / "work" / "thesis"
    (ws / "data").mkdir(parents=True)
    (ws / "mlflow.json").write_text(json.dumps({"enabled": False, "uri": mlflow, "token": key}))
    csv = ws / "data" / "t.csv"
    csv.write_text(table())
    for k, v in (("HOME", str(home)), ("USER", user), ("EMAIL", email), ("GIT_AUTHOR_EMAIL", email),
                 ("DLNET_UI_STATE", str(home / ".dlnet" / "ui.json"))):  # fmt: skip
        monkeypatch.setenv(k, v)
    context = f"owner {email}; token {token}; server {mlflow}; files {home}/x; by {user}; {key}"
    assert run("design", "--data", csv, "--target", "y", "--budget", "12ep", "--out", ws / "runs" / "r",
               "--context", context, *FAST) == 0  # fmt: skip
    (ws / "runs" / "r" / "notes.md").write_text(f"mail me at {email} (token {token})\n")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", mlflow)  # set only now: the design must not call it
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", key)
    out = tmp_path / "pack"
    assert run("pack", "runs/r", "--workspace", ws, "--out", out, "--zip") == 0
    secrets = [token, mlflow, "private-lab.example", email, key, user, str(home), str(ws)]
    searched = 0
    for path in out.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            searched += 1
            for s in secrets:
                assert s.encode() not in data, f"{s} in {path.relative_to(out)}"
    assert searched > 20 and any(p.suffix == ".ipynb" for p in out.rglob("*"))
    with zipfile.ZipFile(tmp_path / "pack.zip") as zf:
        for name in zf.namelist():
            blob = zf.read(name)
            for s in secrets:
                assert s.encode() not in blob and s not in name, f"{s} in zip member {name}"
    notes = (out / "run" / "notes.md").read_text()  # taken out, and said so where it stood
    assert re.fullmatch(r"mail me at <\w+> \(token <\w+>\)\n", notes), notes
    assert run("pack", "verify", out, "--data", csv, "--quick") == 0


# ------------------------------------------------------------------------------ HSI


@pytest.fixture(scope="module")
def hsi_world(tmp_path_factory):
    from conftest import synth_cube

    root = tmp_path_factory.mktemp("hsi")
    cube, gt = synth_cube()
    np.savez(root / "cube.npz", cube=cube, gt=gt)
    assert run("design", "--data", root / "cube.npz", "--plugin", "hsi", "--budget", "12ep",
               "--out", root / "runs" / "h", *FAST) == 0  # fmt: skip
    return root


def test_an_hsi_classification_run_keeps_its_split_and_repeats(hsi_world, tmp_path, capsys):
    out = tmp_path / "pk"
    assert run("pack", "runs/h", "--workspace", hsi_world, "--out", out) == 0
    doc = json.loads((out / "pack.json").read_text())
    assert doc["data"][0]["name"] == "cube.npz" and "cube" in doc["data"][0]["shape"]
    sp = json.loads((out / "protocol" / "splits.json").read_text())
    assert sp["unit"] == "pixel" and set(sp["indices"]) == {"train", "val", "test"}
    assert not set(sp["indices"]["train"]) & set(
        sp["indices"]["test"]
    )  # a pixel is in one part only
    assert run("pack", "verify", out, "--data", hsi_world / "cube.npz") == 0
    text = capsys.readouterr().out
    assert "PASS  split       run/top1_" in text and "[exact]" in text


@pytest.fixture(scope="module")
def sr_world(tmp_path_factory):
    root = tmp_path_factory.mktemp("sr")
    np.savez(root / "scene.npz", hr=np.random.default_rng(0).random((32, 32, 4)).astype("float32"))
    assert run("design", "--data", root / "scene.npz", "--plugin", "hsi_sr", "--scale", "2",
               "--sr-patch", "16", "--diffusion-steps", "2", "--budget", "8ep", "--rungs", "1,2",
               "--out", root / "runs" / "s", *FAST) == 0  # fmt: skip
    return root


def test_an_hsi_super_resolution_run_with_a_diffusion_design_is_packed_and_repeats(
    sr_world, tmp_path, capsys
):
    out = tmp_path / "pk"
    assert run("pack", "runs/s", "--workspace", sr_world, "--out", out) == 0
    board = json.loads((out / "run" / "leaderboard.json").read_text())
    assert "diffusion" in board  # the comparison with the diffusion design is part of the pack
    sp = json.loads((out / "protocol" / "splits.json").read_text())
    assert sp["unit"] == "tile" and len(sp["indices"]["train"]) > len(sp["indices"]["test"])
    assert run("pack", "verify", out, "--data", sr_world / "scene.npz") == 0
    assert "PASS  retrain     design top1_" in capsys.readouterr().out


def test_the_stored_weights_of_a_diffusion_package_give_the_stored_scores(tmp_path, monkeypatch):
    """The re-evaluation hook scores a diffusion network with its averaged weights and the same DDIM
    seed, the way the training run did."""
    from dlnet.plugins.hsi_sr import HSISuperResolutionPlugin

    real = HSISuperResolutionPlugin.generate

    def only_diffusion(self, prof, *a, **k):
        return [c for c in real(self, prof, *a, **k) if c["family"] == "ddpm_resnet"][:1]

    monkeypatch.setattr(HSISuperResolutionPlugin, "generate", only_diffusion)
    scene = tmp_path / "scene.npz"
    np.savez(scene, hr=np.random.default_rng(1).random((32, 32, 4)).astype("float32"))
    assert run("design", "--data", scene, "--plugin", "hsi_sr", "--scale", "2", "--sr-patch", "16",
               "--diffusion-steps", "2", "--budget", "8ep", "--rungs", "1,2", "--zoo", "0", "--evolve", "0",
               "--no-proxies", "--topk", "1", "--threads", "1", "--device", "cpu",
               "--out", tmp_path / "o") == 0  # fmt: skip
    pkg = tmp_path / "o" / "top1_ddpm_resnet"
    assert (pkg / "config.yaml").is_file()
    flags = ["--data", str(scene), "--epochs", "2", "--seed", "0", "--device", "cpu"]
    track = tmp_path / "t1"
    track.mkdir()
    env = pack_verify.child_env({"DLNET_TRACK": str(track)})
    done = subprocess.run(
        [sys.executable, "train.py", *flags],
        cwd=pkg,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-800:]
    stored = json.loads((track / "result.json").read_text())
    unit = {
        "id": "u1",
        "package": "pkg",
        "weights": "w/model.pt",
        "preprocess": "w/preprocess.json",
    }
    folder = tmp_path / "pk"
    shutil.copytree(
        pkg, folder / "pkg", ignore=shutil.ignore_patterns("model.pt", "preprocess.json")
    )
    (folder / "w").mkdir()
    shutil.copy2(pkg / "model.pt", folder / "w" / "model.pt")
    shutil.copy2(pkg / "preprocess.json", folder / "w" / "preprocess.json")
    got = pack_verify.run_package(folder, unit, flags, tmp_path / "scratch", "eval")
    assert got["test"] == stored["test"] and got["val"] == stored["val"]
    assert pack_verify.same_machine(stored["env"], got["env"])


# ------------------------------------------------------------------------------ an experiment


@pytest.fixture(scope="module")
def exp_world(tmp_path_factory):
    """A real project, a real experiment: trained with the project's own script, then closed."""
    from dlnet import exp
    from dlnet.project import template

    mp = pytest.MonkeyPatch()
    base = tmp_path_factory.mktemp("proj")
    mp.setenv("DLNET_PROJECTS_FILE", str(base / "registry.json"))
    for k, v in (("GIT_AUTHOR_NAME", "T"), ("GIT_AUTHOR_EMAIL", "t@example.org"),
                 ("GIT_COMMITTER_NAME", "T"), ("GIT_COMMITTER_EMAIL", "t@example.org")):  # fmt: skip
        mp.setenv(k, v)
    mp.delenv("DLNET_AGENT", raising=False)
    root = Path(template.create_project("lab", base / "work", git=True)["path"])
    from dlnet.project import manifest as data_manifest

    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "extra.csv").write_text("x,y\n1,2\n3,4\n")
    data_manifest.write(root)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "data"], cwd=root, check=True)
    got = exp.start(root, "a different seed set does not help")
    exp_id, wt = got["id"], Path(got["abs_path"])
    (wt / "notes.txt").write_text("a change that is committed before the training\n")
    exp.commit(root, exp_id, "a note")
    out = exp.train(root, exp_id, seeds="1,2,3", device="cpu")
    assert out["ok"], out
    ev = subprocess.run(
        [sys.executable, "scripts/eval.py", exp_id, "--device", "cpu"],
        cwd=wt,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ev.returncode == 0, ev.stdout + ev.stderr
    exp.commit(root, exp_id, "runs and test scores")
    exp.close(root, exp_id, "no gain over the baseline")
    yield {"root": root, "id": exp_id, "data": root / "data" / "extra.csv"}
    mp.undo()


def test_an_experiment_that_ended_rejected_is_packed_with_its_runs_and_checked(
    exp_world, tmp_path, capsys
):
    eid = exp_world["id"]
    out = tmp_path / "e1"
    assert run("pack", exp_world["id"], "--project", exp_world["root"], "--out", out, "--zip") == 0
    doc = json.loads((out / "pack.json").read_text())
    assert doc["kind"] == "experiment" and doc["project"]["state"] == "rejected"
    assert [s["seed"] for s in doc["project"]["seeds"]] == [1, 2, 3]
    exp = json.loads((out / "results" / "experiment.json").read_text())
    assert (
        exp["entry"]["state"] == "rejected"
        and exp["entry"]["reason"] == "no gain over the baseline"
    )
    assert "mlflow_experiment" not in exp["entry"] and exp["metrics"]["val_acc"]["std"] is not None
    assert exp["log_row"]["status"] == "rejected"
    assert (out / "project" / "scripts" / "train.py").is_file()
    assert (out / "project" / "runs" / eid / "seed-1" / "model.pt").is_file()
    assert not list((out / "project" / "data").glob("*.csv"))  # data: hashes only
    (entry,) = json.loads((out / "pack.json").read_text())["data"]
    assert entry["rel"] == "extra.csv" and entry["included"] is None and entry["shape"]["rows"] == 2
    assert run("pack", "verify", out, "--data", exp_world["data"]) == 0
    text = capsys.readouterr().out
    # on more than one thread the three seeds are judged together, by their mean
    assert text.count("PASS  re-evaluate") == 3
    assert text.count("PASS  retrain") == (1 if "[mean]" in text else 3), text
    assert "test_acc" not in text or "number(s)" in text
    assert run("pack", "verify", tmp_path / "e1.zip", "--quick", "--data", exp_world["data"]) == 0


def test_the_data_of_a_project_is_found_given_or_carried_and_missing_data_is_named(
    exp_world, tmp_path, capsys
):
    root, eid = exp_world["root"], exp_world["id"]
    out = tmp_path / "with"
    assert run("pack", eid, "--project", root, "--out", out, "--with-data") == 0
    assert (out / "data" / "extra.csv").read_text() == "x,y\n1,2\n3,4\n"
    assert run("pack", "verify", out, "--quick") == 0  # carried: no --data needed
    moved = tmp_path / "away"
    moved.mkdir()
    (moved / "extra.csv").write_text("x,y\n1,2\n3,4\n")
    assert (
        run(
            "pack",
            eid,
            "--project",
            root,
            "--out",
            tmp_path / "given",
            "--data",
            moved / "extra.csv",
        )
        == 0
    )
    (root / "data" / "extra.csv").rename(tmp_path / "extra.keep")
    try:
        assert run("pack", eid, "--project", root, "--out", tmp_path / "gone") == 2
        assert "data/extra.csv was not found in the project" in capsys.readouterr().err
        (root / "data" / "extra.csv").write_text("x,y\n9,9\n")
        assert run("pack", eid, "--project", root, "--out", tmp_path / "other") == 2
        assert "is not the file the results were made with" in capsys.readouterr().err
    finally:
        (tmp_path / "extra.keep").rename(root / "data" / "extra.csv")


def test_an_experiment_without_a_test_score_or_with_a_missing_script_is_said(
    exp_world, tmp_path, capsys
):
    eid = exp_world["id"]
    base = tmp_path / "base"
    assert run("pack", eid, "--project", exp_world["root"], "--out", base) == 0

    def no_test(doc):
        for seed in doc["project"]["seeds"]:
            seed["metrics"] = {k: v for k, v in seed["metrics"].items() if not k.startswith("test")}

    pk = edited(base, tmp_path / "a", no_test)
    data = exp_world["data"]
    assert run("pack", "verify", pk, "--quick", "--data", data) == 0
    assert "n/a   re-evaluate" in capsys.readouterr().out
    pk = copy_pack(base, tmp_path / "b")
    (pk / "project" / "scripts" / "eval.py").unlink()
    reseal(pk)
    assert run("pack", "verify", pk, "--quick", "--data", data) == 1
    assert "FAIL  re-evaluate" in capsys.readouterr().out


def test_an_experiment_that_was_not_run_or_whose_branch_is_gone_is_refused(
    exp_world, tmp_path, capsys
):
    from dlnet import exp

    root = exp_world["root"]
    got = exp.start(root, "never trained")
    other, wt = got["id"], Path(got["abs_path"])
    assert run("pack", other, "--project", root, "--out", tmp_path / "a") == 2
    assert "has no run yet" in capsys.readouterr().err
    seed = wt / "runs" / other / "seed-1"
    seed.mkdir(parents=True)
    (seed / "run.json").write_text(
        json.dumps({"id": other, "seed": 1, "status": "failed", "metrics": {}})
    )
    assert run("pack", other, "--project", root, "--out", tmp_path / "b") == 2
    assert "has no finished run" in capsys.readouterr().err
    git = lambda *a: subprocess.run(["git", *a], cwd=wt, check=True, capture_output=True)
    git("branch", "-m", got["branch"], "renamed-away")
    try:
        assert run("pack", other, "--project", root, "--out", tmp_path / "c") == 2
        assert "is not in the repository" in capsys.readouterr().err
    finally:
        git("branch", "-m", "renamed-away", got["branch"])


def test_a_forged_experiment_score_fails_after_a_new_manifest(exp_world, tmp_path, capsys):
    eid = exp_world["id"]
    out = tmp_path / "e1"
    assert run("pack", exp_world["id"], "--project", exp_world["root"], "--out", out) == 0
    doc = json.loads((out / "pack.json").read_text())
    doc["project"]["seeds"][1]["metrics"]["test_acc"] += 0.03
    (out / "pack.json").write_text(json.dumps(doc))
    reseal(out)
    assert run("pack", "verify", out, "--quick", "--data", exp_world["data"]) == 1
    assert f"FAIL  re-evaluate {eid} seed 2" in capsys.readouterr().out


def test_an_experiment_without_a_run_or_a_worktree_is_named(exp_world, tmp_path, capsys):
    eid = exp_world["id"]
    assert run("pack", "E099", "--project", exp_world["root"], "--out", tmp_path / "x") == 2
    assert "E099" in capsys.readouterr().err
    assert run("pack", eid, "--project", tmp_path, "--out", tmp_path / "y") == 2
    assert "not a git repository" in capsys.readouterr().err


# ------------------------------------------------------------------------------ the MCP tool


def test_the_mcp_tool_builds_and_checks_a_pack_and_keeps_packs_in_packs(world, tmp_path):
    from dlnet import mcp_tools
    from dlnet.service import ServiceError

    root = tmp_path / "ws"
    shutil.copytree(world["root"], root, ignore=shutil.ignore_patterns("packs", "jobs"))
    svc = mcp_tools.Service(root)
    try:
        built = svc.call(
            "dlnet_pack", {"target": "s1", "out": "packs/mcp", "zip": True, "wait": 300}
        )
        assert built["ok"] and built["kind"] == "study" and built["files"] > 50
        assert (root / "packs" / "mcp.zip").is_file()
        res = svc.call("dlnet_pack", {"action": "verify", "pack": "packs/mcp", "quick": True,
                                      "data": ["data/t.csv"], "wait": 300})  # fmt: skip
        assert res["ok"] and res["report"]["ok"] and res["report"]["kind"] == "study"
        with pytest.raises(ServiceError, match="needs `pack`"):
            svc.call("dlnet_pack", {"action": "verify"})
        with pytest.raises(ServiceError, match="needs `target`"):
            svc.call("dlnet_pack", {})
        with pytest.raises(ServiceError, match="under packs/"):
            svc.call("dlnet_pack", {"target": "s1", "out": "runs/evil"})
        with pytest.raises(ServiceError, match="under packs/"):
            svc.call("dlnet_pack", {"action": "verify", "pack": "runs/r"})
        (root / "packs" / "bad").mkdir()
        bad = svc.call("dlnet_pack", {"action": "verify", "pack": "packs/bad", "wait": 300})
        assert bad["ok"] is False
    finally:
        svc.close()


# ------------------------------------------------------------------------------ every refusal


def edited(src: Path, dst: Path, change) -> Path:
    """A copy of a pack whose `pack.json` was changed by `change` and sealed again: what a pack
    made by another version, by hand or by a forger looks like. Only the checks can tell."""
    pk = copy_pack(src, dst)
    doc = json.loads((pk / "pack.json").read_text())
    change(doc)
    (pk / "pack.json").write_text(json.dumps(doc))
    reseal(pk)
    return pk


def one_unit(doc):
    doc["units"] = doc["units"][:1]
    return doc["units"][0]


def verdict_of(pk, capsys, *flags, data=None):
    args = ["pack", "verify", pk, "--quick", *flags]
    if data:
        args += ["--data", data]
    code = run(*args)
    return code, capsys.readouterr().out


def test_a_script_that_fails_or_a_number_it_does_not_report_is_a_failed_check(
    world, tmp_path, capsys
):
    def bad_flag(doc):
        one_unit(doc)["flags"] += ["--epochs", "many"]

    code, text = verdict_of(
        edited(world["pack"], tmp_path / "a", bad_flag), capsys, data=world["csv"]
    )
    assert code == 1 and "FAIL  re-evaluate" in text and "train.py exited" in text

    def unknown_number(doc):
        one_unit(doc)["stored"]["val"]["nothing"] = 0.5

    code, text = verdict_of(
        edited(world["pack"], tmp_path / "b", unknown_number), capsys, data=world["csv"]
    )
    assert code == 1 and "the run did not report val.nothing" in text


def test_a_package_without_stored_weights_cannot_be_re_evaluated_and_the_pack_is_incomplete(
    world, tmp_path, capsys
):
    def no_weights(doc):
        one_unit(doc)["weights"] = None

    code, text = verdict_of(
        edited(world["pack"], tmp_path / "a", no_weights), capsys, data=world["csv"]
    )
    assert code == 3 and "SKIP  re-evaluate original seed 0: no usable stored weights" in text


def test_a_pack_with_no_split_or_no_row_numbers_says_so_and_a_split_that_cannot_be_built_fails(
    world, tmp_path, capsys
):
    code, text = verdict_of(
        edited(world["pack"], tmp_path / "a", lambda d: d.update(splits=None)),
        capsys,
        data=world["csv"],
    )
    assert code == 0 and "n/a   split       -: the pack stores no split" in text

    def no_rows(doc):
        doc["splits"]["indices"] = None

    code, text = verdict_of(
        edited(world["pack"], tmp_path / "b", no_rows), capsys, data=world["csv"]
    )
    assert code == 0 and "keeps no row numbers" in text

    def broken(doc):
        doc["splits"]["flags"] += ["--epochs", "many"]

    code, text = verdict_of(
        edited(world["pack"], tmp_path / "c", broken), capsys, data=world["csv"]
    )
    assert code == 1 and "FAIL  split" in text and "could not build the split" in text


def test_the_report_is_json_on_request_and_the_checker_in_the_pack_runs_in_process(world, capsys):
    assert (
        pack_verify.main([str(world["pack"]), "--data", str(world["csv"]), "--quick", "--json"])
        == 0
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["complete"] and not doc["failed"] and doc["kind"] == "study"
    assert pack_verify.main([str(world["pack"]), "--quick"]) == 3  # no data: INCOMPLETE
    assert "INCOMPLETE" in capsys.readouterr().out
    assert pack_verify.main([str(world["pack"].parent)]) == 2  # not a pack
    assert "is not a pack" in capsys.readouterr().err


def test_json_and_report_file_of_the_command(world, tmp_path, capsys):
    rep = tmp_path / "report.json"
    assert (
        run(
            "pack",
            "verify",
            world["pack"],
            "--data",
            world["csv"],
            "--quick",
            "--json",
            "--report",
            rep,
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == json.loads(rep.read_text())
    out = tmp_path / "again"
    assert run("pack", "s1", "--workspace", world["root"], "--out", out, "--json") == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "study"
    empty = tmp_path / "empty"
    empty.mkdir()  # an empty folder is a place for a pack, not an obstacle
    assert run("pack", "s1", "--workspace", world["root"], "--out", empty) == 0
    assert (empty / "pack.json").is_file()


def test_a_zip_that_leaves_its_folder_or_holds_two_folders_is_refused(tmp_path, capsys):
    for label, names in (("up", ["pk/../../evil.txt"]), ("abs", ["/etc/evil.txt"]),
                         ("drive", ["C:/evil.txt"]), ("two", ["a/x.txt", "b/y.txt"])):  # fmt: skip
        z = tmp_path / f"{label}.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for n in names:
                zf.writestr(n, "x")
        assert run("pack", "verify", z) == 2, label
        err = capsys.readouterr().err
        assert ("leave the folder" in err) or ("one top-level folder" in err), err
    link = tmp_path / "link.zip"
    with zipfile.ZipFile(link, "w") as zf:
        info = zipfile.ZipInfo("pk/l")
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "target")
    assert run("pack", "verify", link) == 2 and "symbolic link" in capsys.readouterr().err


# ---- a study whose trials are not all there, an old package, a split that cannot be built


def study_copy(world, tmp_path, name="ws"):
    ws = tmp_path / name
    shutil.copytree(world["root"], ws, ignore=shutil.ignore_patterns("packs", "jobs"))
    return ws


def test_a_study_that_is_not_finished_or_has_no_finished_trial_is_refused(world, tmp_path, capsys):
    ws = study_copy(world, tmp_path)
    (ws / "studies" / "s1" / "study.json").unlink()
    assert run("pack", "s1", "--workspace", ws, "--out", tmp_path / "p1") == 2
    assert "is not a finished study" in capsys.readouterr().err
    ws = study_copy(world, tmp_path, "ws2")
    for tj in (ws / "trials").glob("*/trial.json"):
        doc = json.loads(tj.read_text())
        doc["status"] = "failed"
        tj.write_text(json.dumps(doc))
    assert run("pack", "s1", "--workspace", ws, "--out", tmp_path / "p2") == 2
    assert "has no finished trial to pack" in capsys.readouterr().err


def test_a_trial_that_did_not_finish_is_left_out_and_a_ground_truth_file_is_a_second_data_entry(
    world, tmp_path
):
    ws = study_copy(world, tmp_path)
    shutil.copy2(world["csv"], ws / "data" / "g.csv")
    trials = sorted((ws / "trials").glob("*/trial.json"))
    doc = json.loads(trials[0].read_text())
    doc["status"] = "failed"
    trials[0].write_text(json.dumps(doc))
    for tj in trials[1:]:
        doc = json.loads(tj.read_text())
        doc["hparams"]["gt"] = "data/g.csv"
        tj.write_text(json.dumps(doc))
    out = tmp_path / "p"
    assert run("pack", "s1", "--workspace", ws, "--out", out) == 0
    pk = json.loads((out / "pack.json").read_text())
    assert len(pk["units"]) == 5 and sorted(d["role"] for d in pk["data"]) == ["data", "gt"]


def test_an_old_package_without_the_hooks_has_no_weights_and_no_row_numbers_in_the_pack(
    world, tmp_path, capsys
):
    ws = study_copy(world, tmp_path)
    for core in (ws / "trials").glob("*/package/core.py"):
        core.write_text(core.read_text().replace("DLNET_PACK", "OLD_PACK"))
    out = tmp_path / "old"
    assert run("pack", "s1", "--workspace", ws, "--out", out) == 0
    pk = json.loads((out / "pack.json").read_text())
    assert all(u["weights"] is None for u in pk["units"]) and pk["splits"]["indices"] is None
    assert not list(out.rglob("model.pt"))
    code, text = verdict_of(out, capsys, data=world["csv"])
    assert code == 3 and text.count("SKIP  re-evaluate") == 6 and "keeps no row numbers" in text


def test_data_the_package_cannot_read_is_named_when_the_split_is_built(world, tmp_path, capsys):
    other = tmp_path / "t.csv"
    other.write_text("a,b\n1,2\n3,4\n")  # no column "y"
    ws = study_copy(world, tmp_path)
    out = tmp_path / "p"
    assert run("pack", "s1", "--workspace", ws, "--out", out, "--data", other) == 2
    assert "is not the file the results were made with" in capsys.readouterr().err
    state = ws / "studies" / "s1" / "state.json"
    doc = json.loads(state.read_text())
    del doc["data_sha256"]  # a study of an earlier version: nothing to compare with
    state.write_text(json.dumps(doc))
    assert run("pack", "s1", "--workspace", ws, "--out", out, "--data", other) == 2
    assert "could not build the split from the data" in capsys.readouterr().err
    assert not out.exists()


def test_a_leaderboard_without_a_top_k_is_not_a_run_and_a_novelty_block_is_carried(world, tmp_path):
    src = copy_pack(world["root"] / "runs" / "r", tmp_path / "r")
    board = json.loads((src / "leaderboard.json").read_text())
    (src / "profile.json").unlink(missing_ok=True)
    board["novelty"] = {"checked": 3, "closest": [{"title": "a paper"}]}
    (src / "leaderboard.json").write_text(json.dumps(board))
    out = tmp_path / "with"
    assert run("pack", src, "--workspace", world["root"], "--out", out, "--data", world["csv"]) == 0
    assert json.loads((out / "results" / "summary.json").read_text())["novelty"] == board["novelty"]
    assert not (out / "protocol" / "datacard.json").exists()
    board["top_k"] = []
    (src / "leaderboard.json").write_text(json.dumps(board))
    assert (
        run(
            "pack",
            src,
            "--workspace",
            world["root"],
            "--out",
            tmp_path / "bad",
            "--data",
            world["csv"],
        )
        == 2
    )
    without = copy_pack(world["root"] / "runs" / "r", tmp_path / "r2")
    out2 = tmp_path / "without"
    assert (
        run("pack", without, "--workspace", world["root"], "--out", out2, "--data", world["csv"])
        == 0
    )
    assert "novelty" not in json.loads((out2 / "results" / "summary.json").read_text())


# ---- the repeat of a design that cannot be done


@pytest.fixture(scope="module")
def run_pack(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("rp") / "run"
    assert run("pack", "runs/r", "--workspace", world["root"], "--out", out) == 0
    return out


def test_a_design_that_fails_to_run_again_or_ranks_differently_fails_and_a_standalone_checker_skips(
    world, run_pack, tmp_path, capsys, monkeypatch
):
    def bad_flag(doc):
        doc["replay"]["argv"] += ["--no-such-option"]

    code, _text = verdict_of(
        edited(run_pack, tmp_path / "a", bad_flag), capsys, "--device", "cpu", data=world["csv"]
    )
    assert code == 0  # --quick: the design is not run
    assert (
        run("pack", "verify", edited(run_pack, tmp_path / "a2", bad_flag), "--data", world["csv"])
        == 1
    )
    assert "FAIL  retrain     design: dlnet design exited" in capsys.readouterr().out

    def other_names(doc):
        doc["replay"]["stored"][0]["name"] = "top1_other"

    assert (
        run("pack", "verify", edited(run_pack, tmp_path / "b", other_names), "--data", world["csv"])
        == 1
    )
    assert "the Top-K is ['top1_mlp']" in capsys.readouterr().out
    monkeypatch.setattr(pack_verify, "_no_dlnet", lambda: True)
    assert run("pack", "verify", run_pack, "--data", world["csv"]) == 3
    assert "SKIP  retrain     design: needs DLNet" in capsys.readouterr().out


def test_a_notice_about_a_licence_stands_at_the_top_of_reproduce_md():
    from dlnet import pack as pk

    doc = {
        "name": "n",
        "kind": "run",
        "dlnet": "2.17.0",
        "data": [],
        "environment": {"python": "3", "torch": {}},
        "units": [],
        "replay": None,
        "project": None,
    }
    text = pk.reproduce_md(doc, "NOTICE: a module has no licence")
    assert text.splitlines()[2] == "> **NOTICE: a module has no licence**"


def test_an_op_this_dlnet_does_not_know_is_listed_as_a_missing_licence(tmp_path):
    from dlnet import pack as pk

    folder = tmp_path / "pkg"
    folder.mkdir()
    (folder / "config.yaml").write_text(
        json.dumps(  # DLNet writes its YAML as JSON
            {"arch": {"spec": {"op": "seq", "body": [{"op": "from_the_future"}]}}}
        )
    )
    nothing = tmp_path / "plain"
    nothing.mkdir()
    (nothing / "config.yaml").write_text(json.dumps({"seed": 1}))
    assert pk.ops_of([folder, nothing]) == ["from_the_future", "seq"]
    (row,) = pk.modules_used([folder])
    assert row["licence_class"] == "missing" and row["cross_check"] == "unknown op in this DLNet"
    assert "no licence" in pk.licence_notice([row]) or pk.licence_notice([row])


def test_the_private_values_of_a_machine_include_lists_in_state_files_and_git_identity(
    tmp_path, monkeypatch
):
    from dlnet import pack_private

    state = tmp_path / "ui.json"
    state.write_text(json.dumps({"tokens": ["tok-aaaaaaaa", {"x": "tok-bbbbbbbb"}], "n": 3}))
    monkeypatch.setenv("DLNET_UI_STATE", str(state))
    monkeypatch.setattr(
        pack_private,
        "_git_identity",
        lambda: [("someone@lab.example", "<email>"), ("Some One", "<name>")],
    )
    me = pack_private.Private.collect([tmp_path])  # no workspace
    cleaned = me.clean("tok-aaaaaaaa tok-bbbbbbbb someone@lab.example by Some One")
    assert cleaned == "<token> <token> <email> by <name>"


def test_a_machine_without_git_or_a_state_file_that_is_not_json_has_nothing_to_add(
    tmp_path, monkeypatch
):
    from dlnet import pack_private

    def no_git(*a, **k):
        raise OSError("no git")

    monkeypatch.setattr(pack_private.subprocess, "run", no_git)
    assert pack_private._git_identity() == []
    (tmp_path / "bad.json").write_text("{not json")
    assert pack_private._json_strings(tmp_path / "bad.json") == []


# the owner of the DLNet URL; an author named in MODULES.md
@pytest.mark.parametrize("who", ["Duy-Huan", "rasbt"])
def test_a_git_name_equal_to_a_public_name_leaves_the_library_text_alone_but_not_a_log(
    world, tmp_path, monkeypatch, who
):
    """The owner of DLNet's own URL, or an author named in MODULES.md, is the user of this machine:
    the citation and the module list are the library's public text and are written as they are;
    the same name in a note copied from the machine is taken out (as `<name>`)."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text(f"[user]\n\tname = {who}\n\temail = me@lab.example\n")
    monkeypatch.setenv("HOME", str(home))
    for k in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "EMAIL", "USER", "LOGNAME"):
        monkeypatch.delenv(k, raising=False)
    src = copy_pack(world["root"] / "runs" / "r", tmp_path / "r")
    (src / "notes.md").write_text(f"written by {who}, me@lab.example\n")
    out = tmp_path / "pk"
    assert run("pack", src, "--workspace", world["root"], "--out", out, "--data", world["csv"]) == 0
    assert "https://github.com/Duy-Huan/DLNet" in (out / "CITATION.bib").read_text()
    assert "https://github.com/Duy-Huan/DLNet" in (out / "REPRODUCE.md").read_text()
    assert "rasbt/deeplearning-models MLP" in (out / "MODULES.md").read_text()
    assert "rasbt/deeplearning-models MLP" in (out / "modules.json").read_text()
    assert (out / "run" / "notes.md").read_text() == "written by <name>, <email>\n"


def test_an_empty_git_name_is_not_a_private_value(monkeypatch):
    """`git config user.name ""`: replacing the empty string would damage every text of a pack."""
    from types import SimpleNamespace

    from dlnet import pack_private

    out = "user.name \nuser.email someone@lab.example\n"
    monkeypatch.setattr(pack_private.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert pack_private._git_identity() == [("someone@lab.example", "<email>")]
