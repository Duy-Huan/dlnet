"""`dlnet start --data` on data as people have them: it ends at a leaderboard, or at one refusal with a next
step that works; it says what it understood before it trains and what came out in plain words."""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dlnet import cli, doctor, start, start_results, understood
from dlnet.cli_util import CliError

Image = pytest.importorskip("PIL.Image")
LIGHT = ["--per-family", "1", "--zoo", "1", "--evolve", "0"]


@pytest.fixture(autouse=True)
def _here(monkeypatch, tmp_path):
    """A folder of its own, no network, no questions, and a search of a few seconds."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setenv("DLNET_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(doctor, "check_update", list)
    whole = start.proposal
    monkeypatch.setattr(start, "proposal", lambda s, b=None: {**whole(s, b), "topk": 1, "search": LIGHT})  # fmt: skip
    monkeypatch.chdir(tmp_path)


def pic(h=24, w=24, k=0):
    y, x = np.mgrid[:h, :w]
    a = 128 + 80 * np.sin((x + 3 * k) / 5 + k) + 40 * np.cos(y / 7)
    return np.clip(np.stack([a, a * 0.8, 255 - a], -1), 0, 255).astype(np.uint8)


def save(path: str, a) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path)


def class_folders():
    for i, c in enumerate(("cat", "dog", "fox")):
        for k in range(10):
            a = pic(16, 16, k)
            a[..., i] = 255
            save(f"animals/{c}/{k}.png", a)


def masks():
    for k in range(12):
        a, m = pic(16, 16, k), np.zeros((16, 16), np.uint8)
        m[4:10, k % 6 : k % 6 + 6] = 255
        a[m > 0] = 255
        save(f"cells/images/{k}.png", a)
        save(f"cells/masks/{k}.png", m)


def photos():
    for k in range(10):
        save(f"photos/p{k}.png", pic(40 + 4 * (k % 2), 48, k))


def pairs():
    g = np.random.default_rng(0)
    for k in range(6):
        a = pic(32, 32, k)
        save(f"pairs/clean/{k}.png", a)
        save(f"pairs/noisy/{k}.png", np.clip(a + g.normal(0, 25, a.shape), 0, 255).astype(np.uint8))


def wav():
    for c, f in (("low", 0.05), ("high", 0.2)):
        Path("sounds", c).mkdir(parents=True)
        for k in range(10):
            with wave.open(f"sounds/{c}/{k}.wav", "wb") as w:
                w.setparams((1, 2, 1000, 0, "NONE", ""))
                w.writeframes((8000 * np.sin(2 * np.pi * f * np.arange(64) + k)).astype("<i2").tobytes())  # fmt: skip


def patients(n=60) -> pd.DataFrame:
    g = np.random.default_rng(0)
    d = pd.DataFrame(g.normal(size=(n, 3)), columns=["age", "dose", "weight"])
    return d.assign(state=np.where(d.age + d.dose > 0, "ill", "well"))


def sales(n=80) -> pd.DataFrame:
    g = np.random.default_rng(0)
    d = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=n).strftime("%Y-%m-%d")})
    d["visitors"] = g.integers(50, 200, n)
    return d.assign(sales=d.visitors * 2.5 + g.normal(0, 5, n))


def reviews():
    words = {
        "good": ["great", "lovely", "perfect", "happy"],
        "bad": ["awful", "broken", "poor", "sad"],
    }
    g = np.random.default_rng(0)
    rows = [("it was " + " ".join(g.choice(words[m], 4)) + " after a few weeks of use at home", m)
            for m in ("good", "bad") * 20]  # fmt: skip
    pd.DataFrame(rows, columns=["review", "mood"]).to_csv("reviews.csv", index=False)


def cube():
    y, x = np.mgrid[:96, :96]
    bands = [np.sin(x / 9 + b / 3) + np.cos(y / 7) + 2 + b * 0.1 for b in range(6)]
    return np.stack(bands, -1).astype(np.float32)


def h5():
    with pytest.importorskip("h5py").File("scene.h5", "w") as f:
        f["cube"] = cube()


def tif():
    pytest.importorskip("tifffile").imwrite("scene.tif", np.moveaxis(cube(), 2, 0))


def xlsx():
    pytest.importorskip("openpyxl")
    patients().to_excel("patients.xlsx", index=False)


def parquet():
    pytest.importorskip("pyarrow")
    patients().to_parquet("patients.parquet")


def nifti():
    nib = pytest.importorskip("nibabel")
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), np.eye(4)), "scan.nii.gz")


RUNS = {
    # raw data: (how it is made, the arguments, the plugin, words of step 2)
    "class folders": (class_folders, "animals", "image_classification",
                      "predict one of 3 classes: cat, dog, fox (10 pictures each)"),
    "image and mask": (masks, "cells", "image_segmentation", "give every pixel one of 2 classes: 0, 1"),
    "unlabelled pictures": (photos, "photos", "image_reconstruction", "--plugin image_restoration --task denoising"),
    "noisy and clean": (pairs, "pairs", "image_restoration", "turn the degraded images into the clean ones"),
    "sounds": (wav, "sounds", "audio", "predict one of 2 classes: high, low (10 recordings each)"),
    "excel": (xlsx, "patients.xlsx --target state", "tabular", "60 rows (3 columns to learn from)"),
    "parquet": (parquet, "patients.parquet --target state", "tabular", "predict `state`, one of 2 classes: ill ("),
    "table with a date": (lambda: sales().to_csv("sales.csv", index=False), "sales.csv --target sales", "tabular",
                          "typical error in the unit of `sales`"),
    "split by the date": (lambda: sales().to_csv("sales.csv", index=False), "sales.csv --target sales --time date",
                          "tabular", "the newest 16 rows by `date`"),
    "free text": (reviews, "reviews.csv", "text", "--plugin tabular --target mood"),
    "HDF5 cube": (h5, "scene.h5", "hsi_sr", "--plugin hsi --gt LABELS.mat"),
    "TIFF cube": (tif, "scene.tif --plugin image_restoration --task denoising", "image_restoration", "1 cube (96 x 96 pixels, 6 bands)"),
    "one picture": (lambda: save("one.png", pic(100, 140)), "one.png --task denoising", "image_restoration",
                    "one region of the picture"),
}  # fmt: skip


@pytest.mark.parametrize("name", RUNS)
def test_raw_data_end_at_a_leaderboard(name, capsys):
    make, argv, plugin, words = RUNS[name]
    make()
    argv = ["start", "--data", *argv.split(), "--budget", "8ep", "--out", "r"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    before, _, after = out.partition("[3/4]")
    assert words in before and f"{plugin} (" in before
    assert "[4/4] results: " in after and "best simple method" in after and "verdict: " in after
    assert "-neg" not in out and "YOUR_FILE" not in out and "traceback" not in out.lower()
    assert Path("r/run/leaderboard.md").is_file()
    assert out.index("the data ") < out.index("to learn") < out.index("[3/4]")


def fail(capsys, *argv) -> str:
    """The one message of a command that is refused."""
    with pytest.raises(CliError) as e:
        cli.main(["start", *argv, "--out", "r"])
    err = capsys.readouterr().err
    assert err.count("dlnet: error:") == 1  # was printed twice when the design refused the data
    assert not Path("r/run").exists()
    return e.value.message


def test_a_missing_target_is_said_once_with_the_command_to_run_again(capsys):
    xlsx()
    parquet()
    sales().to_csv("sales.csv", index=False)
    for name, last in (
        ("patients.xlsx", "state"),
        ("patients.parquet", "state"),
        ("sales.csv", "sales"),
    ):
        text = fail(capsys, "--data", name, "--task", "classification")
        assert f"dlnet start --data {name} --target {last} --task classification" in text
        assert name in text and ("age" in text or "visitors" in text)
    sales()[["date"]].to_csv("dates.csv", index=False)
    assert "--target date" in fail(capsys, "--data", "dates.csv")


def test_the_refusals_name_a_step_that_works(capsys, tmp_path):
    Path("coco.json").write_text(json.dumps({"images": [], "annotations": []}), encoding="utf-8")
    assert "images/ + masks/" in fail(capsys, "--data", "coco.json")
    nifti()
    assert "class folders" in fail(capsys, "--data", "scan.nii.gz")
    save("one.png", pic(100, 140))
    text = fail(capsys, "--data", "one.png")
    assert "dlnet design --data one.png --plugin image_restoration --task denoising" in text
    photos()
    text = fail(capsys, "--data", "photos", "--task", "deblurring")
    command = next(x for x in text.split("For the first run: ") if x.startswith("dlnet design"))
    assert (
        "--degrade gauss"
        in cli.build_parser().parse_args(shlex.split(command)[1:]).degrade + command
    )
    assert "--plugin image_restoration" in fail(capsys, "--data", "photos", "--plugin", "audio")
    assert "not found" in fail(capsys, "--data", "nothing.csv")


def test_an_error_of_the_design_is_printed_once(capsys):
    sales().assign(sales=1.0).to_csv("sales.csv", index=False)
    with pytest.raises(CliError):
        cli.main(["start", "--data", "sales.csv", "--target", "sales", "--out", "r"])
    assert capsys.readouterr().err.count("dlnet: error:") == 1


def test_json_has_the_same_facts_as_fields(capsys):
    sales().to_csv("sales.csv", index=False)
    assert cli.main(["start", "--data", "sales.csv", "--target", "sales", "--budget", "8ep", "--out", "r", "--json"]) == 0  # fmt: skip
    r = json.loads(capsys.readouterr().out)
    u = r["understood"]
    assert (u["samples"], u["task"], u["target"], u["date_column"]) == (
        80,
        "regression",
        "sales",
        "date",
    )
    assert (
        u["target_range"][0] < u["target_range"][1]
        and u["n_test"] == 16
        and not u["higher_is_better"]
    )
    assert any("--time date" in o["command"] for o in u["other_meanings"])
    res = r["result"]
    assert float(res["network"]["test_shown"]) > 0 and res["better"] == "lower is better"
    assert "`date`" in res["cautions"][0] and len(res["cautions"]) <= 3
    assert r["next"][0]["command"].startswith("dlnet design --data sales.csv --target sales")


def test_the_commands_under_next_work_when_copied(capsys):
    """Train the best package fully (here for one epoch), then restore one of the photos with it."""
    photos()
    assert cli.main(["start", "--data", "photos", "--task", "denoising", "--budget", "8ep", "--out", "r", "--json"]) == 0  # fmt: skip
    commands = [n["command"] for n in json.loads(capsys.readouterr().out)["next"]]
    longer, train, predict, ui = map(shlex.split, commands)
    args = cli.build_parser().parse_args(longer[1:])
    assert (args.plugin, args.task, args.budget) == ("image_restoration", "denoising", "16ep")
    assert ui == ["dlnet", "ui"] and train[0] == predict[0] == "python"
    for argv in ([*train, "--epochs", "1"], predict):
        r = subprocess.run([sys.executable, *argv[1:]], capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr
    assert Image.open("r/restored.png").size == Image.open("photos/p0.png").size


# ------------------------------------------------------------------ what else could be meant


def other(source, **f):
    base = {"plugin": "tabular", "task": "classification", "target": "y", "time_column": None, "classes": None,
            "samples": 9}  # fmt: skip
    return " | ".join(o["command"] for o in understood.others(source, {**base, **f}, {}))


def test_other_readings_of_a_table_are_named_only_where_there_is_a_choice():
    d = sales().assign(y=np.arange(80) % 5, shop=["a", "b"] * 40)
    d.to_csv("d.csv", index=False)
    five = dict.fromkeys("01234", 16)
    assert "--task regression" in other("d.csv", classes=five)
    assert "--series" not in other("d.csv", task="regression", target="sales")
    d.assign(date=d.date.iloc[[i // 2 for i in range(80)]].to_numpy()).to_csv("d.csv", index=False)
    assert "--plugin forecasting --time date --series shop" in other(
        "d.csv", task="regression", target="sales"
    )
    assert "--task classification" in other("d.csv", task="regression", whole_numbers=True)
    assert other("d.csv", time_column="date", task="regression") == ""
    patients().to_csv("p.csv", index=False)
    assert other("p.csv", target="state", classes={"ill": 1, "well": 1}) == ""
    assert understood.others("p.csv", {"plugin": "tabular"}, {"task": "regression"}) == []


def test_other_readings_of_pictures_and_cubes():
    assert other("photos", plugin="image_reconstruction").count("--plugin image_restoration") == 3
    assert "denoising" not in other(
        "c.h5", plugin="hsi_sr", samples=7
    )  # many cubes are no single scene
    assert understood.others("photos", {"plugin": "image_reconstruction"}, {"plugin": "x"}) == []
    assert other("t.npz", plugin="text") == "" and other("v.npz", plugin="video") == ""


# ------------------------------------------------------------------ the verdict in words

PAIR = {
    "units": 40,
    "unit": "row",
    "reference": "ridge",
    "reliable": True,
    "low": -1.0,
    "high": 1.0,
}


def verdict(facts=None, **v):
    base = {"best_reference": "ridge", "val_margin": 0.0, "val_noise": 0.1, "test_margin": 0.0, "few_units": False,
            "paired": {"val": PAIR, "test": [PAIR]}}  # fmt: skip
    return " ".join(
        start_results.verdict_words({"verdict": {**base, **v}}, facts or {"sample": "row"})
    )


def test_the_verdict_in_words():
    assert "better than the best simple method (ridge), by more than chance" in verdict(beats_reference=True)  # fmt: skip
    text = verdict(val_margin=-0.5, test_margin=-0.5)
    assert (
        text.startswith("the simple method ridge is better than every network")
        and "Use ridge" in text
    )
    assert "more time" in text and "more data" in text
    assert "only once" in verdict(single_seed=True, indicative_win=True)
    assert "no clear difference" in verdict()
    lost = {**PAIR, "low": -8.3, "high": -1.8}
    text = verdict(paired={"val": PAIR, "test": [lost]})
    assert "on the unseen part the simple method ridge is better" in text and "Use ridge" in text
    assert "resembles the training data" in verdict(leaky_split=True)
    few = {"few_units": True, "paired": {"val": PAIR, "test": [{**PAIR, "units": 3}]}}
    assert "3 independent rows" in verdict(**few) and "neither" in verdict(**few)
    assert "ridge is ahead" in verdict(**few, val_margin=-1, test_margin=-1)
    assert "the network is ahead" in verdict(
        {"split_by": "region"}, **few, val_margin=1, test_margin=1
    )
    assert "independent tiles" in verdict({"split_by": "region"}, **few)


def test_cautions_are_the_important_ones_and_at_most_three():
    board = {"warnings": ["92 of 160 validation/test samples are exact duplicates of training samples (x): too good."],
             "top_k": [{"epochs": 4, "hyperparameters": {"epochs": 100}}]}  # fmt: skip
    f = {"date_column": "day", "split_by": "region", "samples": 1, "sample": "cube"}
    text = start_results.cautions(board, f)
    assert (
        len(text) == 3
        and "duplicates" in text[0]
        and "`--time day`" in text[1]
        and "1 cube" in text[2]
    )
    assert start_results.cautions(board, {})[1].startswith("the time ended after 4 rounds")
    assert start_results.cautions({}, {}) == []


def test_the_longer_run_is_longer_and_the_installed_program_runs_the_scripts(monkeypatch):
    assert [start_results._longer(b) for b in (None, "8s", "5m", "10m", "40ep")] == [
        "10m", "10m", "10m", "20m", "80ep"]  # fmt: skip
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert start_results._python() == ["dlnet", "run-script"]


def test_a_restoration_of_a_file_without_pictures_is_tried_on_that_file():
    f = {"plugin": "image_restoration", "read_from": "a.npz"}
    assert start_results._new_data(f) == ("a.npz", "restored.npy")


def test_an_entry_without_a_test_score():
    assert start_results._entry({"name": "a", "val": 0.5}, "val", "accuracy")["test_shown"] == "-"


def test_the_choices_of_the_user_are_passed_on():
    args = SimpleNamespace(plugin="auto", task="denoising", time=None)
    assert start.asked_of(args) == {"plugin": "image_restoration", "task": "denoising"}
    args = SimpleNamespace(plugin="hsi", task=None, time=None)
    assert start.asked_of(args) == {"plugin": "hsi"}


def test_photos_are_enlarged_by_the_restoration_and_cubes_by_hsi_sr(tmp_path):
    photos = tmp_path / "photos" / "sea"
    photos.mkdir(parents=True)
    (photos / "a.JPG").touch()
    (tmp_path / "cubes").mkdir()
    ask = lambda data: start.asked_of(
        SimpleNamespace(plugin="auto", task="super_resolution", time=None, data=data)
    )
    both = {"plugin": "image_restoration", "task": "super_resolution"}
    assert ask(str(tmp_path / "photos")) == ask("one.png") == both
    for other in (str(tmp_path / "cubes"), "cube.mat", None):
        assert ask(other) == {"task": "super_resolution"}


def test_a_run_without_a_verdict_shows_what_there_is(tmp_path):
    said = start_results.summary({"metric": "accuracy", "top_k": []}, {}, tmp_path)
    assert said["verdict"] == "" and said["statistics"] == []
    text = start_results.lines({**said, "next": []}, tmp_path)
    assert "higher is better" in text[0] and not any("verdict:" in x for x in text)


def test_the_date_of_a_table_is_said_once(capsys):
    f = {"plugin": "tabular", "notes": ["`day` looks like a date", "two rows are empty"], "other_meanings": [],
         **{k: "x" for k, _ in understood.ROWS}}  # fmt: skip
    args = SimpleNamespace(plugin="auto", task=None, time=None, json=False)
    start._explain(args, f, {"budget": "1m"}, False)
    out = capsys.readouterr().out
    assert "two rows are empty" in out and "looks like a date" not in out
