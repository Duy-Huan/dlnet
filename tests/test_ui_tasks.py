"""New design asks what to do with a file and shows where the score comes from (dlnet/ui_tasks.py).

The parts on the picture are compared with the data the plugin trains on, pixel by pixel."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import re
import struct
import threading
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import test_ui as _ui

from dlnet import cli, design_run, plugins, samples, service, ui_tasks, understood
from dlnet.cli_util import CliError

io_mat = pytest.importorskip("scipy.io")
Image = pytest.importorskip("PIL.Image")
ui = _ui.ui
RNG = np.random.default_rng


def scene(h=96, w=64, b=8, dtype=np.float32):
    y, x = np.mgrid[:h, :w]
    bands = [np.sin(x / 9 + k / 3) + np.cos(y / 7) + 2 + k * 0.1 for k in range(b)]
    return (np.stack(bands, -1) * 100).astype(dtype)


def labels(h=96, w=64, classes=3):
    gt = np.zeros((h, w), dtype=np.uint8)
    for k in range(classes):
        gt[4 : h - 4, 2 + k * (w // classes) : (k + 1) * (w // classes) - 2] = k + 1
    return gt


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """A workspace, and what the endpoints need of the dashboard."""
    monkeypatch.setenv("DLNET_CACHE_DIR", str(tmp_path / "cache"))
    space = service.Workspace(tmp_path / "ws")
    ui_tasks._CACHE.clear()
    return SimpleNamespace(
        ws=space, svc=SimpleNamespace(_torch=threading.Lock()), data=space.root / "data"
    )


def save_scene(folder: Path, name="PaviaU", gt=True, **size):
    io_mat.savemat(folder / f"{name}.mat", {"paviaU": scene(**size)})
    if gt:
        size.pop("b", None)
        io_mat.savemat(folder / f"{name}_gt.mat", {"paviaU_gt": labels(**size)})


def pictures(folder: Path, n=6, classes=("",), side=40):
    for c in classes:
        (folder / c).mkdir(parents=True, exist_ok=True)
        for k in range(n):
            a = np.clip(scene(side, side, 3) / 4 + 10 * k, 0, 255).astype(np.uint8)
            Image.fromarray(a).save(folder / c / f"{k}.png")


def by_id(found):
    return {c["id"]: c for c in found}


# ------------------------------------------------------------------ what can be done with a file


def test_a_scene_can_be_classified_enlarged_fused_and_restored(tmp_path):
    save_scene(tmp_path)
    found = ui_tasks.choices(tmp_path / "PaviaU.mat")
    assert [c["id"] for c in found] == [
        "classify_pixels",
        "super_resolution",
        "fusion",
        "denoising",
        "deblurring",
    ]
    assert all(c["possible"] and c["why"] == "" and c["title"] and c["what"] for c in found)
    c = by_id(found)
    # today's detection reads a .mat as a scene to classify; the labels next to it are named
    assert [x["id"] for x in found if x["default"]] == ["classify_pixels"]
    assert c["classify_pixels"]["options"] == {"gt": str(tmp_path / "PaviaU_gt.mat")}
    assert "PaviaU_gt.mat" in c["classify_pixels"]["what"]
    assert c["super_resolution"]["options"] == {"plugin": "hsi_sr"}
    assert c["fusion"]["options"] == {"plugin": "hsi_sr", "task": "fusion"}
    assert c["denoising"]["options"] == {"plugin": "image_restoration", "task": "denoising"}
    assert c["deblurring"]["options"]["degrade"] == "gauss"


def test_a_scene_without_labels_says_what_the_classification_needs(tmp_path):
    save_scene(tmp_path, gt=False)
    found = ui_tasks.choices(tmp_path / "PaviaU.mat")
    first = found[0]
    assert (first["id"], first["possible"]) == ("classify_pixels", False)
    assert "a file with one class number per pixel" in first["why"]
    assert not any(c["default"] for c in found)  # the user has to say it: today's reading fails
    # labels of another scene, or of another size, are no labels of this one
    io_mat.savemat(tmp_path / "KSC_gt.mat", {"gt": labels()})
    io_mat.savemat(tmp_path / "PaviaU_gt.mat", {"gt": labels(80, 64)})
    assert not ui_tasks.choices(tmp_path / "PaviaU.mat")[0]["possible"]
    # a file the user names is taken at its word
    c = ui_tasks.choices(tmp_path / "PaviaU.mat", gt=tmp_path / "KSC_gt.mat")[0]
    assert c["possible"] and c["default"] and c["options"] == {"gt": str(tmp_path / "KSC_gt.mat")}


def test_labels_inside_the_file_need_no_second_one(tmp_path):
    io_mat.savemat(tmp_path / "s.mat", {"cube": scene(), "gt": labels()})
    np.savez(tmp_path / "s.npz", cube=scene(), gt=labels())
    for name in ("s.mat", "s.npz"):
        c = ui_tasks.choices(tmp_path / name)[0]
        assert c["possible"] and c["default"] and c["options"] == {}
    npz = by_id(ui_tasks.choices(tmp_path / "s.npz"))
    assert npz["denoising"]["options"]["cube_key"] == "cube"  # the .npz reader has to be told
    np.save(tmp_path / "c.npy", scene())
    assert not ui_tasks.choices(tmp_path / "c.npy")[0]["possible"]


def test_few_bands_are_no_fusion_and_a_label_map_is_no_scene(tmp_path):
    save_scene(tmp_path, b=4)
    fusion = by_id(ui_tasks.choices(tmp_path / "PaviaU.mat"))["fusion"]
    assert not fusion["possible"] and "more than 4 bands" in fusion["why"]
    assert ui_tasks.choices(tmp_path / "PaviaU_gt.mat") == []
    (tmp_path / "x.mat").write_bytes(b"no matlab file")
    assert ui_tasks.choices(tmp_path / "x.mat") == []
    assert ui_tasks.choices(tmp_path / "missing.csv") == []


@pytest.mark.parametrize("header", [False, True])
def test_a_matlab_7_3_file_is_a_scene_too(tmp_path, header):
    """HDF5 as h5py writes it, and as MATLAB does: behind 512 bytes of its own; that one is read like v7."""
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "s.mat"
    with h5py.File(path, "w", userblock_size=512 * header) as f:
        f["cube"] = scene().T
        f.create_group("#refs#")
    if header:
        with path.open("r+b") as f:
            f.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\x00\x02IM")
    found = by_id(ui_tasks.choices(path))
    sharper = found["super_resolution"]
    assert sharper["possible"] and sharper["default"] == (not header)
    assert sharper["options"] == ({"plugin": "hsi_sr"} if header else {})
    assert not found["classify_pixels"]["possible"]
    np.save(tmp_path / "gt.npy", labels())
    named = by_id(ui_tasks.choices(path, gt=tmp_path / "gt.npy"))["classify_pixels"]
    assert named["default"] and named["options"]["gt"] == str(tmp_path / "gt.npy")


def test_a_stack_of_cubes_is_for_super_resolution_and_fusion(tmp_path):
    np.savez(tmp_path / "many.npz", hr=np.stack([scene()] * 6))
    found = by_id(ui_tasks.choices(tmp_path / "many.npz"))
    assert found["super_resolution"]["default"] and found["fusion"]["possible"]
    assert not {"denoising", "deblurring"} & set(found)


def test_pictures(tmp_path):
    pictures(tmp_path / "photos")
    pictures(tmp_path / "pets", 4, ("cat", "dog"))
    plain = ui_tasks.choices(tmp_path / "photos")
    assert [c["id"] for c in plain] == ["autoencoder", "enlarge", "denoising", "deblurring"]
    assert plain[0]["default"] and plain[0]["options"] == {}  # what the detection does today
    labelled = ui_tasks.choices(tmp_path / "pets")
    assert labelled[0]["id"] == "classify_pictures" and labelled[0]["default"]
    assert by_id(labelled)["enlarge"]["options"] == {
        "plugin": "image_restoration",
        "task": "super_resolution",
    }
    one = ui_tasks.choices(tmp_path / "photos" / "0.png")
    assert [c["id"] for c in one] == ["enlarge", "denoising", "deblurring"]
    assert not any(c["default"] for c in one)


def test_arrays_of_pictures_and_kinds_with_one_use(tmp_path):
    g = RNG(0)
    np.savez(tmp_path / "x.npz", X=g.random((40, 12, 12, 3)), y=g.integers(0, 2, 40))
    assert [c["id"] for c in ui_tasks.choices(tmp_path / "x.npz")][:2] == [
        "classify_pictures",
        "enlarge",
    ]
    np.savez(tmp_path / "m.npz", X=g.random((40, 12, 12)), y=g.integers(0, 2, (40, 12, 12)))
    assert ui_tasks.choices(tmp_path / "m.npz")[0]["id"] == "segment"
    # channels first: the restoration refuses it, so there is one use and no question
    np.savez(tmp_path / "cf.npz", X=g.random((40, 3, 12, 12)), y=g.integers(0, 2, 40))
    assert ui_tasks.choices(tmp_path / "cf.npz") == []
    np.savez(tmp_path / "t.npz", X=g.random((40, 32, 2)), y=g.integers(0, 2, 40))
    np.savez(tmp_path / "p.npz", noisy=g.random((8, 32, 32)), clean=g.random((8, 32, 32)))
    assert ui_tasks.choices(tmp_path / "t.npz") == ui_tasks.choices(tmp_path / "p.npz") == []


def table(n=60, dates=True):
    d = pd.DataFrame({"visitors": RNG(0).integers(50, 200, n)})
    if dates:
        d.insert(0, "date", pd.date_range("2023-01-01", periods=n).strftime("%Y-%m-%d"))
    d["shop"] = ["a", "b"] * (n // 2)
    return d.assign(sales=d.visitors * 2.5)


def test_a_table_with_dates_can_be_predicted_tested_on_the_future_or_forecast(tmp_path):
    csv = tmp_path / "sales.csv"
    table().to_csv(csv, index=False)
    found = ui_tasks.choices(csv, target="sales")
    assert [c["id"] for c in found] == ["predict", "predict_future", "forecast"]
    assert found[0]["default"] and found[0]["options"] == {} and "sales" in found[0]["what"]
    assert found[1]["options"] == {"time": "date"}
    assert found[2]["options"] == {"plugin": "forecasting", "time": "date"}
    word = by_id(ui_tasks.choices(csv, target="shop"))["forecast"]
    assert not word["possible"] and "a column of numbers" in word["why"]
    table(dates=False).to_csv(csv, index=False)
    assert ui_tasks.choices(csv, target="sales") == []  # one use: no question
    assert ui_tasks.choices(csv) == []


def test_the_terminal_and_the_page_have_one_list(tmp_path):
    """`dlnet start` says what else could be meant from the same uses the cards come from."""
    f = {"plugin": "hsi_sr", "samples": 1}
    said = understood.others("c.h5", f, {})
    uses = [u for u in understood.uses("hsi_sr") if not u["default"]]
    assert [o["meaning"] for o in said] == [u["meaning"] for u in uses]
    text = " | ".join(o["command"] for o in said)
    for words in (
        "--plugin hsi --gt LABELS.mat",
        "--task fusion",
        "--task denoising",
        "--degrade gauss",
    ):
        assert words in text
    for o in said:  # every command is one the program takes
        cli.build_parser().parse_args(o["command"].split()[1:])


def test_the_words_that_mark_a_label_file_are_those_of_the_page():
    src = (_ui.UI / "js" / "forms.js").read_text(encoding="utf-8")
    for name, own in (("GT_WORDS", understood.GT_WORDS), ("SCENE_WORDS", understood.SCENE_WORDS),
                      ("ARRAY_EXT", understood.ARRAY_EXT)):  # fmt: skip
        assert set(
            re.findall(r'"([\w.]+)"', re.search(rf"const {name} = \[([^\]]+)\]", src)[1])
        ) == set(own)


def test_the_labels_that_belong_to_a_scene():
    near = [
        Path("d") / f"{n}.mat"
        for n in ("Indian_pines_corrected", "Indian_pines_gt", "KSC", "PaviaU_gt", "PaviaU")
    ]
    of = lambda name, files=near: getattr(understood.labels_near(Path(name), files), "name", None)
    assert (
        of("d/PaviaU.mat") == "PaviaU_gt.mat"
        and of("d/Indian_pines_corrected.mat") == "Indian_pines_gt.mat"
    )
    assert of("d/KSC.mat") is None and of("d/PaviaU_gt.mat") is None and of("d/PaviaU.tif") is None
    assert of("a/scene.mat", [Path("a/scene.mat"), Path("a/groundtruth.mat")]) == "groundtruth.mat"


# ------------------------------------------------------------------ which card is on


def test_the_card_of_a_run_and_a_setting_that_contradicts_it(tmp_path):
    save_scene(tmp_path)
    found = ui_tasks.choices(tmp_path / "PaviaU.mat")
    pick = lambda values, asked=None: ui_tasks.chosen(found, "hsi", values, asked)
    assert pick({}) == ("classify_pixels", [])
    assert pick({"plugin": "hsi_sr"}) == ("super_resolution", [])
    assert (
        pick({"plugin": "super_resolution", "task": "super_resolution"})[0] == "super_resolution"
    )  # an alias
    assert pick({"plugin": "hsi_sr", "task": "fusion"})[0] == "fusion"
    assert pick({"plugin": "image_restoration", "task": "deblurring", "degrade": "motion"}) == (
        "deblurring",
        [],
    )
    assert pick({"plugin": "tabular"}) == (None, [])
    # the user pressed a card and then set something else by hand: the hand wins and is named
    assert pick({"plugin": "hsi"}, "super_resolution") == ("super_resolution", ["--plugin hsi"])
    assert pick({}, "super_resolution") == ("super_resolution", ["--plugin auto"])
    assert pick({"plugin": "hsi_sr", "task": "fusion"}, "super_resolution") == (
        "super_resolution",
        ["--task fusion"],
    )
    assert pick({"plugin": "image_restoration", "task": "denoising"}, "deblurring")[1] == [
        "--task denoising"
    ]
    assert pick({"plugin": "hsi_sr"}, "classify_pixels")[1] == ["--plugin hsi_sr"]
    assert pick({}, "nonsense") == ("classify_pixels", [])


def test_the_card_of_a_table_run(tmp_path):
    csv = tmp_path / "sales.csv"
    table().to_csv(csv, index=False)
    found = ui_tasks.choices(csv, target="sales")
    pick = lambda values, asked=None: ui_tasks.chosen(found, "tabular", values, asked)
    assert pick({"task": "regression"})[0] == "predict"
    assert pick({"time": "date"})[0] == "predict_future"
    assert pick({"plugin": "forecasting", "time": "date"})[0] == "forecast"
    assert pick({"time": "date"}, "predict") == ("predict", ["--time date"])
    assert pick({}, "predict_future") == ("predict_future", ["--time not set"])


def test_a_choice_that_is_not_possible_is_not_on(tmp_path):
    save_scene(tmp_path, gt=False)
    found = ui_tasks.choices(tmp_path / "PaviaU.mat")
    assert ui_tasks.chosen(found, "hsi", {}, None) == (None, [])
    assert ui_tasks.chosen(found, "hsi", {}, "classify_pixels") == (None, [])


def test_the_question_as_an_endpoint(ws):
    save_scene(ws.data)
    r = ui_tasks.question(ws, {"data": "data/PaviaU.mat", "values": {}})
    assert r["chosen"] == "classify_pixels" and r["against"] == [] and r["name"] == "PaviaU.mat"
    assert by_id(r["choices"])["classify_pixels"]["options"] == {"gt": "data/PaviaU_gt.mat"}
    r = ui_tasks.question(ws, {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", "task": "super_resolution",
                               "values": {"plugin": "hsi_sr"}})  # fmt: skip
    assert r["chosen"] == "super_resolution"
    design = next(
        c
        for c in __import__("dlnet.cli_schema", fromlist=["x"]).commands()
        if c["name"] == "design"
    )
    known = {o["dest"] for o in design["options"]}
    for c in r["choices"]:  # the settings on the page are options of the program
        assert set(c["settings"]) <= known and set(c["options"]) <= known and c["settings"]
    with pytest.raises(service.ServiceError):
        ui_tasks.question(ws, {"data": "../secret.mat"})
    with pytest.raises(service.ServiceError):
        ui_tasks.question(ws, {"data": "data/PaviaU.mat", "gt": "../x.mat"})


# ------------------------------------------------------------------ where the score comes from


def prepared(app, values):
    """The data dict of the design with these options: what is trained."""
    line = ["design", "--out", "unused"]
    for k, v in values.items():
        line += [
            f"--{k.replace('_', '-')}",
            str(app.ws.root / v if k in ("data", "gt", "split_file") else v),
        ]
    args = cli.build_parser().parse_args(line)
    plugin = plugins.route(args.data) if args.plugin == "auto" else plugins.get_plugin(args.plugin)
    with contextlib.redirect_stdout(io.StringIO()):
        return design_run.prepare_data(plugin, args)


def covered(data, shape, patch, whole=None):
    """0 nothing, 1 training, 2 validation, 3 test: the pixels under the tiles of the data dict."""
    out = np.zeros(shape, dtype=np.uint8)
    for code, part in enumerate(("tr", "va", "te"), 1):
        h, w = whole if whole and code > 1 else (patch, patch)
        for i, r, c in data["tile_at"][part]:
            if i == 0:
                out[r : r + h, c : c + w] = code
    return out


SR = [
    {"plugin": "hsi_sr"},
    {"plugin": "hsi_sr", "scale": 4, "degrade": "gauss", "sr_patch": 16, "region_place": 1},
    {"plugin": "hsi_sr", "scale": 2, "sr_patch": 16, "test_region": "0,0,16,48", "sr_stride": 16},
    {"plugin": "hsi_sr", "task": "fusion", "sr_patch": 16, "msi_bands": 3},
    {"plugin": "hsi_sr", "sr_split": "tile", "sr_patch": 16, "seed": 3},
    {"plugin": "image_restoration", "task": "denoising", "sr_patch": 16, "region_place": 2},
    {"plugin": "image_restoration", "task": "deblurring", "degrade": "motion", "sr_patch": 16},
    {"plugin": "image_restoration", "task": "super_resolution", "scale": 2, "sr_patch": 16},
]


@pytest.mark.parametrize("options", SR)
def test_the_parts_of_a_scene_are_those_of_the_run(ws, options):
    save_scene(ws.data, gt=False)
    values = {"data": "data/PaviaU.mat", **options}
    data, seen = prepared(ws, values), ui_tasks.look(ws, values)
    want = covered(data, (96, 64), data["info"]["patch"])
    assert np.array_equal(seen.area, want) and len(np.unique(want)) >= 3
    r = ui_tasks.parts(ws, {"values": values})
    assert [c["n"] for c in r["counts"]] == [
        data["info"][k] for k in ("n_train", "n_val", "n_test")
    ]
    boxes = {
        b["part"]: [b["row"], b["col"], b["height"], b["width"]] for b in r["picture"]["boxes"]
    }
    assert boxes == (data["info"]["regions"] or {})
    if boxes:
        assert r["place"]["value"] == values.get("region_place", 0) and r["place"]["choices"] == [
            0,
            1,
            2,
            3,
        ]
        assert "seed" in r["seed"] and "do not move" in r["seed"]
    else:
        assert (
            r["place"] is None
            and f"--seed {values.get('seed', 0)}" in r["seed"]
            and "optimistic" in r["leakage"]
        )
    assert (r["picture"]["height"], r["picture"]["width"]) == (96, 64)


CLASSES = [
    {},
    {"split": "disjoint", "patch": 5, "seed": 2},
    {"split": "pixel", "patch": 7},
    {"split": "block", "patch": 5, "block_size": 12},
    {"split": "disjoint", "patch": 5, "train_per_class": 20, "val_per_class": 10},
    {"split_file": "data/split.npz", "patch": 1},
]


@pytest.mark.parametrize("options", CLASSES)
def test_the_pixels_of_a_classification_are_those_of_the_run(ws, options):
    save_scene(ws.data)
    gt = labels().astype(int)
    train, test = gt.copy(), gt.copy()
    train[40:] = 0
    test[:60] = 0
    np.savez(ws.data / "split.npz", train=train, test=test)
    values = {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", **options}
    data, seen = prepared(ws, values), ui_tasks.look(ws, values)
    for code, part in enumerate(("train", "val", "test"), 1):
        assert np.array_equal(
            np.flatnonzero(seen.area.ravel() == code), np.sort(data["split"][part])
        )
        own = {"train": "tr", "val": "va", "test": "te"}[part]
        at = data["split"][part]
        assert np.array_equal(seen.classes.ravel()[at], data["y_raw"][own] + 1)
    r = ui_tasks.parts(ws, {"values": values})
    assert [{k: c[k] for k in ("train", "val", "test", "left_out")} for c in r["classes"]] == [
        {k: c[k] for k in ("train", "val", "test", "left_out")}
        for c in data["info"]["class_pixels"]
    ]
    assert [m["part"] for m in r["maps"]] == ["train", "val", "test"]
    assert r["place"] is None and r["picture"]["boxes"] == []
    leaks = data["info"]["overlap"]["test"] > 0
    assert ("optimistic" in r["leakage"]) == leaks


def decode(uri):
    """(rows, cols, 3) of a PNG written by dlnet/picture.py."""
    raw = base64.b64decode(uri.split(",", 1)[1])
    w, h = struct.unpack(">II", raw[16:24])
    n = struct.unpack(">I", raw[33:37])[0]
    lines = np.frombuffer(zlib.decompress(raw[41 : 41 + n]), dtype=np.uint8).reshape(h, 1 + 3 * w)
    return lines[:, 1:].reshape(h, w, 3)


def test_the_picture_shows_the_scene_the_unused_part_and_pixels_without_data(ws):
    cube = scene(b=8)
    cube[30:34, 10:20] = np.nan
    io_mat.savemat(ws.data / "s.mat", {"cube": cube})
    values = {"data": "data/s.mat", "plugin": "hsi_sr", "sr_patch": 8}
    seen = ui_tasks.look(ws, values)
    assert np.array_equal(seen.bad, ~np.isfinite(cube).all(2))
    r = ui_tasks.parts(ws, {"values": values})
    img = decode(r["picture"]["src"])
    invalid = img[seen.bad]
    assert (
        set(map(tuple, invalid)) <= {ui_tasks.NO_DATA, ui_tasks.NO_DATA_2}
        and len(np.unique(invalid, axis=0)) == 2
    )
    names = [x["id"] for x in r["picture"]["legend"]]
    assert names == ["train", "val", "test", "unused", "invalid"]
    assert r["picture"]["legend"][-1]["note"].startswith("40 pixels")
    from dlnet import picture

    plain = picture.Look.of(cube).draw(cube)
    used = (seen.area > 0) & ~seen.bad
    assert np.array_equal(img[used], plain[used])  # the parts with boxes keep their true colour
    assert not np.array_equal(
        img[(seen.area == 0) & ~seen.bad], plain[(seen.area == 0) & ~seen.bad]
    )
    assert "test region" in r["picture"]["alt"].lower() and "rows" in r["picture"]["alt"]


def test_a_block_that_is_spoiled_is_not_counted_in_its_box(ws):
    cube = scene()
    save_scene(ws.data, gt=False)
    values = {"plugin": "hsi_sr", "sr_patch": 8}
    clean = ui_tasks.parts(ws, {"values": {"data": "data/PaviaU.mat", **values}})
    box = next(b for b in clean["picture"]["boxes"] if b["part"] == "test")
    cube[box["row"] : box["row"] + 8, box["col"] : box["col"] + 8] = np.nan
    io_mat.savemat(ws.data / "s.mat", {"cube": cube})
    r = ui_tasks.parts(ws, {"values": {"data": "data/s.mat", **values}})
    notes = {x["id"]: x["note"] for x in r["picture"]["legend"]}
    assert notes["test"].endswith("what is not striped in the box")
    assert (
        notes["val"].endswith(", the box") and "patches with pixels without data" in notes["unused"]
    )
    n = r["counts"][2]["n"]  # its neighbours go too when the blur reaches the missing pixels
    assert 0 < n < clean["counts"][2]["n"] and notes["test"].startswith(f"{n * 64:,} pixels")


def test_a_clean_scene_says_what_the_stripes_are(ws):
    save_scene(ws.data, gt=False)
    r = ui_tasks.parts(ws, {"values": {"data": "data/PaviaU.mat", "plugin": "hsi_sr", "sr_patch": 8}})  # fmt: skip
    notes = {x["id"]: x["note"] for x in r["picture"]["legend"]}
    assert notes["test"].endswith("the box") and "without data" not in notes["unused"]


def test_a_class_that_has_no_pixels_in_a_part_is_said(ws):
    gt = labels()
    gt[0, 0] = 9  # one pixel: it can only be trained on
    io_mat.savemat(ws.data / "s.mat", {"cube": scene(), "gt": gt})
    r = ui_tasks.parts(ws, {"values": {"data": "data/s.mat", "patch": 5}})
    assert any("class 9" in w and "validation" in w and "test" in w for w in r["class_warnings"])
    assert (
        "true colour" not in r["picture"]["alt"]
    )  # the file does not say which bands are red, green and blue
    assert decode(r["classes"][0]["swatch"]).shape == (14, 14, 3)


def test_the_seed_and_the_number_of_splits_are_said(ws):
    save_scene(ws.data)
    base = {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", "patch": 5}
    say = lambda **o: ui_tasks.parts(ws, {"values": {**base, **o}})["seed"]
    text = say()
    assert "3 splits" in text and "the same test pixels" in text and "--seed 0" in text
    assert "splits" not in say(cv_splits=1)
    assert "other test pixels" in say(split="block")
    assert "--seed 4" in say(seed=4, cv_splits=1)


def test_a_change_that_does_not_touch_the_data_costs_nothing(ws, monkeypatch):
    save_scene(ws.data, gt=False)
    values = {"data": "data/PaviaU.mat", "plugin": "hsi_sr", "budget": "2m", "out": "runs/a"}
    first = ui_tasks.parts(ws, {"values": values})
    monkeypatch.setattr(ui_tasks, "look", lambda *a: pytest.fail("read again"))
    assert (
        ui_tasks.parts(ws, {"values": {**values, "budget": "1h", "out": "runs/b", "zoo": 3}})
        == first
    )
    monkeypatch.undo()
    time.sleep(0.01)
    save_scene(ws.data, gt=False, h=80)
    assert ui_tasks.parts(ws, {"values": values})["picture"]["height"] == 80  # another file
    for k in range(ui_tasks.KEEP + 2):
        ui_tasks._remember((k,), {})
    assert len(ui_tasks._CACHE) == ui_tasks.KEEP


def test_nothing_is_written_and_nothing_outside_is_read(ws, tmp_path):
    save_scene(ws.data)
    values = {
        "data": "data/PaviaU.mat",
        "gt": "data/PaviaU_gt.mat",
        "save_split": "data/x.npz",
        "out": "runs/x",
    }
    ui_tasks.parts(ws, {"values": values})
    assert not (ws.data / "x.npz").exists() and not (ws.ws.root / "runs" / "x").exists()
    np.savez(tmp_path / "s.npz", train=labels(), test=labels())
    for bad in ({"split_file": "../s.npz"}, {"split_file": "data/none.npz"}, {"gt": "../s.npz"},
                {"split_file": "data/PaviaU_gt.mat,../s.npz"}, {"wavelengths": "../s.npz"}):  # fmt: skip
        with pytest.raises(service.ServiceError):
            ui_tasks.parts(
                ws, {"values": {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", **bad}}
            )
    with pytest.raises(service.ServiceError):
        ui_tasks.parts(ws, {"values": {"plugin": "hsi_sr"}})
    with pytest.raises(CliError, match="labels|ground truth"):
        ui_tasks.parts(ws, {"values": {"data": "data/PaviaU.mat"}})
    (ws.ws.root / "mlflow.json").write_text("{}")
    with pytest.raises(service.ServiceError, match="private"):
        ui_tasks.parts(ws, {"values": {"data": "mlflow.json"}})


def test_a_split_of_two_files_and_a_sensor_by_name(ws):
    save_scene(ws.data, b=60)
    gt = labels().astype(int)
    train, test = gt * (np.arange(96)[:, None] < 40), gt * (np.arange(96)[:, None] > 60)
    io_mat.savemat(ws.data / "a.mat", {"train": train})
    io_mat.savemat(ws.data / "b.mat", {"test": test})
    values = {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", "patch": 1}
    r = ui_tasks.parts(ws, {"values": {**values, "split_file": "data/a.mat,data/b.mat"}})
    assert r["counts"][2]["n"] == int((test > 0).sum()) and "file" in r["seed"]
    np.savetxt(ws.data / "nm.txt", np.linspace(430, 900, 60))
    r = ui_tasks.parts(ws, {"values": {"data": "data/PaviaU.mat", "plugin": "hsi_sr", "task": "fusion", "sr_patch": 16,
                                       "msi_response": "ikonos4", "wavelengths": "data/nm.txt"}})  # fmt: skip
    assert "ikonos4" in " ".join(f["text"] for f in r["facts"])


def test_the_true_colour_uses_the_wavelengths_of_the_file(ws):
    cube = RNG(0).random((64, 64, 6)).astype(np.float32)
    nm = np.array([900.0, 660, 800, 550, 700, 450])
    from dlnet import picture

    want = picture.Look.of(cube, nm).draw(cube)
    np.savez(ws.data / "s.npz", cube=cube, wavelengths=nm)
    io_mat.savemat(ws.data / "s.mat", {"cube": cube, "wavelengths": nm})
    for name in ("s.npz", "s.mat"):
        seen = ui_tasks.look(ws, {"data": f"data/{name}", "plugin": "hsi_sr", "sr_patch": 8})
        assert np.array_equal(seen.rgb, want)
    np.savez(
        ws.data / "s.npz", cube=cube, wavelengths=nm[:3]
    )  # not one per band: the default bands
    seen = ui_tasks.look(ws, {"data": "data/s.npz", "plugin": "hsi_sr", "sr_patch": 8})
    assert np.array_equal(seen.rgb, picture.Look.of(cube).draw(cube))


def test_a_scene_that_is_too_large_gives_the_numbers_without_a_picture(ws, monkeypatch):
    save_scene(ws.data)
    io_mat.savemat(ws.data / "both.mat", {"cube": scene(), "gt": labels()})
    sr = {"data": "data/PaviaU.mat", "plugin": "hsi_sr", "scale": 4, "sr_patch": 16}
    pixels = {"data": "data/PaviaU.mat", "gt": "data/PaviaU_gt.mat", "patch": 5}
    full = [ui_tasks.parts(ws, {"values": v}) for v in (sr, pixels)]
    ui_tasks._CACHE.clear()
    monkeypatch.setattr(ui_tasks, "LARGE", 1000)
    for v, want in zip((sr, pixels), full, strict=True):
        r = ui_tasks.parts(ws, {"values": v})
        assert r["picture"] is None and r["maps"] == [] and "too large" in r["too_large"]
        assert r["counts"] == want["counts"] and r["classes"] == want["classes"]
        assert r["seed"] == want["seed"] and r["place"] == want["place"]
    inside = ui_tasks.parts(ws, {"values": {"data": "data/both.mat", "patch": 5}})
    assert inside["counts"] == full[1]["counts"]
    for fusion in ({"task": "fusion", "msi_bands": 4},):
        assert ui_tasks.parts(ws, {"values": {**sr, **fusion}})["counts"][0]["n"] > 0
    with pytest.raises(CliError, match="ground truth|labels"):
        ui_tasks.parts(ws, {"values": {"data": "data/PaviaU.mat"}})
    # no scene: nothing to stand in for it
    np.savez(ws.data / "x.npz", X=RNG(0).random((40, 12, 12, 3)), y=np.arange(40) % 2)
    r = ui_tasks.parts(ws, {"values": {"data": "data/x.npz"}})
    assert "too large" in r["too_large"] and r["counts"] == [] and r["facts"] == []


def test_whole_pictures_give_counts_and_a_few_of_them(ws):
    pictures(ws.data / "photos", 10)
    r = ui_tasks.parts(
        ws, {"values": {"data": "data/photos", "plugin": "image_restoration", "task": "denoising"}}
    )
    assert r["picture"] is None and r["place"] is None and r["too_large"] is None
    assert [t["part"] for t in r["thumbs"]] == ["train", "val", "test"]
    assert all(
        1 <= len(t["items"]) <= ui_tasks.THUMBS and t["items"][0]["alt"] for t in r["thumbs"]
    )
    assert "whole pictures" in r["leakage"].lower()
    titles = [f["title"] for f in r["facts"]]
    assert titles[0] == "The network sees" and "Judged by" in titles
    assert "noise" in r["facts"][0]["text"].lower()


def test_too_few_samples_for_a_verdict_are_said_before_the_run(ws):
    pictures(ws.data / "photos", 6)
    values = {"data": "data/photos", "plugin": "image_restoration", "task": "denoising"}
    r = ui_tasks.parts(ws, {"values": values})
    assert r["few"].startswith("Validation has 1 independent image and test has 1.")
    assert "10" in r["few"] and "Give more data" in r["few"]
    save_scene(ws.data)  # a scene is judged on the tiles of its regions
    r = ui_tasks.parts(
        ws, {"values": {"data": "data/PaviaU.mat", "plugin": "hsi_sr", "sr_patch": 8}}
    )
    assert r["few"] is None
    data = {"y_raw": {"va": range(30), "te": range(12)}, "units": {"va": [0, 1] * 15, "te": range(12)}, "split": {"unit": "tile"}}  # fmt: skip
    seen = ui_tasks.Seen(None, None, data)
    assert ui_tasks._few(seen).startswith("Validation has 2 independent cubes and test has 12.")
    data["units"]["va"] = range(30)
    assert ui_tasks._few(seen) is None
    assert "r.few" in js("new_task.js")


def test_labelled_pictures_and_cubes(ws):
    np.savez(ws.data / "x.npz", X=RNG(0).random((40, 12, 12, 3)), y=np.arange(40) % 2)
    r = ui_tasks.parts(ws, {"values": {"data": "data/x.npz"}})
    assert sum(c["n"] for c in r["counts"]) == 40 and len(r["thumbs"]) == 3
    np.savez(ws.data / "many.npz", hr=np.stack([scene(32, 32) + k for k in range(6)]))
    r = ui_tasks.parts(ws, {"values": {"data": "data/many.npz", "sr_patch": 16}})
    assert r["picture"] is None and r["thumbs"] and "Whole cubes" in r["leakage"]


def test_several_scenes_have_the_same_regions(ws):
    np.savez(ws.data / "two.npz", hr=np.stack([scene(), scene() + 5]))
    r = ui_tasks.parts(ws, {"values": {"data": "data/two.npz", "sr_patch": 16}})
    assert "first of 2 scenes" in r["picture"]["alt"]


def test_tables_and_series_say_the_rule_in_words(ws):
    csv = ws.data / "sales.csv"
    table(80).to_csv(csv, index=False)
    r = ui_tasks.parts(ws, {"values": {"data": "data/sales.csv", "target": "sales"}})
    assert r["thumbs"] == [] and r["picture"] is None and "at random" in r["leakage"]
    r = ui_tasks.parts(
        ws, {"values": {"data": "data/sales.csv", "target": "sales", "time": "date"}}
    )
    assert "older" in r["leakage"] and "order of time" in r["seed"]
    pd.concat([table(600)] * 1).to_csv(csv, index=False)
    r = ui_tasks.parts(ws, {"values": {"data": "data/sales.csv", "target": "sales", "plugin": "forecasting",
                                       "time": "date"}})  # fmt: skip
    assert "earlier" in r["leakage"] and "order of time" in r["seed"]


@pytest.mark.parametrize("name", sorted(samples.SAMPLES))
def test_every_kind_of_data_has_an_answer(ws, name):
    made = samples.make(name, ws.data)
    values = {"data": ws.ws.rel(Path(made.path)), "target": made.target, "plugin": name}
    r = ui_tasks.parts(ws, {"values": values})
    assert [c["n"] > 0 for c in r["counts"]] == [True] * 3
    assert r["leakage"] and r["seed"] and all(f["text"] for f in r["facts"])


def test_one_picture_is_drawn_with_its_parts(ws):
    pictures(ws.data / "one", n=1, side=200)
    values = {"data": "data/one/0.png", "plugin": "image_restoration", "task": "denoising"}
    r = ui_tasks.parts(ws, {"values": values})
    assert (r["picture"]["height"], r["picture"]["width"]) == (200, 200)
    assert not any(x["id"] == "invalid" for x in r["picture"]["legend"])


def test_groups_stay_whole(ws):
    np.savez(
        ws.data / "g.npz",
        X=RNG(0).random((40, 12, 12, 3)),
        y=np.arange(40) % 2,
        patient=np.arange(40) // 4,
    )
    r = ui_tasks.parts(ws, {"values": {"data": "data/g.npz", "group_key": "patient"}})
    assert "patient" in r["leakage"] and "whole" in r["leakage"]


# ------------------------------------------------------------------ over HTTP, and the page


def post(srv, port, path, body):
    return _ui._req(port, "POST", path, body, {"X-DLNet-Token": srv.app.token})


def test_the_endpoints_answer_and_name_what_to_do(ui):
    srv, port = ui
    data = srv.app.ws.root / "data"
    save_scene(data, gt=False)
    st, r = post(srv, port, "/api/task/choices", {"data": "data/PaviaU.mat"})
    assert st == 200 and r["chosen"] is None and len(r["choices"]) == 5
    values = {"data": "data/PaviaU.mat", "plugin": "hsi_sr"}
    st, r = post(srv, port, "/api/task/parts", {"values": values})
    assert st == 200 and r["picture"]["src"].startswith("data:image/png;base64,")
    st, r = post(srv, port, "/api/task/parts", {"values": {**values, "sr_patch": 90}})
    assert st == 400 and r["error_id"] and r["next"]
    st, r = post(srv, port, "/api/task/parts", {"values": {**values, "nonsense": 1}})
    assert st == 400 and r["error_id"] == "E-ARGS-INVALID"


def js(name):
    return (_ui.UI / "js" / "pages" / name).read_text(encoding="utf-8")


def test_the_page_asks_first_and_draws_what_python_decided():
    new, task = js("new.js"), js("new_task.js")
    assert '"/api/task/choices"' in new and '"/api/task/parts"' in new
    assert "params.task" in new  # deep links
    # a link opens a card before its options are in the form: only the second answer knows what contradicts it
    asks = new[new.index("async function askTask") : new.index("function putOptions")]
    assert asks.count("await ask()") == 2 and asks.index("putOptions(false)") < asks.rindex("await ask()")  # fmt: skip
    assert (
        'type: "radio"' in task and '"fieldset"' in task and '"legend"' in task
    )  # keyboard, screen reader
    assert "disabled: !c.possible" in task and "c.why" in task  # the reason stands on the card
    assert "optionForm(" in task  # the choices and helps come from the parser
    assert 'role: "img"' in task and "aria-label" in task
    for word in ("disjoint", "bicubic", "psnr"):  # no second list of options, no score
        assert f'"{word}"' not in task


def test_classes_that_miss_the_same_part_share_one_warning():
    rows = [("a", 5, 0, 0), ("b", 5, 5, 5), ("c", 4, 0, 0), ("d", 0, 2, 2)]
    pixels = [{"class": c, "train": a, "val": v, "test": t} for c, a, v, t in rows]
    assert ui_tasks._missing(pixels) == [
        "classes a, c have no pixels for validation and test: the score says nothing about them",
        "class d has no pixels for training: it cannot be learned",
    ]


def test_home_leads_a_scene_to_the_question():
    home = js("home.js")
    assert 't("task.home_open")' in home and 't("task.home_hint")' in home
    assert '"#/home/new?data=" + encodeURIComponent(st.data)' in home
    texts = json.loads((_ui.UI / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert "home.mat_hint" not in texts and "What do you want to do" in texts["task.home_hint"]
