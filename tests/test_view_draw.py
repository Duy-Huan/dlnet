"""dlnet/view.py (reading) and dlnet/view_draw.py: what the page and the figure of a paper show."""

import base64
import json
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from test_view_keep import build, classes_data, scene

from dlnet import core, picture, view, view_draw, view_keep


def sr_folder(
    run,
    d=None,
    names=("top1_a", "top2_b"),
    refs=("bicubic_interpolation", "nearest_interpolation"),
    mb=25.0,
):
    """A run folder with a view of `d`: network k is the truth plus (k + 1) / 100."""
    d = d or build()
    v = view_keep.of(d, mb)
    y = d["y_raw"]["te"]
    rows = [v.truth()]
    for k, n in enumerate((*names, *refs)):
        kind = "network" if n in names else "reference"
        pred = y + (k + 1) / 100
        key = f"top{k + 1}" if kind == "network" else f"ref{k + 1 - len(names)}"
        rows.append(v.row(key, n, kind, v.keep(pred), core.sr_metrics(y, pred, 4)))
    v.write(run / "view", rows, input="ref1")
    (run / "leaderboard.json").write_text(
        json.dumps(
            {
                "top_k": [{"name": n, "n_runs": 3, "test": {"psnr": 1.0}} for n in names],
                "reference": [],
            }
        )
    )
    return d


def cls_folder(run, runs=3, per_class=True):
    d = classes_data()
    d["class_names"] = {"1": "Trees"}
    v = view_keep.of(d, 25.0)
    y = d["y_raw"]["te"]
    pred = y.copy()
    pred[: len(y) // 4] = 0
    full = core.compute_metrics(y, pred, "classification", "accuracy")
    more = (
        {
            "per_class": view.per_class([core.sample_stats(y, pred, "accuracy")] * 2, 4)[0],
            "per_class_runs": 2,
        }
        if per_class
        else {}
    )
    v.write(
        run / "view",
        [
            v.truth(),
            v.row("top1", "top1_net", "network", v.keep(pred), full, **more),
            v.row(
                "ref1",
                "svm",
                "reference",
                v.keep(y),
                core.compute_metrics(y, y, "classification", "accuracy"),
            ),
        ],
    )
    board = {
        "top_k": [
            {
                "name": "top1_net",
                "n_runs": runs,
                "test_std": 0.01,
                "test": {"accuracy": 0.7, "balanced_accuracy": 0.6, "kappa": 0.5},
            }
        ],
        "reference": [
            {"name": "svm", "test": {"accuracy": 1.0, "balanced_accuracy": 1.0, "kappa": 1.0}}
        ],
    }
    (run / "leaderboard.json").write_text(json.dumps(board))
    return d, pred


@pytest.fixture
def sr(tmp_path):
    d = sr_folder(tmp_path)
    return d, view.of_run(tmp_path), tmp_path


@pytest.fixture
def cls(tmp_path):
    d, pred = cls_folder(tmp_path)
    return d, pred, view.of_run(tmp_path)


def rgb_of(uri):
    """The pixels of one of our own PNG pictures."""
    import struct
    import zlib

    raw = base64.b64decode(uri.split(",")[1])
    w, h = struct.unpack(">II", raw[16:24])
    n = struct.unpack(">I", raw[33:37])[0]
    lines = np.frombuffer(zlib.decompress(raw[41 : 41 + n]), np.uint8).reshape(h, 1 + 3 * w)
    return lines[:, 1:].reshape(h, w, 3)


# ------------------------------------------------------------------------------ reading


def test_a_run_gives_the_truth_the_networks_and_the_references_in_this_order(sr):
    _, doc, _ = sr
    assert [p["id"] for p in doc["pictures"]] == ["truth", "top1", "top2", "ref1", "ref2"]
    about = view_draw.about(doc)
    assert about["state"] == "ok" and [m["id"] for m in about["methods"]] == [
        "top1",
        "top2",
        "ref1",
        "ref2",
    ]
    assert about["shown"] == ["top1", "top2", "ref1", "ref2"] and len(about["images"]) == 1
    assert "path" not in json.dumps(about)


@pytest.mark.parametrize(("break_it", "state"), [
    (lambda f: shutil.rmtree(f), "run"),
    (lambda f: (f / "view.json").unlink(), "run"),
    (lambda f: (f / "view.json").write_text("{"), "damaged"),
    (lambda f: (f / "view.json").write_text("[]"), "damaged"),
    (lambda f: (f / "view.json").write_text('{"format": 1, "kind": "cube", "pictures": []}'), "damaged"),
    (lambda f: (f / "view.json").write_text('{"format": 9, "kind": "cube"}'), "damaged"),
])  # fmt: skip
def test_a_run_without_pictures_or_with_a_damaged_folder_says_so(sr, break_it, state):
    _, _, run = sr
    (run / "top1_a").mkdir()
    (run / "top1_a" / "config.yaml").write_text('{"plugin": "hsi_sr"}')
    break_it(run / "view")
    with pytest.raises(view.NoView) as e:
        view.of_run(run)
    assert e.value.state == state


def test_other_data_has_no_card(tmp_path):
    for text in (None, "{", '{"plugin": "tabular"}'):
        if text:
            (tmp_path / "top1_x").mkdir(exist_ok=True)
            (tmp_path / "top1_x" / "config.yaml").write_text(text)
        with pytest.raises(view.NoView) as e:
            view.of_run(tmp_path)
        assert e.value.state == "other"


def test_a_picture_file_that_is_cut_off_or_of_another_size_is_damaged(sr):
    _, doc, run = sr
    good = (run / "view" / "top1.npz").read_bytes()
    for bad in (good[: len(good) // 2], b"", None):
        (run / "view" / "top1.npz").unlink(missing_ok=True)
        if bad is not None:
            (run / "view" / "top1.npz").write_bytes(bad)
        with pytest.raises(view.NoView, match="top1.npz") as e:
            view_draw.pictures(view_draw.Scene(doc, ["top1"]))
        assert e.value.state == "damaged"
    np.savez(run / "view" / "top1.npz", values=np.zeros((1, 2, 3)))
    with pytest.raises(view.NoView, match="does not fit"):
        view_draw.pictures(view_draw.Scene(doc, ["top1"]))


def test_arrays_stay_in_memory_but_not_all_of_them(sr, monkeypatch):
    _, _, run = sr
    monkeypatch.setattr(view, "OPEN_ARRAYS", 2)
    monkeypatch.setattr(view, "_ARRAYS", type(view._ARRAYS)())
    first = view._arrays(run / "view" / "truth.npz")
    assert view._arrays(run / "view" / "truth.npz") is first
    for n in ("top1", "top2"):
        view._arrays(run / "view" / f"{n}.npz")
    assert len(view._ARRAYS) == 2 and view._arrays(run / "view" / "truth.npz") is not first


def test_a_trial_has_its_own_truth_or_that_of_its_benchmark(sr, tmp_path):
    d, _, _ = sr
    v = view_keep.of(d, 25.0)
    y = d["y_raw"]["te"]
    net = v.row("net", "network", "network", v.keep(y + 0.01), core.sr_metrics(y, y + 0.01, 4))
    v.write(tmp_path / "trials/a/view", [v.truth(), v.input(d), net])
    trial = {"id": "a", "plugin": "hsi_sr", "name": "top1_vdsr"}
    doc = view.of_trial(tmp_path, trial)
    assert [(p["id"], p["name"]) for p in doc["pictures"]] == [
        ("truth", "truth"),
        ("net", "top1_vdsr"),
        ("input", "bicubic_interpolation"),
    ]
    v.write(tmp_path / "benchmarks/b/view", [v.truth(), v.input(d)])
    v.write(tmp_path / "trials/c/view", [net])
    shared = {**trial, "id": "c", "view": {"shared": "benchmarks/b/view"}}
    assert [p["id"] for p in view.of_trial(tmp_path, shared)["pictures"]] == [
        "truth",
        "net",
        "input",
    ]
    shutil.rmtree(tmp_path / "benchmarks")
    for t, state in ((shared, "damaged"), ({**trial, "id": "x"}, "trial"), ({**trial, "id": "x", "view": {"mb": 0}}, "many"),
                     ({**trial, "plugin": "tabular"}, "other")):  # fmt: skip
        with pytest.raises(view.NoView) as e:
            view.of_trial(tmp_path, t)
        assert e.value.state == state


def bench(root, d, **kw):
    v = view_keep.of(d, 25.0)
    y = d["y_raw"]["te"]
    v.write(root / "benchmarks/b/view", [v.truth(), v.input(d)])
    v.write(
        root / "trials/t1/view",
        [v.row("net", "network", "network", v.keep(y + 0.02), core.sr_metrics(y, y + 0.02, 4))],
    )
    state = {"plugin": "hsi_sr", "nets": [
        {"id": "original", "kind": "yours", "name": "net.py:Net"}, {"id": "b1", "kind": "baseline", "name": "top1_a", "source": "runs/r/top1_a"},
        {"id": "r1", "kind": "reference", "name": "nearest_interpolation"}],
        "items": [{"variant": "original", "seed": 1000, "phase": "tune", "trial": "t9"}, {"variant": "original", "seed": 0, "phase": "eval", "trial": "t1"},
                  {"variant": "b1", "seed": 0, "phase": "eval", "trial": None}], **kw}  # fmt: skip
    (root / "benchmarks/b/state.json").write_text(json.dumps(state))


def test_a_benchmark_shows_seed_0_of_every_network_and_the_classical_methods_of_its_run(tmp_path):
    d = build()
    bench(tmp_path, d)
    doc = view.of_benchmark(tmp_path, "b")
    assert [p["id"] for p in doc["pictures"]] == ["truth", "original", "input"]
    assert doc["pictures"][1]["name"] == "net.py:Net"
    assert [x["name"] for x in doc["left_out"]] == ["top1_a"]
    sr_folder(tmp_path / "runs/r", d) if (tmp_path / "runs/r").mkdir(parents=True) is None else None
    ids = [p["id"] for p in view.of_benchmark(tmp_path, "b")["pictures"]]
    assert ids == ["truth", "original", "input", "ref2"]  # bicubic is the input already
    sr_folder(tmp_path / "runs/r", d, mb=0.05)  # another part of the region: not mixed
    assert len(view.of_benchmark(tmp_path, "b")["pictures"]) == 3


def test_a_benchmark_without_pictures_says_so(tmp_path):
    with pytest.raises(view.NoView) as e:
        view.of_benchmark(tmp_path, "none")
    assert e.value.state == "benchmark"
    bench(tmp_path, build(), plugin="tabular")
    with pytest.raises(view.NoView) as e:
        view.of_benchmark(tmp_path, "b")
    assert e.value.state == "other"
    bench(tmp_path, build())
    shutil.rmtree(tmp_path / "benchmarks/b/view")
    with pytest.raises(view.NoView) as e:
        view.of_benchmark(tmp_path, "b")
    assert e.value.state == "benchmark"


# ------------------------------------------------------------------------------ pictures of cubes


def test_the_pictures_share_the_contrast_of_the_truth_and_one_error_scale(sr):
    d, doc, _ = sr
    res = view_draw.pictures(view_draw.Scene(doc))
    hi = d["preprocess"]["hi"]
    assert res["top"] == pytest.approx(0.04 * hi, rel=0.1) and res["top"] >= 0.04 * hi - 0.1
    truth, one = res["panels"][0], res["panels"][1]
    assert "error" not in truth and one["scores"]["psnr"] == pytest.approx(40, abs=0.01)
    full = view_draw.Scene(doc).full(doc["pictures"][0])
    look = picture.Look.of(full)
    assert (rgb_of(truth["src"]) == look.draw(full)).all()
    want = picture.heat(np.full(full.shape[:2], 0.01 * hi), res["top"])
    assert np.abs(rgb_of(one["error"]).astype(int) - want).max() <= 4  # float16
    assert res["bands"] == "bands 3, 2, 2 as red, green, blue"


def test_one_band_is_grey_and_its_error_is_of_this_band(sr):
    d, doc, run = sr
    pred = d["y_raw"]["te"].copy()
    pred[:, 1] += 0.05
    v = view_keep.of(d, 25.0)
    np.savez(run / "view" / "top1.npz", values=v.keep(pred))
    s = view_draw.Scene(doc, ["top1"], band=1)
    rows, top = s.panels()
    assert (np.ptp(rows[0]["rgb"].astype(int), axis=2) == 0).all()
    assert (
        top == pytest.approx(0.05 * d["preprocess"]["hi"], rel=0.05) and s.bands_text() == "band 2"
    )
    assert view_draw.Scene(doc, ["top1"], band=0).panels()[1] == 0.0
    assert (
        view_draw.Scene({**doc, "wavelengths": [450.0, 550, 660, 800]}, band=1).bands_text()
    ) == "band 2 (550 nm)"


def test_the_box_is_the_same_part_of_every_picture_and_stays_inside(sr):
    _, doc, _ = sr
    h, w = doc["images"][0]["height"], doc["images"][0]["width"]
    whole = view_draw.pictures(view_draw.Scene(doc))
    part = view_draw.pictures(view_draw.Scene(doc, box=(8, 4, 10, 12)))
    assert part["box"] == [8, 4, 10, 12]
    assert (rgb_of(part["panels"][0]["src"]) == rgb_of(whole["panels"][0]["src"])[8:18, 4:16]).all()
    assert view_draw.Scene(doc, box=(-5, 9999, 0, 9999)).box == (0, w - 1, 1, 1)
    assert view_draw.Scene(doc, box=(h - 2, 0, 50, 50)).box[2] == 2


def test_an_image_or_a_band_that_is_not_there_is_named(sr):
    _, doc, _ = sr
    for kw, word in (({"image": 1}, "image 1"), ({"band": 4}, "band 4"), ({"band": -1}, "band -1")):
        with pytest.raises(ValueError, match=word):
            view_draw.Scene(doc, **kw)
    with pytest.raises(ValueError, match="row 9999"):
        view_draw.pixel(view_draw.Scene(doc), 9999, 0)


def test_the_pixel_has_the_spectra_and_the_angle_of_every_method(sr):
    d, doc, _ = sr
    s = view_draw.Scene(doc, ["top1", "ref2"])
    res = view_draw.pixel(s, 5, 7)
    hi, lo = d["preprocess"]["hi"], d["preprocess"]["lo"]
    t = s.full(s.truth)[5, 7].astype(float)
    p = t + 0.01
    want = np.degrees(np.arccos(t @ p / np.linalg.norm(t) / np.linalg.norm(p)))
    assert [r["id"] for r in res["rows"]] == ["top1", "ref2"]
    assert res["rows"][0]["angle"] == pytest.approx(want, abs=0.02)
    assert res["rows"][0]["error"] == pytest.approx(0.01 * hi, rel=0.05) and lo == 0
    r, c = doc["images"][0]["row"], doc["images"][0]["col"]
    assert (res["scene_row"], res["scene_col"]) == (r + 5, c + 7) and f"row {r + 5}" in res[
        "caption"
    ]
    root = ET.fromstring(res["svg"])
    lines = root.findall(".//{*}polyline")
    assert len(lines) == 3 and lines[-1].get("stroke") == "currentColor"
    texts = " ".join(e.text or "" for e in root.iter("{http://www.w3.org/2000/svg}text"))
    assert "band" in texts and "nearest_interpolation" in texts
    # the style of a method does not depend on what else is chosen
    alone = ET.fromstring(view_draw.pixel(view_draw.Scene(doc, ["ref2"]), 5, 7)["svg"]).findall(
        ".//{*}polyline"
    )
    assert alone[0].get("stroke") == lines[1].get("stroke")


def test_the_axis_has_the_wavelengths_when_they_are_known(sr):
    _, doc, _ = sr
    for waves, word in (([450.0, 550, 660, 800], "(nm)"), ([0.45, 0.55, 0.66, 0.8], "(um)")):
        assert word in view_draw.pixel(view_draw.Scene({**doc, "wavelengths": waves}), 1, 1)["svg"]


def test_a_place_between_random_tiles_has_no_value(tmp_path):
    sr_folder(tmp_path, build(split="tile"))
    doc = view.of_run(tmp_path)
    s = view_draw.Scene(doc)
    empty = np.argwhere(~np.isfinite(s.full(s.truth)[:, :, 0]))[0]
    res = view_draw.pixel(s, *empty)
    assert res["empty"] and res["rows"] == []
    assert "polyline" not in view_draw.figure(s, tuple(empty))


def test_an_angle_with_a_spectrum_of_zeros_is_not_known():
    assert view_draw._angle(np.zeros(3), np.ones(3)) is None


def test_scales_end_at_a_number_with_two_digits():
    assert [view_draw._round_up(x) for x in (0.0, 0.0123, 341.2, 0.05, float("nan"))] == [
        0.0,
        0.013,
        350.0,
        0.05,
        0.0,
    ]


# ------------------------------------------------------------------------------ maps of classes


def test_a_map_shows_the_classes_and_right_and_wrong(cls):
    d, pred, doc = cls
    s = view_draw.Scene(doc, ["top1"])
    rows, _ = s.panels()
    at = np.divmod(d["split"]["test"], 50)
    y = d["y_raw"]["te"]
    wrong = pred != y
    assert (rows[1]["error"][at[0][wrong], at[1][wrong]] == view_draw.WRONG).all()
    assert (rows[1]["error"][at[0][~wrong], at[1][~wrong]] == view_draw.RIGHT).all()
    assert (rows[0]["rgb"][at[0], at[1]] == [picture.class_colour(k + 1) for k in y]).all()
    assert rows[1]["scores"]["accuracy"] == pytest.approx(np.mean(~wrong))
    k = int(np.flatnonzero(wrong)[0])
    res = view_draw.pixel(s, int(at[0][k]), int(at[1][k]))
    assert res["rows"][0]["right"] is False and res["rows"][0]["class"] == "1 Trees"
    assert view_draw.pixel(s, 0, 0)["empty"]  # row 0 has no label


def test_two_methods_never_have_the_same_name_in_a_figure():
    """`random_forest_spec...` stood under two pictures."""
    assert view_draw._lines("random_forest_spectral_spatial", 21) == [
        "random_forest_",
        "spectral_spatial",
    ]
    assert view_draw._lines("random_forest_spectral", 21) == ["random_forest_", "spectral"]
    assert view_draw._lines("top1", 21) == ["top1"]
    assert view_draw._lines("a" * 25, 10) == ["a" * 10, "a" * 10, "a" * 5]


def test_the_first_pixel_has_something_to_show(cls):
    doc = cls[2]
    truth = (scene := view_draw.Scene(doc)).full(scene.truth)
    r, c = view_draw.start(scene)
    assert truth[r, c] > 0
    far = np.abs(np.argwhere(truth > 0) - (scene.size[0] // 2, scene.size[1] // 2)).sum(1).min()
    assert abs(r - scene.size[0] // 2) + abs(c - scene.size[1] // 2) == far
    empty = np.argwhere(truth == 0)[0]
    part = view_draw.Scene(doc, box=(*empty, 1, 1))
    assert view_draw.start(part) == empty.tolist()  # nothing there: the middle


def test_right_wrong_and_no_test_pixel_differ_without_colour():
    light = [
        float(np.dot((0.2126, 0.7152, 0.0722), c))
        for c in (view_draw.WRONG, view_draw.RIGHT, picture.NOTHING)
    ]
    assert light[0] + 40 < light[1] < light[2] - 40


def test_the_table_of_classes_uses_the_leaderboard_and_says_what_is_of_seed_0(cls, tmp_path):
    d, pred, doc = cls
    table = view_draw.about(doc)["classes"]
    y = d["y_raw"]["te"]
    assert [r["class"] for r in table["rows"]] == [1, 2, 3, 4] and table["rows"][0][
        "name"
    ] == "Trees"
    assert table["rows"][1]["cells"]["top1"]["mean"] == pytest.approx(np.mean(pred[y == 1] == 1))
    assert (
        table["rows"][1]["cells"]["top1"]["std"] == 0.0
        and table["rows"][1]["cells"]["ref1"]["mean"] == 1.0
    )
    assert [t["name"] for t in table["totals"]] == ["OA", "AA", "kappa"]
    assert table["totals"][0]["cells"]["top1"] == {"mean": 0.7, "std": 0.01}
    assert table["totals"][1]["cells"]["top1"] == {"mean": 0.6, "std": None}
    assert table["seed0"] == ["top1"] and table["runs"] == {
        "top1": 3,
        "ref1": 1,
    }  # two of three runs
    (tmp_path / "leaderboard.json").unlink()
    cls_folder(tmp_path, per_class=False)
    (tmp_path / "leaderboard.json").write_text("{")
    table = view_draw.about(view.of_run(tmp_path))["classes"]
    assert table["seed0"] == [] and table["totals"][0]["cells"]["top1"]["mean"] == pytest.approx(
        np.mean(pred == y)
    )


def test_a_class_without_test_pixels_has_no_accuracy():
    assert view_draw._share(np.array([0]), np.array([0]), 1) == {"mean": None, "std": None}
    assert view_draw._class_name({"classes": []}, 3) == "3"


# ------------------------------------------------------------------------------ the figure


def test_the_figure_is_17_cm_wide_and_holds_every_pixel(sr):
    _, doc, _ = sr
    s = view_draw.Scene(doc, ["top1", "ref1"], box=(0, 0, 40, 30))
    svg = view_draw.figure(s, (5, 7))
    root = ET.fromstring(svg)
    assert root.get("width") == "17cm" and "@media" not in svg and "var(" not in svg
    images = root.findall(".//{*}image")
    assert len(images) == 6  # truth, two pictures, two error maps and the scale
    assert rgb_of(images[0].get("href")).shape == (40, 30, 3)
    texts = [e.text or "" for e in root.iter("{http://www.w3.org/2000/svg}text")]
    assert "40.00 dB, " in " ".join(texts) and any("and more" in t for t in texts)
    assert len(root.findall(".//{*}polyline")) == 3 and len(root.findall(".//{*}circle")) == 6
    outside = ET.fromstring(view_draw.figure(s, (50, 7)))
    assert not outside.findall(".//{*}circle")
    assert not ET.fromstring(view_draw.figure(s)).findall(".//{*}polyline")
    assert max(float(e.get("x")) + float(e.get("width")) for e in images) <= view_draw.PAGE


def test_the_figure_of_maps_says_what_right_and_wrong_look_like(cls):
    _, _, doc = cls
    texts = [
        e.text or ""
        for e in ET.fromstring(view_draw.figure(view_draw.Scene(doc), (1, 1))).iter(
            "{http://www.w3.org/2000/svg}text"
        )
    ]
    assert {"right", "wrong", "no test pixel"} <= set(texts) and any(
        t.startswith("OA ") for t in texts
    )
    assert view_draw.numbers({}) == ""


def test_a_narrow_strip_does_not_fill_the_page(tmp_path):
    sr_folder(tmp_path)
    s = view_draw.Scene(view.of_run(tmp_path), ["top1"], box=(0, 0, 64, 4), band=2)
    first = ET.fromstring(view_draw.figure(s)).find(".//{*}image")
    assert float(first.get("height")) == 260
    assert view_draw._short("a" * 20 + "b" * 20, 10) == "aaaa...bbb"


def test_the_sheet_has_the_pictures_and_the_error_maps_in_two_rows(sr):
    _, doc, _ = sr
    raw = view_draw.sheet(view_draw.Scene(doc, ["top1"], box=(0, 0, 40, 30)))
    img = rgb_of("x," + base64.b64encode(raw).decode())
    assert img.shape == (2 * 40 * 6 + 6, 2 * (30 * 6 + 6) - 6, 3)
    assert (img[40 * 6 + 6 :, : 30 * 6] == 255).all()  # the truth has no error map


def test_many_methods_start_with_a_few(tmp_path):
    names = [f"top{i}_x" for i in range(1, 8)]
    sr_folder(tmp_path, names=names, refs=("nearest_interpolation", "bicubic_interpolation"))
    assert view_draw.about(view.of_run(tmp_path))["shown"] == [
        "top1",
        "top2",
        "top3",
        "top4",
        "ref2",
        "top5",
    ]


def test_scenes_of_several_images_have_a_list(tmp_path):
    cubes = np.stack([scene(64, 64, seed=s) for s in range(10)])
    sr_folder(tmp_path, build(cubes, split="cube"))
    doc = view.of_run(tmp_path)
    assert len(view_draw.about(doc)["images"]) == 2
    a, b = (
        rgb_of(view_draw.pictures(view_draw.Scene(doc, image=k))["panels"][0]["src"])
        for k in (0, 1)
    )
    assert (a != b).any()
    doc["pictures"][1]["images"] = []
    assert view_draw.Scene(doc, ["top1"]).panels()[0][1]["scores"] == {}


def test_the_page_gets_maps_without_a_scale(cls):
    _, _, doc = cls
    res = view_draw.pictures(view_draw.Scene(doc, ["top1"]))
    assert "top" not in res and res["panels"][1]["error"].startswith("data:image/png")


def test_a_benchmark_whose_baselines_have_no_run_folder(tmp_path):
    bench(tmp_path, build(), nets=[{"id": "original", "kind": "yours", "name": "n"}])
    assert [p["id"] for p in view.of_benchmark(tmp_path, "b")["pictures"]] == [
        "truth",
        "original",
        "input",
    ]
