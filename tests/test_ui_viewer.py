"""The viewer of the dashboard: its endpoints, which pictures a training keeps, and the page around it."""

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_view_draw import cls_folder, sr_folder
from test_view_keep import scene

from dlnet import benchmark, cli, service, trials, ui_routes, ui_view, view, view_draw

UI = Path(ui_view.__file__).parent / "ui"


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("ws")
    for name in ("sr", "cls", "old", "table"):
        (root / "runs" / name).mkdir(parents=True)
    sr_folder(root / "runs/sr")
    cls_folder(root / "runs/cls")
    for name, plugin in (("old", "hsi_sr"), ("table", "tabular")):
        (root / "runs" / name / "top1_x").mkdir()
        (root / "runs" / name / "top1_x" / "config.yaml").write_text(json.dumps({"plugin": plugin}))
    (root / "trials/tr-1").mkdir(parents=True)
    (root / "trials/tr-1/trial.json").write_text(json.dumps({"id": "tr-1", "plugin": "hsi_sr"}))
    return service.Workspace(root)


def ask(ws, route, **q):
    return ui_routes._GET_ROUTES["/api/view" + route](
        SimpleNamespace(ws=ws), {k: str(v) for k, v in q.items()}, {}
    )


def test_the_page_learns_what_there_is_or_why_there_is_nothing(ws):
    assert ask(ws, "", source="run/sr")["state"] == "ok"
    assert ask(ws, "", source="run/cls")["classes"]["totals"][0]["name"] == "OA"
    states = {s: ask(ws, "", source=s)["state"] for s in ("run/old", "run/table", "trial/tr-1")}
    assert states == {"run/old": "run", "run/table": "other", "trial/tr-1": "trial"}


@pytest.mark.parametrize(("source", "error"), [
    ("run/none", "E-NOT-FOUND"), ("run/../sr", "E-ARGS-INVALID"), ("", "E-ARGS-INVALID"),
    ("files/sr", "E-ARGS-INVALID"), ("benchmark/none", "E-NOT-FOUND"),
])  # fmt: skip
def test_a_source_that_is_not_there_is_refused(ws, source, error):
    with pytest.raises(service.ServiceError) as e:
        ask(ws, "", source=source)
    assert e.value.error_id == error


def test_a_benchmark_is_a_source(ws):
    (ws.root / "benchmarks/b").mkdir(parents=True, exist_ok=True)
    (ws.root / "benchmarks/b/state.json").write_text(json.dumps({"plugin": "tabular"}))
    assert ask(ws, "", source="benchmark/b") == {"state": "other", "detail": ""}


def test_pictures_pixel_and_figure_take_the_choices_of_the_page(ws):
    q = {"source": "run/sr", "ids": "top1,ref1", "band": 1, "box": "0,0,20,30"}
    res = ask(ws, "/pictures", **q)
    assert [p["id"] for p in res["panels"]] == ["truth", "top1", "ref1"] and res["box"] == [
        0,
        0,
        20,
        30,
    ]
    assert [r["id"] for r in ask(ws, "/pixel", **q, at="3,4")["rows"]] == ["top1", "ref1"]
    svg = ask(ws, "/figure", **q, at="3,4")
    assert svg["name"] == "run-sr.svg" and svg["svg"].count("<image") == 6
    pdf = ask(ws, "/figure", **q, at="3,4", **{"as": "pdf"})
    page = base64.b64decode(pdf["href"].removeprefix("data:application/pdf;base64,"))
    assert pdf["name"] == "run-sr.pdf" and page.startswith(b"%PDF")
    assert page.count(b"/Subtype /Image") == svg["svg"].count("<image")  # no picture is lost
    width = float(re.search(rb"/MediaBox \[0 0 ([\d.]+)", page)[1])
    assert width / 72 * 2.54 == pytest.approx(17, abs=0.05)
    png = ask(ws, "/figure", **q, **{"as": "png"})
    assert png["name"] == "run-sr.png"
    assert base64.b64decode(png["href"].split(",")[1])[:4] == b"\x89PNG"
    assert [p["id"] for p in ask(ws, "/pictures", source="run/sr", ids="")["panels"]] == ["truth"]


@pytest.mark.parametrize(("q", "word"), [
    ({"box": "1,2,3"}, "box"), ({"band": "x"}, "band"), ({"image": "7"}, "image 7"), ({"at": "1"}, "at"),
])  # fmt: skip
def test_a_choice_that_makes_no_sense_is_named(ws, q, word):
    with pytest.raises(service.ServiceError, match=word) as e:
        ask(ws, "/pixel", source="run/sr", **q)
    assert e.value.error_id == "E-ARGS-INVALID"


def test_the_spectrum_brings_no_style_sheet_into_the_page(ws):
    """Inside the page a rule for `svg` covered every picture, and the icons, with the ground of the plot."""
    res = ask(ws, "/pixel", source="run/sr", at="3,3")
    assert "<polyline" in res["svg"] and "<style" not in res["svg"]
    assert "<style" in view_draw.pixel(ui_view._scene(ws, {"source": "run/sr"}), 3, 3)["svg"]


def test_pictures_that_cannot_be_read_say_what_to_do(ws, tmp_path):
    sr_folder(tmp_path)
    (ws.root / "runs/broken").mkdir(exist_ok=True)
    sr_folder(ws.root / "runs/broken")
    (ws.root / "runs/broken/view/top1.npz").write_bytes(b"no")
    with pytest.raises(service.ServiceError, match="run the design or the training again") as e:
        ask(ws, "/pictures", source="run/broken")
    assert e.value.error_id == "E-NOT-FOUND"


# ------------------------------------------------------------------- which trainings keep what


def test_a_benchmark_keeps_the_pictures_of_seed_0_and_one_truth():
    s = {"id": "b"}
    got = [
        benchmark._pictures_of(s, {"phase": p, "seed": n})
        for p, n in (("eval", 0), ("eval", 1), ("tune", 1000))
    ]
    assert got == [{"shared": "benchmarks/b/view"}, {"mb": 0}, {"mb": 0}]


def test_the_command_of_a_training_gets_its_rule(tmp_path):
    seen = []
    jobs = SimpleNamespace(
        submit=lambda *a, env=None, **k: seen.append(env) or SimpleNamespace(id="j")
    )
    t = trials.Trials(service.Workspace(tmp_path), jobs)
    t._argv = lambda d, rec: []  # type: ignore[method-assign]
    t._save = lambda d, rec: None  # type: ignore[method-assign]
    for rule in (None, {"mb": 0}, {"shared": "benchmarks/b/view"}):
        t._launch(tmp_path, {"id": "x", "backend": "local", "package": "p", "view": rule})
    names = [{k: v for k, v in e.items() if "VIEW" in k} for e in seen]
    assert names == [
        {},
        {"DLNET_VIEW_MB": "0"},
        {"DLNET_VIEW_SHARED": str(t.ws.root / "benchmarks/b/view")},
    ]


@pytest.fixture(scope="module")
def designed(tmp_path_factory):
    root = tmp_path_factory.mktemp("designed")
    (root / "data").mkdir()
    np.save(root / "data/c.npy", scene(160, 64))
    assert cli.main(["design", "--data", str(root / "data/c.npy"), "-o", str(root / "runs/r"), "-b", "20ep", "--plugin", "hsi_sr",
                     "--scale", "4", "--sr-patch", "16", "--rungs", "1", "--zoo", "0", "--per-family", "1", "--topk", "1",
                     "--no-proxies", "--no-builtin-meta", "--view-mb", "0"]) == 0  # fmt: skip
    return root, next((root / "runs/r").glob("top1_*"))


@pytest.mark.parametrize("old", [False, True])
def test_a_training_keeps_its_pictures_also_from_a_package_of_an_older_version(
    designed, tmp_path, old, monkeypatch
):
    """The copy of an old package gets view_keep.py; its own core.py stays what it is, with one call added."""
    import shutil

    from dlnet import manifest

    root, pkg = designed
    name = "old" if old else "new"
    shutil.copytree(pkg, root / "runs/r" / name)
    if old:
        (root / "runs/r" / name / "view_keep.py").unlink()
        core = root / "runs/r" / name / "core.py"
        core.write_text(
            core.read_text()
            .replace("        _keep_view(tr, track)\n", "")
            .replace("view_keep", "gone")
        )
        manifest.seal(root / "runs/r" / name)
    seen = {}
    jobs = SimpleNamespace(submit=lambda kind, argv, env=None, **k: seen.update(argv=argv, env=env) or SimpleNamespace(id="j"),
                           state_of=lambda i: {"status": "queued"})  # fmt: skip
    t = trials.Trials(service.Workspace(root), jobs)
    rec = t.start(f"runs/r/{name}", "data/c.npy", {"epochs": 1, "device": "cpu"})
    subprocess.run(
        seen["argv"],
        env={**os.environ, **seen["env"], "PYTHONPATH": ""},
        check=True,
        capture_output=True,
    )
    doc = view.of_trial(root, {**rec, "plugin": "hsi_sr"})
    assert [p["id"] for p in doc["pictures"]] == ["truth", "net", "input"]
    result = json.loads((root / "trials" / rec["id"] / "result.json").read_text())
    assert doc["pictures"][1]["scores"]["psnr"] == pytest.approx(result["test"]["psnr"])
    core = (root / "trials" / rec["id"] / "package/core.py").read_text()
    assert ("Added by DLNet to this copy" in core) == old


# ------------------------------------------------------------------------------ the page


def _js(name):
    return (UI / "js" / name).read_text(encoding="utf-8")


def test_the_viewer_decides_nothing_and_writes_no_style():
    text = _js("viewer.js")
    assert "export function viewerCard(source" in text
    assert "innerHTML" not in text and "style:" not in text and ".style" not in text
    assert "Math.max(...scores" not in text


def test_the_card_is_on_the_page_of_a_run_and_of_a_training():
    run = _js("pages/run.js")
    assert run.index("pictures.of(") < run.index("kids.push(spaceMap(b)")
    assert 'viewerBox("run/" + name)' in run and 'viewerBox("trial/" + x.id)' in _js("pages/lab.js")
    assert "card = viewerCard(source)" in _js("viewer.js")


def test_the_card_is_on_the_page_of_a_benchmark_and_on_the_page_for_the_paper():
    bench, paper = _js("pages/benchmarks.js"), _js("pages/paper.js")
    assert 'viewerBox("benchmark/" + name)' in bench and "pictures.of(g.status)" in bench
    # of a suite the cell is chosen, and the heading stands above the choice
    assert 'viewerCard("benchmark/" + name, false)' in paper
    assert 'viewerCard("benchmark/" + cells[0].benchmark)' in paper


def test_every_picture_has_a_text_and_every_state_a_sentence():
    text, words = _js("viewer.js"), json.loads((UI / "i18n/en.json").read_text())
    for state in ("run", "trial", "many", "benchmark", "damaged"):
        assert words[f"view.none.{state}"].endswith(".")
    assert (
        all("alt" in m for m in re.findall(r'h\("img", \{([^}]*)', text)) and "aria-label" in text
    )


def test_a_single_training_does_not_speak_of_seed_0():
    """A training has the seed it was given, and no table of results with a mean."""
    js = (UI / "js" / "viewer.js").read_text()
    assert 'source.startsWith("trial/") ? t("view.lead_trial") : t("view.lead")' in js
    assert js.count("notes(source, info)") == 2  # where it is made and where it is used
    texts = json.loads((UI / "i18n" / "en.json").read_text())
    assert "seed" not in texts["view.lead_trial"] and "seed 0" in texts["view.lead"]
