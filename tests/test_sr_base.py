"""`--sr-base`: super-resolution networks that start from iterative back-projection (Irani and Peleg 1991)
instead of bicubic interpolation (dlnet/hsi_sr_ref.py, dlnet/sr_start.py): the module, the head, the source
of a package, the trainer and the two plugins. Commands and packages: tests/test_sr_base_design.py."""

from __future__ import annotations

import copy
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from test_hsi_sr_protocol import _file, args, build, scene

from dlnet import core, hsi_sr_ref, plugins, sr_start, standalone, zoo
from dlnet import hsi_sr_data as D
from dlnet.cli_util import CliError
from dlnet.zoo import cost, families, space

BLURS = [("bicubic", 2), ("bicubic", 3), ("gauss", 2), ("gauss", 3), ("airy", 2), ("motion", 3)]


def base_of(d, steps=8):
    return sr_start.base(d, steps)


def network(d, base=None, family="edsr", **kw):
    cfg = {"family": family, "width": 8, "depth": 1, "dropout": 0.0, "scale": d["scale"], "lr": 1e-3,
           "wd": 0.0, "batch": 8, **kw}  # fmt: skip
    families.complete(cfg, "hsi_sr", d["shape"], d["out_dim"])
    return {**cfg, "base": base} if base else cfg


def reference(d, part, steps):
    pre = d["preprocess"]
    low = lambda x: D.degrade(x, d["scale"], pre["degradation"], pre["blur"])
    *_, x = hsi_sr_ref.back_project(d["X" + part], d["scale"], low, steps)
    return x


def data(mode="gauss", scale=2, **kw):
    return build(scene(96, 72), degradation=mode, scale=scale, patch=8 * scale, **kw)


# ------------------------------------------------------------------------------- the network


@pytest.mark.parametrize(("mode", "scale"), BLURS)
def test_the_untrained_network_is_the_reference(mode, scale):
    d = data(mode, scale)
    net = zoo.build_model(network(d, base_of(d, 5)))
    for part in ("va", "te"):
        with torch.no_grad():
            assert torch.equal(net(d["X" + part]), reference(d, part, 5))
    plain = zoo.build_model(network(d))
    with torch.no_grad():
        assert torch.equal(plain(d["Xte"]), D.upsample(d["Xte"], scale))


def test_the_start_has_no_weights_no_gradient_and_nothing_to_load():
    d = data()
    cfg = network(d)
    torch.manual_seed(0)
    a = zoo.build_model(cfg)
    torch.manual_seed(0)
    b = zoo.build_model({**cfg, "base": base_of(d)})
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))
    start = b.head.base
    x = d["Xte"].clone().requires_grad_()
    assert not start(x).requires_grad and not list(start.parameters())
    assert families.count_params({**cfg, "base": base_of(d)}) == families.count_params(cfg)


def test_the_start_is_float32_under_mixed_precision():
    d = data()
    start = zoo.build_model(network(d, base_of(d))).head.base
    want = start(d["Xte"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = start(d["Xte"])
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert start(d["Xte"].to("meta")).shape == want.shape  # a device without autocast


def test_zero_steps_are_bicubic_interpolation():
    d = data()
    start = hsi_sr_ref.BackProjection(2)
    assert torch.equal(start(d["Xte"]), D.upsample(d["Xte"], 2))


def test_a_start_needs_a_head_that_enlarges():
    d = data()
    with pytest.raises(ValueError, match="super-resolution head"):
        zoo.build_model({**network(d, base_of(d)), "head": "dense"})


def test_the_cost_counts_the_operations_but_not_the_memory_of_the_iterations():
    d = data()
    cfg, dims = network(d), tuple(d["shape"])
    few, many = (cost.estimate(zoo.build_model, {**cfg, "base": base_of(d, n)}, d["in_dim"], d["out_dim"], dims, 8, "map")
                 for n in (1, 50))  # fmt: skip
    assert many["flops"] > few["flops"] and many["results_mb"] == few["results_mb"]


# --------------------------------------------------------------------- the source of a package


@pytest.mark.parametrize("mode", ["bicubic", "gauss", "aniso-gauss"])
def test_model_py_holds_the_start_and_imports_nothing_of_dlnet(mode):
    d = data(mode)
    cfg = network(d, base_of(d, 3))
    text, how = standalone.verified_source(cfg, d["out_dim"])
    assert how == "identical" and "BackProjection(" in text
    assert "hsi_sr" not in text.split('"""', 2)[2] and "from dlnet" not in text
    net = standalone.load(text).build_model().eval()
    with torch.no_grad():
        assert torch.equal(net(d["Xte"]), reference(d, "te", 3))


def test_the_file_with_the_start_alone_works_without_dlnet():
    d = data("moffat")
    mod = standalone.load(standalone.start_source(), "sr_base_alone")
    b = base_of(d, 4)
    start = mod.BackProjection(2, b["steps"], b["degradation"], b["blur"])
    assert torch.equal(start(d["Xte"]), reference(d, "te", 4))
    assert "import dlnet" not in standalone.start_source()


# ------------------------------------------------------------------------------- the trainer


def trained(d, base, epochs=2, limit=None, monkeypatch=None):
    if limit is not None:
        monkeypatch.setattr(core, "START_BYTES", limit)
    cfg = network(d, base)
    torch.manual_seed(0)
    tr = core.make_trainer(cfg, zoo.build_model(cfg), d, device="cpu", amp="off")
    tr.fit(epochs)
    return tr


def test_the_images_of_fixed_tiles_are_made_once(monkeypatch):
    d, calls = data(), []
    real = hsi_sr_ref.back_project
    monkeypatch.setattr(hsi_sr_ref, "back_project", lambda *a: calls.append(len(a[0])) or real(*a))
    tr = trained(d, base_of(d))
    assert sum(calls) == len(d["Xtr"])  # two epochs, every tile once
    first = tr.evaluate("va")
    region = len(d["whole"]["va"].images)  # in one piece: one image per scene, not one per tile
    assert tr.evaluate("va") == first and sum(calls) == len(d["Xtr"]) + region
    trained(d, base_of(d))  # another network of the same design
    assert sum(calls) == len(d["Xtr"]) + region
    trained(d, base_of(d, 3), epochs=1)  # another number of iterations is another image
    assert sum(calls) == 2 * len(d["Xtr"]) + region


def test_keeping_the_images_does_not_change_the_training(monkeypatch):
    """Flipping the image that was kept is the image of the flipped tile, up to rounding."""
    d = data()
    kept = trained(d, base_of(d), epochs=3)
    assert kept.augment
    again = trained(
        copy.copy({k: v for k, v in d.items() if k != "_start_images"}),
        base_of(d),
        3,
        0,
        monkeypatch,
    )
    assert kept.last_train_loss == pytest.approx(again.last_train_loss, rel=1e-4)
    assert kept.evaluate("va")["psnr"] == pytest.approx(again.evaluate("va")["psnr"], abs=1e-3)


def test_too_many_tiles_and_fresh_noise_are_computed_in_every_pass(monkeypatch):
    d = data()
    trained(d, base_of(d), 1, 0, monkeypatch)
    assert not d.get("_start_images")
    monkeypatch.undo()

    class Fresh:  # new noise every time it is read, as restoration_data.FreshNoise
        def __init__(self, x):
            self.x, self.device = x, x.device

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i]

    d["Xtr"] = Fresh(d["Xtr"])
    trained(d, base_of(d), 1)
    assert "tr" not in {k[0] for k in d.get("_start_images", {})}


def test_a_blur_with_a_direction_is_not_flipped():
    """The kernel is known for the tile as it is: that of a mirrored tile is another one."""
    d = data("aniso-gauss")
    assert not trained(d, base_of(d), 1).augment
    assert trained(d, None, 1).augment  # as before
    assert trained(data("gauss"), base_of(data("gauss")), 1).augment


def test_the_probe_of_an_epoch_uses_the_kept_images(monkeypatch):
    d = data()
    cfg = network(d, base_of(d))
    tr = core.make_trainer(cfg, zoo.build_model(cfg), d, device="cpu", amp="off")
    assert tr.probe_epoch_seconds() > 0
    monkeypatch.setattr(hsi_sr_ref, "back_project", lambda *a: pytest.fail("computed again"))
    tr.fit(1)


# --------------------------------------------------------------------------------- hsi_sr


def prepare(tmp_path, **kw):
    p = plugins.get_plugin("hsi_sr")
    return p, p.prepare(args(_file(tmp_path), **kw))


@pytest.fixture
def zoo_nets(monkeypatch):
    """Two networks in place of the free grammar, which finds few that keep the size of so small a tile."""

    def population(kind, dims, out_dim, n, seed, max_params, head, train, presets, width):
        spec = {"op": "conv_bn_act", "out": 8}
        return [{"family": f"zoo{i}", "spec": spec, "input": {"kind": kind, "dims": list(dims)}, "head": head,
                 "out_dim": out_dim} for i in range(2)]  # fmt: skip

    monkeypatch.setattr(space, "population", population)


def test_the_default_changes_nothing(tmp_path, zoo_nets):
    p, a = prepare(tmp_path)
    _, b = prepare(tmp_path, sr_base="bicubic")
    pa, pb = p.profile(a), p.profile(b)
    assert pa == pb and "sr_base" not in pa and a["protocol"] == b["protocol"]
    cands = p.generate(pa, 2, 0) + p.generate_zoo(a, pa, 4, 0)
    assert cands == p.generate(pb, 2, 0) + p.generate_zoo(b, pb, 4, 0)
    assert not any("base" in c for c in cands)
    assert p.data_config(a) == p.data_config(b)


def test_back_projection_is_the_start_of_every_network(tmp_path, capsys, zoo_nets):
    p, d = prepare(tmp_path, degrade="gauss", sr_base="back-projection")
    prof = p.profile(d)
    n = prof["sr_base"]["iterations"]
    want = hsi_sr_ref.iterative_back_projection(d, core.sr_metrics)["iterations"]
    assert n == want > 0 and prof["sr_base"]["choice"] == "back-projection"
    cands = p.generate(prof, 2, 0) + p.generate_zoo(d, prof, 4, 0)
    assert len(cands) > 8
    for c in cands:
        assert c["base"] == {"kind": "back-projection", "steps": n, "degradation": "gauss",
                             "blur": d["preprocess"]["blur"]}  # fmt: skip
    line = next(x for x in d["protocol"] if "back-projection" in x)
    assert f"{n} iteration" in line and "validation" in line and line in capsys.readouterr().out
    # the data are those of a design without the option: a benchmark may compare the two
    assert p.data_config(d) == p.data_config(prepare(tmp_path, degrade="gauss")[1])


def test_both_lets_the_search_draw_the_start_like_a_hyperparameter(tmp_path, zoo_nets):
    p, d = prepare(tmp_path, degrade="gauss", sr_base="both")
    prof = p.profile(d)
    drawn = p.generate_zoo(d, prof, 12, 0)
    assert drawn and all("base" in c for c in drawn)
    bare = [{k: v for k, v in c.items() if k != "base"} for c in drawn] * 12
    for cands in (p.generate(prof, 4, 0), p.with_start(bare, prof, 0)):
        starts = [bool(c.get("base")) for c in cands]
        assert any(starts) and not all(starts)
    assert p.generate(prof, 4, 0) == p.generate(prof, 4, 0)
    json.dumps(prof)


def test_networks_of_the_user_and_children_get_a_start_too(tmp_path):
    p, d = prepare(tmp_path, degrade="gauss", sr_base="back-projection")
    prof = p.profile(d)
    parents = p.generate(prof, 1, 0)
    kids = space.offspring(parents, 4, 0, prof["max_params"], p.zoo_train)
    assert kids and all(k["base"] == parents[0]["base"] for k in kids)
    bare = [{k: v for k, v in c.items() if k != "base"} for c in parents]
    assert all(c["base"] for c in p.with_start(bare, prof, 0))
    given = [{**bare[0], "base": None}]
    assert p.with_start(given, prof, 0) == given  # drawn already
    other = plugins.get_plugin("tabular")
    assert other.with_start(bare, prof, 0) == bare


def test_the_iterations_are_chosen_once(tmp_path, monkeypatch):
    calls, real = [], hsi_sr_ref.back_project
    monkeypatch.setattr(hsi_sr_ref, "back_project", lambda *a: calls.append(1) or real(*a))
    p, d = prepare(tmp_path, degrade="gauss", sr_base="both")
    n = len(calls)
    ref = next(r for r in p.reference(d) if r["name"] == "iterative_back_projection")
    assert len(calls) == n == 2  # validation, then the test part
    assert ref["iterations"] == p.profile(d)["sr_base"]["iterations"] and ref["samples"]


@pytest.mark.parametrize(("kw", "match"), [
    ({"task": "fusion"}, "--task super_resolution"),
    ({"diffusion_steps": 4}, "--diffusion-steps"),
])  # fmt: skip
@pytest.mark.parametrize("choice", ["back-projection", "both"])
def test_where_the_start_has_no_meaning_it_is_refused(tmp_path, kw, match, choice):
    with pytest.raises(CliError, match=match) as e:
        prepare(tmp_path, sr_base=choice, **kw)
    assert "--sr-base" in str(e.value) and e.value.error_id == "E-OPTION-VALUE"


def test_noise_gets_one_sentence(tmp_path, capsys):
    _, d = prepare(tmp_path, degrade="gauss", noise_snr=40.0, sr_base="back-projection")
    said = [w for w in d["warnings"] if "amplif" in w]
    assert len(said) == 1 and "--sr-base both" in said[0] and said[0] in capsys.readouterr().out
    for kw in ({"noise_snr": 40.0, "sr_base": "both"}, {"sr_base": "back-projection"}):
        _, d = prepare(tmp_path, degrade="gauss", **kw)
        assert not any("amplif" in w for w in d.get("warnings", []))


def test_no_iteration_helps_means_bicubic(tmp_path, monkeypatch):
    row = {
        "name": "iterative_back_projection",
        "iterations": 0,
        "va": {"score": 1.0},
        "te": {"score": 1.0},
        "seconds": 0.0,
    }
    monkeypatch.setattr(hsi_sr_ref, "iterative_back_projection", lambda *a, **k: dict(row))
    p, d = prepare(tmp_path, sr_base="back-projection", noise_snr=5.0)
    prof = p.profile(d)
    assert prof["sr_base"]["iterations"] == 0
    assert not any(c.get("base") for c in p.generate(prof, 1, 0))
    assert any("0 iterations" in x and "bicubic" in x for x in d["protocol"])
    assert not any("amplif" in w for w in d["warnings"])


# ------------------------------------------------------------------------------ image_restoration


@pytest.fixture
def photos(tmp_path):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:32, 0:32] / 32
    turn = rng.uniform(0, 6.28, (10, 1, 1, 3))
    X = 128 + 90 * np.sin(20 * xx[None, ..., None] + 9 * yy[None, ..., None] + turn)
    np.savez(tmp_path / "p.npz", X=X.round().astype(np.uint8))
    noisy = (X + rng.normal(scale=9, size=X.shape)).clip(0, 255).astype(np.uint8)
    np.savez(tmp_path / "pairs.npz", noisy=noisy, clean=X.round().astype(np.uint8))
    return tmp_path


def restore(path, **kw):
    p = plugins.get_plugin("image_restoration")
    a = {"cube_key": None, "x_key": None, "y_key": None, "group_key": None, "task": "super_resolution",
         "data": str(path), "scale": 2, "sr_patch": 16, "degrade": "gauss", "seed": 0}  # fmt: skip
    return p, p.prepare(types.SimpleNamespace(**{**a, **kw}))


def test_restoration_starts_from_its_own_reference(photos):
    p, d = restore(photos / "p.npz", sr_base="back-projection")
    prof = p.profile(d)
    row = next(r for r in p.reference(d) if r["name"] == "iterative_back_projection")
    n = prof["sr_base"]["iterations"]
    assert n == row["parameter"] > 0
    cands = p.generate(prof, 1, 0) + p.generate_zoo(d, prof, 2, 0)
    assert cands and all(c["base"]["steps"] == n for c in cands)
    net = p.build_model(cands[0], d["in_dim"], d["out_dim"]).eval()
    with torch.no_grad():
        assert torch.equal(net(d["Xte"]), reference(d, "te", n))
        assert net(torch.rand(1, 3, 21, 30)).shape == (1, 3, 42, 60)
    plain = restore(photos / "p.npz")
    assert p.data_config(d) == p.data_config(plain[1]) and "sr_base" not in p.profile(plain[1])


@pytest.mark.parametrize(("file", "kw", "match"), [
    ("p.npz", {"task": "denoising", "degrade": "bicubic"}, "--task super_resolution"),
    ("p.npz", {"task": "deblurring"}, "--task super_resolution"),
    ("pairs.npz", {"task": "auto", "degrade": "bicubic"}, "real pairs"),
])  # fmt: skip
def test_restoration_refuses_what_has_no_known_enlargement(photos, file, kw, match):
    with pytest.raises(CliError, match=match) as e:
        restore(photos / file, sr_base="both", **kw)
    assert "--sr-base" in str(e.value)


# ------------------------------------------------------------------------------- what a reader sees


def test_the_diagram_and_the_words_say_the_start():
    from dlnet import diagram, search

    d = data()
    cfg = network(d, base_of(d, 8))
    assert "back-projection of the input (8 iterations)" in diagram.svg(cfg)
    assert "bicubic upsampling" in diagram.svg(network(d))
    assert sr_start.name(cfg) == "edsr-ibp" and sr_start.name(network(d)) == "edsr"
    assert sr_start.name({**cfg, "base": base_of(d, 0)}) == "edsr-ibp"
    assert search._label(cfg).startswith("edsr-ibp (")
    assert "1 iteration," in sr_start.text(base_of(d, 1)) and "gauss" in sr_start.text(
        base_of(d, 1)
    )
