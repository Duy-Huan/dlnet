"""The paired comparison of two models on the same samples (dlnet/paired.py): the metric of a resample, the
interval against SciPy, the units, the words, and how often it is wrong (fast simulation; the large one is
scripts/verify_paired_verdict.py)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.stats

from dlnet import core, paired

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_paired_verdict as sim

RNG = np.random.default_rng(3)


def _case(kind: str, n: int = 60):
    """(task, targets, predictions of a, predictions of b)."""
    rng = np.random.default_rng(1)
    if kind == "psnr":
        y = rng.random((n, 3, 8, 8), dtype=np.float32)
        return (
            "super_resolution",
            y,
            y + rng.normal(0, 0.05, y.shape),
            y + rng.normal(0, 0.06, y.shape),
        )
    if kind in ("neg_rmse", "neg_mse"):
        y = rng.normal(size=(n, 2))
        task = "reconstruction" if kind == "neg_mse" else "regression"
        return task, y, y + rng.normal(0, 0.5, y.shape), y + rng.normal(0, 0.7, y.shape)
    if kind == "auroc" or kind == "average_precision":
        y = (rng.random(n) < 0.3).astype(int)
        a, b = (np.round(y * k + rng.normal(size=n), 1) for k in (1.5, 0.5))  # rounded: ties
        return "anomaly", y, a, b
    if kind == "f1_macro":
        y = rng.random((n, 4)) < [0.5, 0.3, 0.1, 0.0]
        flip = lambda q: np.where(rng.random(y.shape) < q, ~y, y)
        return "multilabel", y.astype(int), flip(0.1).astype(int), flip(0.3).astype(int)
    if kind == "miou" or kind.endswith("_dense"):
        y = rng.integers(-1, 3, (n, 6, 6))
        flip = lambda q: np.where(rng.random(y.shape) < q, rng.integers(0, 4, y.shape), y)
        return "classification", y, flip(0.2), flip(0.4)
    y = rng.integers(0, 4, n)
    flip = lambda q: np.where(rng.random(n) < q, (y + 1) % 4, y)
    return "classification", y, flip(0.1), flip(0.3)


KINDS = ("psnr", "neg_rmse", "neg_mse", "auroc", "average_precision", "f1_macro", "miou", "accuracy",
         "balanced_accuracy", "accuracy_dense", "balanced_accuracy_dense")  # fmt: skip


def _stats(y, pred, kind, units=None, unit="sample"):
    return {**core.sample_stats(y, pred, kind.removesuffix("_dense")), "units": units, "unit": unit}


@pytest.mark.parametrize("kind", KINDS)
def test_the_statistics_give_the_metric_dlnet_reports(kind):
    task, y, a, b = _case(kind)
    primary = kind.removesuffix("_dense")
    for pred in (a, b):
        want = core.compute_metrics(y, pred, task, primary)["score"]
        assert paired.score(_stats(y, pred, kind)) == pytest.approx(want, abs=1e-6)


def test_a_metric_without_a_paired_form_has_no_statistics():
    assert core.sample_stats(np.zeros(3), np.zeros(3), "fid") is None


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("kind", ["psnr", "neg_rmse", "auroc", "miou", "accuracy", "balanced_accuracy"])  # fmt: skip
def test_the_interval_is_that_of_scipy(kind, clustered):
    """`scipy.stats.bootstrap(paired=True)` draws the units and calls the metric function of DLNet on the
    drawn samples: an independent implementation of the same percentile interval."""
    task, y, a, b = _case(kind, 90)
    code = np.arange(90) // (3 if clustered else 1)
    n_units, members = code.max() + 1, [np.flatnonzero(code == u) for u in range(code.max() + 1)]
    res = paired.compare([(_stats(y, a, kind, code, "u"), _stats(y, b, kind, code, "u"))], resamples=20000)  # fmt: skip

    def diff(idx, _again, axis=-1):
        at = np.concatenate([members[int(i)] for i in idx])
        return (core.compute_metrics(y[at], a[at], task, kind)["score"]
                - core.compute_metrics(y[at], b[at], task, kind)["score"])  # fmt: skip

    ids, level = np.arange(n_units), 1 - 2 * paired.quantiles(n_units)[0]
    want = scipy.stats.bootstrap(
        (ids, ids), diff, paired=True, vectorized=False, n_resamples=1500, method="percentile",
        confidence_level=level, rng=np.random.default_rng(5),
    ).confidence_interval  # fmt: skip
    width = want.high - want.low
    assert res["low"] == pytest.approx(want.low, abs=0.12 * width)
    assert res["high"] == pytest.approx(want.high, abs=0.12 * width)
    assert res["units"] == n_units and res["samples"] == 90


def test_the_level_follows_the_expanded_percentile_interval():
    """Hesterberg (2015), table 5 of the long version: for n = 10 the 2.5 % quantile becomes 0.0085...:
    computed here from the formula with the t and normal tables of SciPy."""
    low, high = paired.quantiles(10)
    t = scipy.stats.t(9).ppf(0.025)
    assert low == pytest.approx(scipy.stats.norm.cdf(t * (10 / 9) ** 0.5)) and high == 1 - low
    assert low < 0.01 and paired.quantiles(10**6)[0] == pytest.approx(0.025, abs=1e-5)


def test_drawing_patterns_is_drawing_samples(monkeypatch):
    """Samples on which every model did the same are drawn as one multinomial count: same interval."""
    _, y, a, b = _case("balanced_accuracy", 400)
    pair = [(_stats(y, a, "balanced_accuracy"), _stats(y, b, "balanced_accuracy"))]
    fast = paired.compare(pair, resamples=20000)
    monkeypatch.setattr(paired, "_patterns", lambda *a: None)
    slow = paired.compare(pair, resamples=20000)
    assert fast["diff"] == slow["diff"]
    for k in ("low", "high"):
        assert fast[k] == pytest.approx(slow[k], abs=0.05 * (slow["high"] - slow["low"]))


def test_splits_that_share_samples_do_not_make_more_of_them():
    _, y, a, b = _case("psnr", 30)
    for units in (None, np.arange(30) + 7):  # without ids the same targets are the same samples
        one = (_stats(y, a, "psnr", units), _stats(y, b, "psnr", units))
        once, thrice = paired.compare([one]), paired.compare([one] * 3)
        assert thrice["units"] == 30
        assert (thrice["low"], thrice["high"]) == pytest.approx((once["low"], once["high"]))
    other = (_stats(y[::-1], a[::-1], "psnr"), _stats(y[::-1], b[::-1], "psnr"))
    assert paired.compare([(_stats(y, a, "psnr"), _stats(y, b, "psnr")), other])["units"] == 60


def test_several_seeds_give_the_difference_of_the_mean_scores_and_counts_of_one_run():
    task, y, a, b = _case("neg_rmse", 50)
    runs = [a + d for d in (0.0, 0.1, -0.2)]
    pairs = [(_stats(y, r, "neg_rmse"), _stats(y, b, "neg_rmse")) for r in runs]
    res = paired.compare(pairs)
    of = lambda p: core.compute_metrics(y, p, task, "neg_rmse")["score"]
    assert res["diff"] == pytest.approx(np.mean([of(r) for r in runs]) - of(b))
    better = [(((r - y) ** 2).mean(1) < ((b - y) ** 2).mean(1)).sum() for r in runs]
    assert res["better_on"] == round(np.mean(better))
    assert res["better_on"] + res["worse_on"] + res["equal_on"] == res["samples"] == 50


def test_samples_are_better_by_fewer_wrong_labels_or_more_right_pixels():
    for kind in ("f1_macro", "miou"):
        _, y, a, b = _case(kind, 50)
        res = paired.compare([(_stats(y, a, kind), _stats(y, b, kind))])
        wrong = [((y >= 0) & (y != p)).reshape(50, -1).sum(1) for p in (a, b)]
        assert res["better_on"] == (wrong[0] < wrong[1]).sum()


def test_the_same_numbers_give_the_same_words_and_equal_models_no_difference():
    _, y, a, b = _case("psnr")
    pair = [(_stats(y, a, "psnr"), _stats(y, b, "psnr"))]
    assert paired.compare(pair) == paired.compare(pair)
    same = paired.compare([(pair[0][0], _stats(y, a, "psnr"))])
    assert (same["diff"], same["low"], same["high"]) == (0.0, 0.0, 0.0)
    assert same["equal_on"] == 60 and paired.side(same) == "unclear"


def test_what_cannot_be_paired_has_no_comparison():
    _, y, a, b = _case("psnr")
    sa, sb = _stats(y, a, "psnr"), _stats(y, b, "psnr")
    assert paired.compare([]) is None and paired.compare([(sa, None)]) is None
    assert paired.compare([(sa, _stats(y[:9], b[:9], "psnr"))]) is None
    assert paired.compare([(sa, _stats(y + 1, b, "psnr"))]) is None  # other targets
    assert paired.compare([(sa, {**sb, "kind": "neg_mse"})]) is None
    assert paired.side(None) == "no record" and paired.tidy(None) is None
    assert "no per-sample record" in paired.words(None)


def test_few_units_are_not_reliable_and_one_unit_has_no_interval():
    _, y, a, b = _case("psnr", 40)
    for n_units, low in ((1, None), (9, float), (10, float)):
        code = np.arange(40) % n_units
        res = paired.compare([(_stats(y, a, "psnr", code, "cube"), _stats(y, b, "psnr", code, "cube"))])  # fmt: skip
        assert res["units"] == n_units and res["reliable"] is (n_units == 10)
        assert (res["low"] is None) is (low is None)
        assert paired.side(res) == ("better" if n_units == 10 else "too few units")
        if n_units < 10:
            cubes = "1 independent cube" if n_units == 1 else "9 independent cubes"
            assert f"not reliable: only {cubes}, at least 10" in paired.words(res)
    assert "in 10 independent cubes" in paired.words(res)


def test_a_draw_without_an_anomaly_is_left_out():
    y = np.r_[1, np.zeros(39, dtype=int)]
    score = y + RNG.normal(size=40)
    res = paired.compare([(_stats(y, score, "auroc"), _stats(y, -score, "auroc"))])
    assert res["low"] is not None and res["better_on"] is None  # 64 % of the draws have the anomaly
    none = _stats(np.zeros(40, dtype=int), score, "auroc")
    gone = paired.compare([(none, none)])
    assert gone["low"] is None and paired.side(gone) == "too few units"


@pytest.mark.parametrize("margin", [0.5, -0.5])
@pytest.mark.parametrize("low,high", [(0.2, 0.9), (-0.9, -0.2), (-0.1, 0.6), (-0.6, 0.1)])
@pytest.mark.parametrize("spread", [0.1, 0.7])
def test_the_noise_of_a_margin_says_both_conditions(margin, low, high, spread):
    n = paired.noise(margin, spread, {"low": low, "high": high})
    assert (margin > n) == (margin > spread and low > 0)
    assert (-margin > n) == (-margin > spread and high < 0)


def test_words():
    res = {"diff": 0.46, "low": 0.4, "high": 0.52, "level": 0.95, "units": 38, "unit": "sample", "samples": 38,
           "better_on": 38, "worse_on": 0, "reliable": True}  # fmt: skip
    assert paired.words(res, 2) == "+0.46 (95 % interval +0.40 to +0.52; better on 38 of 38 samples, worse on 0)"  # fmt: skip
    block = {**res, "units": 12, "unit": "block of 16 x 16 pixels", "better_on": None}
    assert paired.words(block, 1) == "+0.5 (95 % interval +0.4 to +0.5)"
    assert "in 12 independent blocks of 16 x 16 pixels" in paired.on_samples(
        {**block, "better_on": 3}
    )
    window = {**block, "unit": "time block of 4 windows", "better_on": 3}
    assert "12 independent time blocks of 4 windows" in paired.on_samples(window)
    assert paired.verdict_lines({}) == [] and paired.tidy({**res, "low": None})["low"] is None
    v = {
        "paired": {
            "val": {**res, "reference": "bicubic"},
            "test": [{**res, "reference": "nearest"}],
        }
    }
    assert [x.split(":")[0] for x in paired.verdict_lines(v)] == [
        "validation, top1 minus bicubic", "test, top1 minus nearest"]  # fmt: skip


# ------------------------------------------------------------------------- files


def test_the_statistics_survive_their_file(tmp_path):
    _, y, a, b = _case("psnr")
    st = _stats(y, a, "psnr")
    core.save_samples(tmp_path / "s.npz", {"va": st, "te": None})
    back = paired.load(tmp_path / "s.npz")
    assert list(back) == ["va"] and back["va"]["units"] is None and back["va"]["unit"] == "sample"
    other = _stats(y, b, "psnr", np.arange(60) // 2, "cube")
    assert paired.compare([(back["va"], other)]) == paired.compare([(st, other)])
    core.save_samples(tmp_path / "r.npz", {"0.va": other, "1.te": st})
    deep = paired.load(tmp_path / "r.npz", depth=2)
    assert set(deep) == {"0", "1"} and deep["1"]["te"]["units"] is None
    assert not list(tmp_path.glob("*.tmp"))


def test_a_file_that_is_missing_or_broken_is_no_record(tmp_path):
    _, y, a, _ = _case("psnr")
    core.save_samples(tmp_path / "s.npz", {"va": _stats(y, a, "psnr")})
    whole = (tmp_path / "s.npz").read_bytes()
    for name, content in (("text", b"no zip"), ("empty", b""), ("half", whole[: len(whole) // 2])):
        (tmp_path / name).write_bytes(content)
        assert paired.load(tmp_path / name) == {}, name
    assert paired.load(tmp_path / "nothing.npz") == {}


# ------------------------------------------------------------------------- units


def _data(n=6, **kw):
    return {"y_raw": {"va": np.zeros(n), "te": np.zeros(n)}, **kw}


def test_units_come_from_the_data_module_first():
    got = core.sample_units(_data(units={"va": np.arange(6)}, groups={"va": np.zeros(6)}), "va")
    assert got["unit"] == "sample" and len(set(got["units"])) == 6
    for unit, word in (("tile", "cube"), ("pixel", "spatial block"), ("sample", "unit")):
        d = _data(units={"te": [0, 0, 0, 1, 1, 1]}, split={"unit": unit, "test": np.arange(6)})
        assert core.sample_units(d, "te")["unit"] == word


def test_units_of_groups_forecasts_pixels_cubes_and_rows():
    d = _data(groups={"va": list("aabbcc")}, keys={"group_key": "subject"})
    assert core.sample_units(d, "va")["unit"] == "subject"
    got = core.sample_units(_data(kind="forecast", info={"horizon": 2}), "va")
    assert list(got["units"]) == [0, 0, 0, 0, 1, 1] and got["unit"] == "time block of 4 windows"
    rows = np.array([0, 15, 16, 40 * 16, 40 * 16 + 39, 40 * 31])  # a scene 40 pixels wide
    d = _data(split={"unit": "pixel", "val": rows}, info={"cube_shape": [40, 40, 5], "block": 0})
    got = core.sample_units(d, "va")
    assert got["unit"] == "block of 16 x 16 pixels"
    u = got["units"]
    assert u[0] == u[1] and len({u[0], u[2], u[3], u[4]}) == 4 and u[3] == u[5]
    d["info"]["block"] = 24
    assert core.sample_units(d, "va")["unit"] == "block of 24 x 24 pixels"
    d = _data(split={"unit": "cube", "test": np.array([4, 9])})
    assert list(core.sample_units(d, "te")["units"]) == [4, 4, 4, 9, 9, 9]
    d = _data(sample_rows={"unit": "sample", "val": np.arange(6), "test": np.arange(6)})
    assert core.sample_units(d, "va")["clustered"] is False
    assert core.sample_units(_data(), "va")["units"] is None


def test_prepared_images_know_the_rows_of_their_samples(tmp_path):
    from dlnet import cli, plugins

    rng = np.random.default_rng(0)
    np.savez(tmp_path / "d.npz", X=rng.random((60, 1, 8, 8)), y=np.arange(60) % 2)
    argv = ["design", "--data", str(tmp_path / "d.npz"), "--plugin", "image"]
    data = plugins.get_plugin("image").prepare(cli.build_parser().parse_args(argv))
    rows = data["sample_rows"]
    assert rows["unit"] == "image" and not set(rows["val"]) & set(rows["test"])
    assert list(data["y_raw"]["te"]) == list(rows["test"] % 2)
    assert list(core.sample_units(data, "te")["units"]) == list(rows["test"])


def test_rows_are_kept_only_when_they_are_known():
    from dlnet.plugins import _keep_rows

    va, te = np.arange(3), np.arange(3, 6)
    plugin = SimpleNamespace(split_unit="sample (row)")
    for extra, splits, kept in (
        ({}, [(None, va, te)], True),
        ({"units": {"va": va}}, [(None, va, te)], False),
        ({}, [], False),
        ({}, [(None, va, te)] * 2, False),
        ({}, [(None, va, te[:2])], False),
    ):
        data = {"yva": va, "yte": te, **extra}
        _keep_rows(plugin, data, splits)
        assert ("sample_rows" in data) is kept


def test_a_trainer_without_a_prediction_has_no_record():
    assert core.samples_of(SimpleNamespace(), "va") is None
    assert core.samples_of(SimpleNamespace(data={}, last_pred=None), "va") is None
    data = {"y_raw": {"va": np.zeros(3)}, "primary": "fid"}
    assert core.samples_from(data, "va", np.zeros(3)) is None


# ------------------------------------------------------------------------- the metrics of an image


def _img_qi(a, b, win=8):
    """Q of Wang and Bovik (2002) window by window, as their `img_qi.m` writes it."""
    q = []
    for i in range(a.shape[0] - win + 1):
        for j in range(a.shape[1] - win + 1):
            x, y = a[i : i + win, j : j + win].ravel(), b[i : i + win, j : j + win].ravel()
            mx, my = x.mean(), y.mean()
            var, cov = x.var() + y.var(), ((x - mx) * (y - my)).mean()
            light = mx**2 + my**2
            if var < 1e-15:
                q.append(1.0 if light == 0 else 2 * mx * my / light)
            else:
                q.append(4 * cov * mx * my / (var * light))
    return np.mean(q)


def test_uiqi_is_the_index_of_wang_and_bovik():
    rng = np.random.default_rng(0)
    t = rng.random((2, 3, 12, 11))
    p = np.clip(0.8 * t + rng.normal(0.1, 0.1, t.shape), 0, 1)
    t[0, 0], p[0, 0] = 0.3, 0.6  # no variance: the luminance part only
    t[1, 2] = p[1, 2] = 0.0  # black in both
    want = np.mean([[_img_qi(t[i, b], p[i, b]) for b in range(3)] for i in range(2)])
    m = core.sr_metrics(t, p)
    assert m["uiqi"] == pytest.approx(want, abs=1e-9)
    assert core.sr_metrics(t, t)["uiqi"] == pytest.approx(1.0)
    small = rng.random((1, 1, 5, 6))  # smaller than the window
    assert core.sr_metrics(small, 1 - small)["uiqi"] < 0


def test_the_values_of_the_images_are_averaged_next_to_the_pooled_psnr():
    rng = np.random.default_rng(0)
    t = rng.random((3, 2, 16, 16))
    p = t + rng.normal(size=t.shape) * np.array([0.01, 0.05, 0.2])[:, None, None, None]
    m = core.sr_metrics(t, p)
    mse = ((t - p) ** 2).mean((2, 3))
    each = [[10 * np.log10(1 / mse[i, b]) for b in range(2)] for i in range(3)]
    assert m["psnr_image"] == pytest.approx(np.mean(each)) and m["psnr_image"] > m["psnr"] + 3
    ssim = [core.sr_metrics(t[i : i + 1], p[i : i + 1])["ssim"] for i in range(3)]
    assert m["ssim_image"] == m["ssim"] == pytest.approx(np.mean(ssim))
    assert m["score"] == m["psnr"]


# ------------------------------------------------------------------------- how often it is wrong


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("kind", ["psnr", "accuracy", "balanced_accuracy"])
def test_without_a_difference_a_win_is_rare(kind, clustered):
    """The aim is 2.5 %; 300 trials give at most 6.5 % with a true rate of 4 % in 99 % of the cases."""
    for units in (10, 38):
        assert sim.rates(kind, units, 0.0, clustered, 300)["paired"] <= 0.065, units


def test_a_real_difference_is_found_where_the_old_rule_was_blind():
    """The case of PaviaU x4 (BUG-329): 38 images, 0.46 dB."""
    got = sim.rates("psnr", 38, 0.46, False, 60)
    assert got["paired"] >= 0.95 and got["old"] <= 0.05


def test_the_simulation_prints_its_table(capsys):
    assert sim.main(["--trials", "2", "--units", "5", "--jobs", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 7 and "psnr | 5 | no" in out
