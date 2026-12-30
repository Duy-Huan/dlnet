"""Hyperspectral splits for papers (v2.20.0): the disjoint split, N pixels per class, split files."""

import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

import torch
from scipy.io import loadmat, savemat
from scipy.spatial import cKDTree

from dlnet import cli, core, design_run, hsi_data, plugins

SCENES = Path(__file__).resolve().parent.parent / "examples" / "hsi"
FILES = {
    "indian_pines": "Indian_pines_gt.mat",
    "botswana": "Botswana_gt.mat",
    "ksc": "KSC_gt.mat",
    "pavia_university": "PaviaU_gt.mat",
    "salinas": "Salinas_gt.mat",
}


def scene_gt(name):
    arrays = loadmat(SCENES / name / "input" / FILES[name])
    return next(v for k, v in arrays.items() if k[0] != "_").astype(np.int64)


def stripes(h=60, w=60, bands=8, k=3, seed=0):
    """Fields of k classes, 20 rows high and 20 columns wide, and a cube with class spectra."""
    rng = np.random.default_rng(seed)
    gt = 1 + (np.arange(h)[:, None] // 20 + np.arange(w)[None, :] // 20) % k
    base = np.cumsum(rng.normal(size=(k + 1, bands)), axis=1)
    return (base[gt] + rng.normal(scale=0.5, size=(h, w, bands))).astype(np.float32), gt


def parts(gt, **kw):
    """(rows, cols, labels, part) of the pixels that are used."""
    rows, cols, labels, sid, keep, info = hsi_data.make_split(gt, **kw)
    return rows[keep], cols[keep], labels[keep], sid[keep], info


def gap(r, c, a, b):
    """The smallest Chebyshev distance between two sets of pixels (an independent reference)."""
    xy = np.stack([r, c], 1)
    return cKDTree(xy[a]).query(xy[b], p=np.inf)[0].min()


def disjoint(gt, patch, seed=0, frac=hsi_data.DEFAULT_FRAC["block"], **kw):
    return parts(gt, mode="disjoint", seed=seed, frac=frac, patch=patch, block=16, **kw)


def args_of(path, *extra):
    return cli.build_parser().parse_args(["design", "--data", str(path), "--plugin", "hsi", *extra])


def prepare(path, *extra):
    return plugins.get_plugin("hsi").prepare(args_of(path, *extra))


@pytest.fixture
def npz(tmp_path):
    cube, gt = stripes()
    np.savez(tmp_path / "s.npz", cube=cube, gt=gt)
    return tmp_path / "s.npz"


# ------------------------------------------------------------------------------- disjoint


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("patch", [9, 13])
def test_disjoint_on_the_real_scenes_judges_every_class_that_can_be_split(name, patch):
    gt = scene_gt(name)
    r, c, y, s, info = disjoint(gt, patch, frac=hsi_data.DEFAULT_FRAC["disjoint"])
    small = {d["class"] for d in info["small_classes"]}
    for k, cls in enumerate(info["classes"]):
        n = [int(((y == k) & (s == p)).sum()) for p in (0, 1, 2)]
        if cls in small:
            assert n[1:] == [0, 0] and n[0] == (gt == cls).sum()  # keep-train
        else:
            assert min(n) >= hsi_data.MIN_PART, (cls, n)
    limit = {("indian_pines", 9): 4, ("indian_pines", 13): 5, ("ksc", 9): 1, ("ksc", 13): 1}
    assert len(small) <= limit.get((name, patch), 0)
    for a, b in ((0, 2), (0, 1), (1, 2)):  # no two parts share an input pixel
        assert gap(r, c, s == a, s == b) >= patch


def test_disjoint_validation_is_large_enough_to_rank_on_ksc():
    """The block split left 148 validation pixels with a score of 1.0 for every network."""
    _, _, _, s, _ = disjoint(scene_gt("ksc"), 9, frac=hsi_data.DEFAULT_FRAC["disjoint"])
    assert (s == 1).sum() > 400


def test_disjoint_shares_are_near_the_wanted_ones_on_a_large_scene():
    *_, s, _ = disjoint(scene_gt("pavia_university"), 5, frac=(0.2, 0.1, 0.7))
    n = 42776
    assert abs((s == 0).sum() / n - 0.2) < 0.04 and abs((s == 1).sum() / n - 0.1) < 0.04


def test_a_class_that_cannot_be_split_is_named_and_kept_in_train_or_dropped():
    _, gt = stripes()
    gt = np.where(gt == 3, 0, gt)
    gt[45:49, 5:9] = 7  # 16 pixels in 4 x 4: no two of them are 9 apart
    r, c, y, s, info = disjoint(gt, 9)
    (small,) = info["small_classes"]
    assert small["class"] == 7 and small["pixels"] == 16 and "4 x 4" in small["why"]
    assert info["classes"] == [1, 2, 7] and set(s[y == 2]) == {0}
    r, c, y, s, info = disjoint(gt, 9, small="drop")
    assert info["classes"] == [1, 2] and set(y) == {0, 1}
    assert not (gt[r, c] == 7).any() and info["small_classes"][0]["class"] == 7


def test_a_split_with_fewer_than_two_judged_classes_is_refused_with_the_way_out():
    gt = np.zeros((40, 40), dtype=int)
    gt[2:6, 2:6], gt[20:24, 20:24] = 1, 2
    for small in ("keep-train", "drop"):
        with pytest.raises(ValueError, match=r"--patch.*--split pixel"):
            disjoint(gt, 9, small=small)


def test_a_class_blocked_by_its_neighbours_gets_the_first_choice(monkeypatch):
    """A class that could be split alone but not after the others moves to the front of the order."""
    _, gt = stripes()
    real, calls = hsi_data._place_class, []

    def place(r, c, dev_ok, test_ok, *a):
        calls.append(len(r))
        if len(r) == counts[1] and not dev_ok.all():  # blocked whenever it is not the first
            return None
        return real(r, c, dev_ok, test_ok, *a)

    gt[0, :5] = gt[59, :10] = 0  # three different class sizes
    counts = np.sort(np.unique(gt[gt > 0], return_counts=True)[1])
    monkeypatch.setattr(hsi_data, "_place_class", place)
    *_, info = disjoint(gt, 5)
    assert info["small_classes"] == [] and len(calls) > 3
    monkeypatch.setattr(hsi_data, "RESTARTS", 0)  # no second chance: named, with its reason
    *_, info = disjoint(gt, 5)
    assert "neighbour" in info["small_classes"][0]["why"]


def test_fixed_test_keeps_the_test_pixels_and_changes_validation():
    gt = scene_gt("botswana")
    for kw in ({"mode": "disjoint"}, {"mode": "pixel"}, {"mode": "pixel", "per_class": (20, 10)}):
        kw = {"frac": (0.25, 0.15, 0.6), "patch": 5, "block": 16, **kw}
        r0, c0, _, s0, _ = parts(gt, seed=3, **kw)
        used = core.FIXED_TEST_USED
        with core.fixed_test(3):
            r1, c1, _, s1, _ = parts(gt, seed=4, **kw)
        assert core.FIXED_TEST_USED == used + 1
        same = [set(zip(r[s == 2], c[s == 2])) for r, c, s in ((r0, c0, s0), (r1, c1, s1))]
        assert same[0] == same[1]
        val = [set(zip(r[s == 1], c[s == 1])) for r, c, s in ((r0, c0, s0), (r1, c1, s1))]
        assert val[0] != val[1] and not same[0] & val[1]


def test_test_pixels_cannot_change_a_training_input():
    """Every pixel inside a test patch gets another value: training inputs stay as they were."""
    cube, gt = stripes()
    d = hsi_data.build(cube, gt, split="disjoint", patch=5, pca=6)
    rows, cols = np.divmod(d["split"]["test"], gt.shape[1])
    far = cube.copy()
    for r, c in zip(rows, cols, strict=True):
        far[max(r - 2, 0) : r + 3, max(c - 2, 0) : c + 3] = 1e3
    e = hsi_data.build(far, gt, split="disjoint", patch=5, pca=6)
    for part in ("tr", "va"):
        idx = torch.arange(len(d["X" + part]))
        assert torch.equal(d["X" + part][idx], e["X" + part][idx])
    assert np.array_equal(d["preprocess"]["mean"], e["preprocess"]["mean"])
    assert not torch.equal(d["Xte"][torch.arange(5)], e["Xte"][torch.arange(5)])


# ------------------------------------------------------------------------ pixels per class


def test_pixels_per_class_and_the_half_rule_of_small_classes():
    gt = scene_gt("indian_pines")
    _, _, y, s, info = parts(
        gt, mode="pixel", seed=0, frac=None, patch=9, block=16, per_class=(50, 10)
    )
    n = np.stack([np.bincount(y[s == p], minlength=16) for p in (0, 1, 2)], 1)
    total = np.bincount(y, minlength=16)
    oats = info["classes"].index(9)
    assert n[oats].tolist() == [10, 5, 5]  # 20 pixels: half of the class, half of the rest
    assert (n[total >= 100, 0] == 50).all() and (n[total >= 100, 1] == 10).all()
    assert (n.sum(1) == total).all()  # the rest is test


def test_pixels_per_class_with_the_disjoint_split():
    gt = scene_gt("salinas")
    r, c, y, s, info = disjoint(gt, 9, per_class=(60, 20))
    assert (np.bincount(y[s == 0]) == 60).all() and (np.bincount(y[s == 1]) == 20).all()
    assert gap(r, c, s == 0, s == 2) >= 9 and info["small_classes"] == []


def test_a_class_of_one_pixel_goes_to_train():
    gt = np.ones((10, 10), dtype=int)
    gt[0, 0] = 2
    _, _, y, s, _ = parts(gt, mode="pixel", seed=0, frac=None, patch=1, block=8, per_class=(5, 5))
    assert s[y == 1].tolist() == [0]


# ------------------------------------------------------------------------------ overlap, units


def test_overlap_is_measured_for_every_split():
    cube, gt = stripes()
    p = hsi_data.build(cube, gt, split="pixel", patch=9, pca=6)["info"]["overlap"]
    assert p["test"] > 0.9 and p["val"] > 0.9
    for kw in ({"split": "disjoint"}, {"split": "block", "block": 10}, {"split": "pixel"}):
        patch = 1 if kw["split"] == "pixel" else 5
        d = hsi_data.build(cube, gt, patch=patch, pca=6, **kw)
        assert d["info"]["overlap"] == {"val": 0.0, "test": 0.0}


def test_overlap_agrees_with_the_nearest_neighbour_distance():
    rng = np.random.default_rng(0)
    r, c = rng.integers(0, 80, (2, 300))
    a, b = np.arange(300) < 40, np.arange(300) >= 40
    want = cKDTree(np.stack([r, c], 1)[a]).query(np.stack([r, c], 1)[b], p=np.inf)[0] < 7
    assert np.array_equal(hsi_data._close(r[b], c[b], r[a], c[a], 7), want)
    assert not hsi_data._close(r[b], c[b], r[:0], c[:0], 7).any()


@pytest.mark.parametrize("split", ["disjoint", "block", "pixel"])
def test_units_follow_the_order_of_the_samples(split):
    cube, gt = stripes()
    d = hsi_data.build(cube, gt, split=split, patch=5, pca=6, block=10)
    for part, name in (("va", "val"), ("te", "test")):
        u = d["units"][part]
        assert u.dtype == np.int64 and len(u) == len(d["y" + part])
        assert 1 < len(set(u)) < len(u)
        rows, cols = np.divmod(d["split"][name], gt.shape[1])
        for k in set(u):  # a unit is small and, except for whole blocks, of one class
            assert np.ptp(rows[u == k]) < 24 and np.ptp(cols[u == k]) < 24
            assert split == "block" or len(set(d["y" + part].numpy()[u == k])) == 1


# ------------------------------------------------------------------------------ split files


def test_a_saved_split_gives_the_identical_split(npz, tmp_path):
    for i, extra in enumerate((["--patch", "5"], ["--split", "pixel", "--train-per-class", "20"])):
        for ext in ("npz", "mat"):
            f = tmp_path / f"split{i}.{ext}"
            a = prepare(npz, "--pca", "6", *extra, "--save-split", str(f))
            b = prepare(npz, "--pca", "6", "--patch", str(a["patch"]), "--split-file", str(f))
            assert b["split_mode"] == "file"
            for k in ("train", "val", "test"):
                assert np.array_equal(a["split"][k], b["split"][k])
            assert np.array_equal(a["Xnp"]["te"], b["Xnp"]["te"])


def test_the_split_is_saved_once_not_by_every_extra_split(npz, tmp_path):
    f = tmp_path / "split.npz"
    a = args_of(npz, "--patch", "5", "--pca", "6", "--save-split", str(f))
    plugin = plugins.get_plugin("hsi")
    d = plugin.prepare(a)
    before = f.read_bytes()
    folds, optimistic = design_run._build_folds(plugin, a, d, 3)
    assert len(folds) == 3 and optimistic is False and f.read_bytes() == before


def test_save_split_needs_a_format_that_holds_three_maps(npz, tmp_path):
    for name in ("s.npy", "no/such/folder/s.npz"):
        with pytest.raises(SystemExit, match="--save-split"):
            prepare(npz, "--patch", "5", "--save-split", str(tmp_path / name))


def test_save_split_never_overwrites_the_data(npz):
    before = npz.read_bytes()
    with pytest.raises(SystemExit, match="overwritten"):
        prepare(npz, "--patch", "5", "--save-split", str(npz))
    assert npz.read_bytes() == before


def masks(gt, cut=30, gap_rows=8):
    train, test = gt.copy(), gt.copy()
    train[cut:], test[: cut + gap_rows] = 0, 0
    return train, test


def test_a_split_file_with_train_and_test_takes_validation_from_train(tmp_path):
    cube, gt = stripes()
    np.savez(tmp_path / "s.npz", cube=cube, gt=gt)
    train, test = masks(gt)
    savemat(tmp_path / "m.mat", {"TR": train, "TE": test})
    savemat(tmp_path / "tr.mat", {"anything": train})
    np.save(tmp_path / "te.npy", test > 0)  # positions only: the labels come from the ground truth
    one = prepare(tmp_path / "s.npz", "--patch", "5", "--split-file", str(tmp_path / "m.mat"))
    two = prepare(
        tmp_path / "s.npz", "--patch", "5", "--split-file",
        f"{tmp_path / 'tr.mat'},{tmp_path / 'te.npy'}",
    )  # fmt: skip
    assert np.array_equal(one["split"]["val"], two["split"]["val"])
    assert np.array_equal(one["split"]["test"], np.flatnonzero(test))
    assert set(one["split"]["val"]) <= set(np.flatnonzero(train))
    assert one["info"]["overlap"] == {"val": 0.0, "test": 0.0} and not one.get("leaky_split")
    assert "taken from the training pixels" in " ".join(one["warnings"])
    assert set(one["yva"].numpy()) == {0, 1, 2}
    more = prepare(
        tmp_path / "s.npz", "--patch", "5", "--val-per-class", "30", "--split-file",
        str(tmp_path / "m.mat"),
    )  # fmt: skip
    assert np.bincount(more["yva"].numpy()).tolist() == [30, 30, 30]


def test_validation_of_a_file_that_overlaps_already_is_random():
    cube, gt = stripes()
    rng = np.random.default_rng(0)
    pick = rng.random(gt.shape) < 0.2
    m = {"train": np.where(pick, gt, 0), "test": np.where(pick, 0, gt)}
    d = hsi_data.build(cube, gt, split="file", patch=5, pca=6, masks=m)
    assert d["info"]["overlap"]["test"] > 0.5
    n = d["info"]
    assert n["n_train"] + n["n_val"] == pick.sum() and "at random" in n["val_note"]


def test_a_class_whose_validation_would_overlap_stays_in_train():
    cube, gt = stripes()
    train, test = masks(gt)
    train[gt == 3] = 0
    train[2:5, 42:45] = 3  # one small group: nothing of it is 5 away from the rest
    d = hsi_data.build(cube, gt, split="file", patch=5, pca=6, masks={"train": train, "test": test})
    assert set(d["yva"].numpy()) == {0, 1} and (d["ytr"].numpy() == 2).sum() == 9
    assert "3" in d["info"]["val_note"].split("no validation pixels")[0]
    assert d["info"]["overlap"]["val"] == 0


def test_when_no_class_can_give_disjoint_validation_it_is_random():
    cube, gt = stripes()
    train = np.zeros_like(gt)
    for k, (r, c) in enumerate(((2, 2), (2, 25), (2, 45)), 1):
        train[r : r + 4, c : c + 4] = k
        assert (gt[r : r + 4, c : c + 4] == k).all()
    test = masks(gt)[1]
    d = hsi_data.build(cube, gt, split="file", patch=9, pca=6, masks={"train": train, "test": test})
    assert set(d["yva"].numpy()) == {0, 1, 2} and d["info"]["overlap"]["val"] == 1.0
    assert "at random" in d["info"]["val_note"]


def _bad_masks():
    _, gt = stripes()
    train, test = masks(gt)
    wrong = train.copy()
    wrong[0, 0] = 9
    off = gt.copy()
    return {
        "transposed or cut": ({"train": train[:, :50], "test": test}, "shape"),
        "no test": ({"train": train}, "'test'"),
        "no train": ({"test": test, "other": train}, "other"),
        "overlap": ({"train": train, "test": off}, "both"),
        "wrong label": ({"train": wrong, "test": test}, "row 0, column 0"),
        "empty": ({"train": train * 0, "test": test}, "empty"),
        "cube": ({"train": np.zeros((60, 60, 2)), "test": test}, "shape"),
    }


@pytest.mark.parametrize("case", _bad_masks())
def test_a_bad_split_file_is_refused_with_what_to_change(npz, tmp_path, case):
    arrays, words = _bad_masks()[case]
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(SystemExit, match=words) as e:
        prepare(npz, "--patch", "5", "--split-file", str(tmp_path / "bad.npz"))
    assert e.value.error_id == "E-DATA-UNUSABLE"


def test_a_position_on_an_unlabelled_pixel_and_a_missing_file_are_refused(tmp_path):
    cube, gt = stripes()
    train, test = masks(gt)
    np.savez(tmp_path / "s.npz", cube=cube, gt=np.where(np.arange(60) < 5, 0, gt))
    np.savez(tmp_path / "m.npz", train=train > 0, test=test > 0)
    with pytest.raises(SystemExit, match="unlabelled"):
        prepare(tmp_path / "s.npz", "--split-file", str(tmp_path / "m.npz"))
    with pytest.raises(SystemExit, match="not found"):
        prepare(tmp_path / "s.npz", "--split-file", str(tmp_path / "none.npz"))
    np.savez(tmp_path / "many.npz", a=train, b=test)
    with pytest.raises(SystemExit, match="one map"):
        prepare(tmp_path / "s.npz", "--split-file", f"{tmp_path / 'many.npz'},{tmp_path / 'm.npz'}")


def test_scene_without_a_ground_truth_file_says_how_to_make_one(tmp_path):
    cube, gt = stripes()
    np.save(tmp_path / "cube.npy", cube)
    train, test = masks(gt)
    np.savez(tmp_path / "m.npz", train=train, test=test)
    with pytest.raises((SystemExit, ValueError), match=r"numpy\.maximum\(train, test\)"):
        prepare(tmp_path / "cube.npy", "--split-file", str(tmp_path / "m.npz"))


# --------------------------------------------------------------------------- plugin, package


@pytest.mark.parametrize(
    "extra",
    [
        ("--split", "block", "--train-per-class", "5"),
        ("--train-per-class", "5", "--frac", "0.1,0.1"),
        ("--val-per-class", "5"),
        ("--train-per-class", "0"),
        ("--train-per-class", "5", "--val-per-class", "0"),
        ("--split", "pixel", "--split-file", "x.npz"),
        ("--split-file", "x.npz", "--train-per-class", "5"),
        ("--split-file", "x.npz", "--frac", "0.1,0.1"),
    ],
)
def test_options_that_contradict_each_other_are_refused(npz, extra):
    with pytest.raises(SystemExit) as e:
        prepare(npz, *extra)
    assert e.value.error_id == "E-OPTION-VALUE" and "--" in str(e.value)


def test_defaults_of_the_plugin(npz):
    plugin = plugins.get_plugin("hsi")
    assert plugin.split_mode(args_of(npz)) == "disjoint"
    assert plugin.split_mode(args_of(npz, "--patch", "1")) == "pixel"
    assert plugin.default_cv_splits(args_of(npz)) == 3
    assert plugin.default_cv_splits(args_of(npz, "--split-file", "x.npz")) == 1


def test_the_leak_warning_rests_on_the_measured_overlap(npz, tmp_path):
    d = prepare(npz, "--split", "pixel", "--patch", "5")
    said = " ".join(d["warnings"])
    assert d["leaky_split"] is True and f"{d['info']['overlap']['test']:.1%}" in said
    assert "--split disjoint" in said
    f = tmp_path / "split.npz"
    prepare(npz, "--patch", "1", "--split", "pixel", "--save-split", str(f))
    same = prepare(npz, "--patch", "5", "--split-file", str(f))  # leaks with a larger patch only
    assert same["leaky_split"] is True
    assert not prepare(npz, "--patch", "1", "--split-file", str(f)).get("leaky_split")


def test_the_block_warning_says_that_several_splits_give_no_win(npz):
    said = " ".join(prepare(npz, "--split", "block", "--patch", "5")["warnings"])
    assert "--cv-splits 1" in said and "--split disjoint" in said


def test_profile_and_leaderboard_show_the_pixels_per_class(npz):
    plugin = plugins.get_plugin("hsi")
    d = prepare(npz, "--patch", "5")
    prof = json.loads(json.dumps(plugin.profile(d)))
    rows = prof["class_pixels"]
    assert [r["class"] for r in rows] == [1, 2, 3]
    assert sum(r["test"] for r in rows) == len(d["yte"])
    assert all(r["train"] + r["val"] + r["test"] + r["left_out"] == 1200 for r in rows)
    assert prof["test_patches_sharing_training_pixels"] == 0.0
    text = "\n".join(d["split_md"])
    assert "| class | train | validation | test | left out |" in text
    assert f"| 1 | {rows[0]['train']} | {rows[0]['val']} | {rows[0]['test']} |" in text


def test_small_classes_are_a_warning_of_the_design(tmp_path):
    cube, gt = stripes()
    gt[:, :] = np.where(gt == 3, 0, gt)
    gt[45:49, 5:9] = 7
    np.savez(tmp_path / "s.npz", cube=cube, gt=gt)
    kept = prepare(tmp_path / "s.npz", "--patch", "9")
    assert "class 7" in " ".join(kept["warnings"]) and "--small-classes" in " ".join(
        kept["warnings"]
    )
    out = prepare(tmp_path / "s.npz", "--patch", "9", "--small-classes", "drop")
    assert out["out_dim"] == 2 and "left out" in " ".join(out["warnings"])


@pytest.mark.parametrize(
    "extra",
    [
        ("--patch", "5"),
        ("--patch", "5", "--train-per-class", "30", "--val-per-class", "20"),
        ("--patch", "9", "--small-classes", "drop"),
        ("--patch", "5", "--split-file"),
        ("--split", "pixel", "--patch", "3", "--train-per-class", "30"),
        ("--split", "block", "--patch", "5"),
    ],
)
def test_a_package_rebuilds_the_split_from_its_config(tmp_path, extra):
    cube, gt = stripes()
    gt[:, :] = np.where(gt == 3, 0, gt)
    gt[45:49, 5:9] = 7
    np.savez(tmp_path / "s.npz", cube=cube, gt=gt)
    if extra[-1] == "--split-file":
        train, test = masks(gt)
        np.savez(tmp_path / "m.npz", train=train, test=test)
        extra = (*extra, str(tmp_path / "m.npz"))
    plugin = plugins.get_plugin("hsi")
    d = prepare(tmp_path / "s.npz", "--seed", "2", *extra)
    cfg = json.loads(json.dumps({"split_seed": 2, "data": plugin.data_config(d)}))
    e = hsi_data.rebuild(cube, gt, cfg)
    for k in ("train", "val", "test"):
        assert np.array_equal(d["split"][k], e["split"][k])
    assert d["classes"] == e["classes"] and np.array_equal(d["Xnp"]["te"], e["Xnp"]["te"])
    if d["split_mode"] == "file":  # a cube of another size: a message, not an index error
        with pytest.raises(ValueError, match="60 x 60"):
            hsi_data.rebuild(cube[:50], gt[:50], cfg)


def test_config_of_an_older_version_gives_the_old_split():
    """The numbers are those of 2.19.2 (hsi_data.build with the same arguments)."""
    cube, gt = stripes()
    for name, frac in (("pixel", [0.1, 0.1, 0.8]), ("block", [0.25, 0.1, 0.65])):
        data = {"split": name, "frac": frac, "patch": 5, "pca": 6, "block": 10}
        d = hsi_data.rebuild(cube, gt, {"split_seed": 1, "data": data})
        got = [int(d["split"][k].sum()) for k in ("train", "val", "test")]
        assert got == OLD[name]


OLD = {"pixel": [691601, 655717, 5130882], "block": [458812, 468494, 3977182]}


def test_leaderboard_of_a_design_shows_the_table(npz, tmp_path):
    out = tmp_path / "run"
    with contextlib.redirect_stdout(io.StringIO()):
        rc = cli.main(["design", "--data", str(npz), "--plugin", "hsi", "--patch", "5", "--pca", "6",
                       "--budget", "20ep", "--topk", "1", "--zoo", "1", "--per-family", "1", "--evolve", "0",
                       "--no-proxies", "--threads", "2", "--out", str(out)])  # fmt: skip
    assert rc == 0
    assert (
        "| class | train | validation | test | left out |" in (out / "leaderboard.md").read_text()
    )
    board = json.loads((out / "leaderboard.json").read_text())
    assert board["verdict"]["test_optimistic"] is False and not board["verdict"]["leaky_split"]
    assert "class_pixels" in json.loads((out / "profile.json").read_text())


def test_a_class_without_a_choice_for_this_seed_gets_the_one_of_the_first_split(monkeypatch):
    """`_place` proves that the first seed has a choice for every class; another seed may have none."""
    _, gt = stripes()
    real = hsi_data._assign
    want = disjoint(gt, 5, seed=0)

    def assign(*a):
        part, left, lost = real(*a)
        return part, left, [0] if a[-1] == 7 else lost

    monkeypatch.setattr(hsi_data, "_assign", assign)
    with core.fixed_test(0):
        got = disjoint(gt, 5, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(want[:4], got[:4], strict=True))


def test_a_class_without_room_for_both_parts_counts_as_blocked(monkeypatch):
    """The groups fit, but no choice of validation groups leaves pixels in both parts of a class."""
    _, gt = stripes()
    real, calls = hsi_data._assign, []

    def assign(*a):
        calls.append(a[3])
        part, left, lost = real(*a)
        return part, left, [a[3][-1]] if len(calls) == 1 else lost

    monkeypatch.setattr(hsi_data, "_assign", assign)
    *_, info = disjoint(gt, 5)
    assert info["small_classes"] == [] and calls[1][0] == calls[0][-1]  # moved to the front


def test_unknown_split_mode_is_refused():
    with pytest.raises(ValueError, match="'disjoint'"):
        parts(stripes()[1], mode="nope", seed=0, frac=(0.1, 0.1), patch=5, block=16)


def test_a_block_split_of_the_scene_can_miss_a_class_and_the_hint_names_the_other_split():
    from dlnet import leakage

    lacks = {
        "task": "classification", "split_mode": "disjoint",
        "ytr": np.array([0, 1]), "yva": np.array([0, 1]), "yte": np.array([0, 0]),
    }  # fmt: skip
    assert "a smaller --patch" in leakage.check(lacks)["warnings"][-1]


def test_the_replay_of_a_run_names_the_split_file_without_its_folder(npz):
    from dlnet import pack

    a = args_of(npz, "--split-file", "/home/me/secret/parts.npz", "--save-split", "/home/me/x.npz")
    values = design_run.replay_of(a)
    assert values["split_file"] == "parts.npz" and "save_split" not in values
    board = {"budget": {"mode": "work", "budget": "20ep"}, "top_k": []}
    doc = pack._replay(board, values)
    assert doc["replayable"] is False and "a split file was used" in " ".join(doc["reasons"])
    assert pack._replay(board, {**values, "split_file": None})["replayable"] is True


def test_the_notebook_rebuilds_the_split_of_new_and_of_old_packages(npz):
    from types import SimpleNamespace

    from dlnet.notebook import baselines

    d = prepare(npz, "--patch", "5", "--train-per-class", "30")
    cfg = {"split_seed": 0, "data": plugins.get_plugin("hsi").data_config(d)}
    old = {k: v for k, v in cfg["data"].items() if k not in ("per_class", "small")}
    old = {
        "split_seed": 0,
        "data": {**old, "split": "block", "frac": [0.25, 0.1, 0.65], "block": 10},
    }
    before = SimpleNamespace(load=hsi_data.load, build=hsi_data.build)  # no `rebuild` before 2.20.0
    want = hsi_data.rebuild(*hsi_data.load(str(npz)), old)
    for module, config, split in ((hsi_data, cfg, d["split"]), (before, old, want["split"])):
        scope = {
            "use": lambda _, m=module, c=config: SimpleNamespace(hsi_data=m, cfg=c),
            "BASELINES": ["top1"],
            "np": np,
        }
        cell = baselines.DATA["hsi"].format(data=str(npz), gt=None, cube_key=None, gt_key=None)
        exec(cell, scope)  # noqa: S102 - the text of a notebook cell
        for k in ("train", "val", "test"):
            assert np.array_equal(scope["data"]["split"][k], split[k])


def test_the_ranks_of_the_profile_need_one_decomposition_per_mode(monkeypatch):
    """KSC spent 11 of its 16 seconds per split on the same three decompositions, four times over."""
    cube = np.random.default_rng(0).normal(size=(12, 10, 6)).astype(np.float32)
    want = [hsi_data.multilinear_rank(cube, energy=e) for e in (0.9, 0.95, 0.99)]
    calls, real = [], np.linalg.eigvalsh
    monkeypatch.setattr(np.linalg, "eigvalsh", lambda m: calls.append(m.shape) or real(m))
    assert hsi_data.multilinear_ranks(cube, (0.9, 0.95, 0.99)) == want
    assert calls == [(12, 12), (10, 10), (6, 6)]
