"""The same checks for every registered domain plugin (upgrade/v2.8.0.md, "Plugin conformance suite").

A plugin is the data-analysis part of DLNet: `detect`, `prepare`, `profile`, `generate`, `reference`.
Every plugin in `plugins._registry()` must pass these checks; a plugin without a synthetic dataset
in `DATASETS` fails `test_every_registered_plugin_has_a_conformance_dataset`, so a new plugin is
not done until it is added here and passes.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from dlnet import cli, plugins

# ----------------------------------------------------------------------------- tiny datasets
# Every builder takes (tmp_path, leak) and returns (path, extra CLI args). `leak=True` plants an
# exact copy of every independent unit (the unit the plugin must keep in one split); the planted
# leak must not reach validation or test unnoticed.


def _duplicate(a: np.ndarray) -> np.ndarray:
    return np.concatenate([a, a])


def _tabular(tmp, leak):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    if leak:
        X, y = _duplicate(X), _duplicate(y)
    with open(tmp / "t.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*(f"f{i}" for i in range(5)), "y"])
        w.writerows([[*(float(v) for v in row), int(t)] for row, t in zip(X, y, strict=True)])
    return tmp / "t.csv", ["--target", "y"]


def _tabular_multioutput(tmp, leak):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    Y = np.stack([X[:, 0] + X[:, 1], 2 * X[:, 2] - X[:, 3]], 1) + 0.05 * rng.normal(size=(120, 2))
    if leak:
        X, Y = _duplicate(X), _duplicate(Y)
    with open(tmp / "t.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*(f"f{i}" for i in range(5)), "y1", "y2"])
        w.writerows(
            [[*(float(v) for v in r), *(float(v) for v in t)] for r, t in zip(X, Y, strict=True)]
        )
    return tmp / "t.csv", ["--target", "y1,y2"]


def _images_multioutput(tmp, leak):
    X, y = _images()
    Y = np.stack([y.astype(np.float32) * 2.0 + X.mean((1, 2)), X.std((1, 2))], 1).astype(np.float32)
    if leak:
        X, Y = _duplicate(X), _duplicate(Y)
    np.savez(tmp / "i.npz", X=X, y=Y)
    return tmp / "i.npz", []


def _timeseries_multioutput(tmp, leak):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(90, 24, 2)).astype(np.float32)
    Y = np.stack([X[:, :, 0].mean(1), X[:, :, 1].std(1)], 1).astype(np.float32)
    if leak:
        X, Y = _duplicate(X), _duplicate(Y)
    np.savez(tmp / "ts.npz", X=X, y=Y)
    return tmp / "ts.npz", []


def _tabular_multilabel(tmp, leak):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    Y = np.stack([X[:, 0] > 0, X[:, 1] + X[:, 2] > 0, X[:, 3] < 0.2], 1).astype(int)
    if leak:
        X, Y = _duplicate(X), _duplicate(Y)
    with open(tmp / "t.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*(f"f{i}" for i in range(5)), "l1", "l2", "l3"])
        w.writerows(
            [[*(float(v) for v in r), *(int(v) for v in t)] for r, t in zip(X, Y, strict=True)]
        )
    return tmp / "t.csv", ["--target", "l1,l2,l3"]


def _images_multilabel(tmp, leak):
    X, y = _images()
    Y = np.stack([y % 2, X.mean((1, 2)) > 0, X[:, 0, 0] > 0], 1).astype(np.int64)
    if leak:
        X, Y = _duplicate(X), _duplicate(Y)
    np.savez(tmp / "i.npz", X=X, y=Y)
    return tmp / "i.npz", []


def _images_regression(tmp, leak):
    X, _ = _images()
    y = (X.mean((1, 2)) * 3.0 + 0.1 * np.random.default_rng(1).normal(size=len(X))).astype(
        np.float32
    )
    if leak:
        X, y = _duplicate(X), _duplicate(y)
    np.savez(tmp / "i.npz", X=X, y=y)
    return tmp / "i.npz", []


def _anomaly(tmp, leak):
    """Normal images with a gradient plus noise; anomalies carry a bright patch. The planted leak
    repeats every image, so evaluation images are exact copies of training ones."""
    rng = np.random.default_rng(0)
    lab = (rng.random(100) < 0.3).astype(np.int64)
    X = rng.normal(scale=0.3, size=(100, 8, 8)).astype(np.float32) + np.linspace(0, 1, 8)
    X[lab == 1, 2:6, 2:6] += 2.0
    if leak:
        X, lab = _duplicate(X), _duplicate(lab)
    np.savez(tmp / "an.npz", X=X, anomaly=lab)
    return tmp / "an.npz", []


def _text(tmp, leak):
    """Short documents of two word lists; the planted leak is a copy of every document under a new
    document id, which no split by document can keep apart."""
    rng = np.random.default_rng(0)
    doc = np.repeat(np.arange(24), 3)
    y = (doc % 2).astype(int)
    words = [["alpha", "beta", "gamma"], ["delta", "omega", "sigma"]]
    text = np.array([" ".join(rng.choice(words[c], 4)) for c in y], dtype="U40")
    if leak:
        text, y, doc = _duplicate(text), _duplicate(y), np.concatenate([doc, doc + 100])
    np.savez(tmp / "tx.npz", text=text, y=y, document=doc)
    return tmp / "tx.npz", ["--max-len", "24"]


def _pointset(tmp, leak):
    """Point clouds of 12 objects (two spreads); the planted leak is a copy of every object under a
    new object id, which no split by object can keep apart."""
    rng = np.random.default_rng(0)
    obj = np.repeat(np.arange(12), 6)
    y = (obj % 2).astype(int)
    pts = (rng.normal(size=(72, 16, 3)) * np.where(y == 1, 2.0, 1.0)[:, None, None]).astype(
        np.float32
    )
    if leak:
        pts, y, obj = _duplicate(pts), _duplicate(y), np.concatenate([obj, obj + 100])
    np.savez(tmp / "pc.npz", points=pts, y=y, object=obj)
    return tmp / "pc.npz", []


def _video(tmp, leak):
    """Clips of 12 videos (a patch that moves or not); the planted leak is a copy of every video
    under a new video id, which no split by video can keep apart."""
    rng = np.random.default_rng(0)
    vid = np.repeat(np.arange(12), 6)
    y = (vid % 2).astype(int)
    clip = rng.normal(scale=0.4, size=(72, 4, 8, 8)).astype(np.float32)
    for i in np.flatnonzero(y):
        for f in range(4):
            clip[i, f, f : f + 3, 2:5] += 2.0
    if leak:
        clip, y, vid = _duplicate(clip), _duplicate(y), np.concatenate([vid, vid + 100])
    np.savez(tmp / "vd.npz", clip=clip, y=y, video=vid)
    return tmp / "vd.npz", []


def _images(n=90, s=8):
    rng = np.random.default_rng(0)
    X = rng.normal(scale=0.5, size=(n, s, s)).astype(np.float32)
    y = rng.integers(0, 2, n)
    for i in range(n):
        k = rng.integers(1, s - 1)
        if y[i]:
            X[i, k, :] += 2.0
        else:
            X[i, :, k] += 2.0
    return X, y


def _image_classification(tmp, leak):
    X, y = _images()
    if leak:
        X, y = _duplicate(X), _duplicate(y)
    np.savez(tmp / "i.npz", X=X, y=y)
    return tmp / "i.npz", []


def _image_segmentation(tmp, leak):
    X, _ = _images(60)
    y = (X > 1.0).astype(np.int64)
    if leak:
        X, y = _duplicate(X), _duplicate(y)
    np.savez(tmp / "s.npz", X=X, y=y)
    return tmp / "s.npz", []


def _image_reconstruction(tmp, leak):
    X, _ = _images(60)
    if leak:
        X = _duplicate(X)
    np.savez(tmp / "r.npz", X=X)
    return tmp / "r.npz", []


def _timeseries(tmp, leak):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 90)
    t = np.arange(24)[None, :, None]
    freq = np.where(y, 0.9, 0.3)[:, None, None]
    X = np.sin(freq * t + rng.uniform(0, 6.28, (90, 1, 1))) + rng.normal(
        scale=0.3, size=(90, 24, 2)
    )
    X = X.astype(np.float32)
    if leak:
        X, y = _duplicate(X), _duplicate(y)
    np.savez(tmp / "ts.npz", X=X, y=y)
    return tmp / "ts.npz", []


def _audio(tmp, leak):
    """Windows of 6 recordings (two tones); the planted leak is a copy of every recording under a
    new recording id, which no split by recording can keep apart."""
    rng = np.random.default_rng(0)
    rec = np.repeat(np.arange(12), 8)
    y = (rec % 2).astype(int)
    t = np.arange(64)[None, :]
    wave = np.sin(np.where(y, 0.9, 0.3)[:, None] * t + rng.uniform(0, 6.28, (96, 1)))
    wave = (wave + rng.normal(scale=0.3, size=wave.shape)).astype(np.float32)
    if leak:
        wave, y, rec = _duplicate(wave), _duplicate(y), np.concatenate([rec, rec + 100])
    np.savez(tmp / "a.npz", wave=wave, y=y, recording=rec, sr=np.array(8000))
    return tmp / "a.npz", []


def _forecasting(tmp, leak):
    """A noisy seasonal series of 2 channels; the planted leak repeats the whole series, so the
    validation and test windows are exact copies of training windows."""
    rng = np.random.default_rng(0)
    t = np.arange(300)[:, None]
    series = np.sin(0.3 * t + np.array([[0.0, 1.0]])) + 0.1 * rng.normal(size=(300, 2))
    series = series.astype(np.float32)
    if leak:
        series = np.concatenate([series, series])
    np.savez(tmp / "f.npz", series=series)
    return tmp / "f.npz", ["--lookback", "16", "--horizon", "4"]


def _volume(tmp, leak):
    """Small 3D volumes of 12 subjects (two per class pattern); the planted leak is a copy of every
    subject under a new subject id."""
    rng = np.random.default_rng(0)
    subject = np.repeat(np.arange(12), 6)
    y = (subject % 2).astype(int)
    vol = rng.normal(scale=0.5, size=(72, 8, 8, 8)).astype(np.float32)
    for i in np.flatnonzero(y):
        vol[i, 2:6, 2:6, 2:6] += 2.0
    if leak:
        vol, y, subject = _duplicate(vol), _duplicate(y), np.concatenate([subject, subject + 100])
    np.savez(tmp / "v.npz", vol=vol, y=y, subject=subject)
    return tmp / "v.npz", []


def _graph(tmp, leak):
    rng = np.random.default_rng(0)
    g, n = 60, 10
    X = rng.normal(size=(g, n, 2)).astype(np.float32)
    A = np.zeros((g, n, n), dtype=np.float32)
    y = rng.integers(0, 2, g)
    for i in range(g):
        u = np.triu(rng.random((n, n)) < (0.12 if y[i] else 0.25), 1)
        A[i] = (u | u.T).astype(np.float32)
    if leak:
        X, A, y = _duplicate(X), _duplicate(A), _duplicate(y)
    np.savez(tmp / "g.npz", X=X, A=A, y=y)
    return tmp / "g.npz", []


def _recsys(tmp, leak):
    rng = np.random.default_rng(0)
    u, i = rng.integers(0, 30, 600), rng.integers(0, 20, 600)
    ids = np.stack([u, i], 1)
    y = (3 + 0.1 * u - 0.05 * i + 0.1 * rng.normal(size=600)).astype(np.float32)
    if leak:
        ids, y = _duplicate(ids), _duplicate(y)
    np.savez(tmp / "rs.npz", ids=ids, y=y)
    return tmp / "rs.npz", []


def _hsi(tmp, leak):
    rng = np.random.default_rng(0)
    h = w = 32
    gt = np.zeros((h, w), dtype=np.int64)
    gt[: h // 2, : w // 2], gt[: h // 2, w // 2 :] = 1, 2
    gt[h // 2 :, : w // 2], gt[h // 2 :, w // 2 :] = 3, 4
    base = np.cumsum(rng.normal(size=(4, 12)), axis=1)
    cube = (base[gt - 1] + rng.normal(scale=0.8, size=(h, w, 12))).astype(np.float32)
    if leak:  # the right half is a copy of the left half: patches of one side see the other
        cube[:, w // 2 :] = cube[:, : w // 2]
    np.savez(tmp / "cube.npz", cube=cube, gt=gt)
    return tmp / "cube.npz", ["--split", "pixel", "--patch", "5", "--pca", "6"]


def _hsi_sr(tmp, leak):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:32, 0:32] / 32
    pats = np.stack(
        [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
    )
    cubes = []
    for _ in range(6):
        cube = np.einsum("khw,kb->hwb", pats, rng.random((3, 6))) + 0.05 * rng.random((32, 32, 6))
        cubes.append((cube - cube.min()).astype(np.float32))
    hr = np.stack(cubes)
    if leak:
        hr = _duplicate(hr)
    np.savez(tmp / "sr.npz", hr=hr)
    return tmp / "sr.npz", ["--sr-patch", "16"]


def _image_restoration(tmp, leak):
    """Real pairs: photos and their noisy version. The noise of the planted copies is new, so only the
    clean images show that they are copies."""
    X, _ = _images(24, 24)
    clean = np.clip(60 + 40 * X, 0, 255)
    if leak:
        clean = _duplicate(clean)
    noisy = clean + np.random.default_rng(1).normal(scale=15, size=clean.shape)
    np.savez(tmp / "p.npz", noisy=noisy.astype(np.float32), clean=clean.astype(np.float32))
    return tmp / "p.npz", ["--sr-patch", "16"]


def _hsi_sr_fusion(tmp, leak):
    path, extra = _hsi_sr(tmp, leak)
    return path, [*extra, "--task", "fusion", "--msi-bands", "3"]


DATASETS = {
    "tabular": _tabular,
    "image_classification": _image_classification,
    "image_segmentation": _image_segmentation,
    "image_reconstruction": _image_reconstruction,
    "image_restoration": _image_restoration,
    "timeseries": _timeseries,
    "audio": _audio,
    "volume": _volume,
    "forecasting": _forecasting,
    "anomaly": _anomaly,
    "text": _text,
    "pointset": _pointset,
    "video": _video,
    "tabular:multioutput": _tabular_multioutput,
    "tabular:multilabel": _tabular_multilabel,
    "image_classification:regression": _images_regression,
    "image_classification:multilabel": _images_multilabel,
    "image_classification:multioutput": _images_multioutput,
    "timeseries:multioutput": _timeseries_multioutput,
    "graph": _graph,
    "recsys": _recsys,
    "hsi": _hsi,
    "hsi_sr": _hsi_sr,
    "hsi_sr:fusion": _hsi_sr_fusion,
}
NAMES = sorted(plugins._registry())
CASES = sorted(DATASETS)  # "plugin" or "plugin:variant" (a task of an existing plugin)


def _base(case: str) -> str:
    return case.split(":")[0]


TRAIN_EXTRA = {
    "tabular": ["--target", "y"],
    "tabular:multioutput": ["--target", "y1,y2"],
    "tabular:multilabel": ["--target", "l1,l2,l3"],
}  # train.py options the data file cannot carry
NEW_INPUT = {
    "hsi_sr": np.random.default_rng(1).random((16, 16, 6)).astype(np.float32),
    "hsi_sr:fusion": np.random.default_rng(1).random((16, 16, 6)).astype(np.float32),
}  # one LR cube
NEW_MSI = {
    "hsi_sr:fusion": np.random.default_rng(2).random((32, 32, 3)).astype(np.float32)
}  # its high-resolution MSI (scale 2): the second input of a fusion package


def _args(plugin, path, extra, seed=0):
    ns = cli.build_parser().parse_args(
        ["design", "--data", str(path), "--plugin", _base(plugin), "--seed", str(seed), *extra]
    )
    return ns


@pytest.fixture
def dataset(request, tmp_path):
    def make(name, leak=False):
        d = tmp_path / ("leak" if leak else "clean")
        d.mkdir(exist_ok=True)
        return DATASETS[name](d, leak)

    return make


def _prepare(name, dataset, seed=0, leak=False):
    path, extra = dataset(name, leak)
    return plugins.get_plugin(_base(name)), path, extra, _prepare_with(name, path, extra, seed)


def _prepare_with(name, path, extra, seed):
    return plugins.get_plugin(_base(name)).prepare(_args(name, path, extra, seed))


def _arrays(d, prefix=""):
    """Every numpy array of a data dict, flattened, with a stable key."""
    out = {}
    for k in sorted(d, key=str):
        v = d[k]
        if isinstance(v, np.ndarray):
            out[f"{prefix}{k}"] = v
        elif isinstance(v, torch.Tensor):
            out[f"{prefix}{k}"] = v.numpy()
        elif isinstance(v, dict):
            out.update(_arrays(v, f"{prefix}{k}."))
    return out


# ----------------------------------------------------------------------------- the checks


def test_every_registered_plugin_has_a_conformance_dataset():
    assert set(NAMES) == {_base(c) for c in DATASETS}, (
        "add the new plugin's tiny dataset to DATASETS"
    )


@pytest.mark.parametrize("name", CASES)
def test_router_routes_the_plugins_own_file_to_it(name, dataset):
    path, _ = dataset(name)
    scores = {p: plugins.get_plugin(p).detect(str(path)) for p in NAMES}
    others = {p: s for p, s in scores.items() if p != _base(name)}
    assert scores[_base(name)] >= 0.1, scores
    assert scores[_base(name)] > max(others.values()), (
        f"another plugin claims {name}'s file: {scores}"
    )


@pytest.mark.parametrize("name", CASES)
def test_router_ignores_the_files_of_other_plugins(name, dataset):
    plugin = plugins.get_plugin(_base(name))
    for other in CASES:
        if _base(other) == _base(name):
            continue
        path, _ = dataset(other)
        own = plugins.get_plugin(_base(other)).detect(str(path))
        assert plugin.detect(str(path)) < own, f"{name} claims the file of {other}"


@pytest.mark.parametrize("name", CASES)
def test_prepare_is_deterministic_per_seed(name, dataset):
    path, extra = dataset(name)
    a, b = _prepare_with(name, path, extra, 0), _prepare_with(name, path, extra, 0)
    arrays_a, arrays_b = _arrays(a), _arrays(b)
    assert arrays_a, "prepare returned no arrays"
    assert arrays_a.keys() == arrays_b.keys()
    for k, v in arrays_a.items():
        assert np.array_equal(v, arrays_b[k], equal_nan=v.dtype.kind == "f"), k


def _rows(a: np.ndarray) -> set:
    if len(a) == 0:
        return set()
    return {r.tobytes() for r in np.ascontiguousarray(a).reshape(len(a), -1)}


@pytest.mark.parametrize("name", CASES)
def test_a_planted_leak_is_not_passed_by_the_split(name, dataset):
    """Every sample exists twice. Either no copy of a training sample reaches validation or test,
    or the data dict says so in `warnings`."""
    path, extra = dataset(name, leak=True)
    d = _prepare_with(name, path, extra, 0)
    warned = any(
        any(w in str(m).lower() for w in ("duplicate", "leak", "overlap", "optimistic"))
        for m in d.get("warnings", [])
    )
    shared = 0
    for key in ("Xtr", "Xnp"):
        if key not in d:
            continue
        tr = d[key] if key == "Xtr" else d[key]["tr"]
        for part in ("va", "te"):
            ev = d["X" + part] if key == "Xtr" else d[key][part]
            shared += len(_rows(np.asarray(tr)) & _rows(np.asarray(ev)))
        break
    assert warned or shared == 0, (
        f"{shared} evaluation rows are copies of training rows, no warning"
    )


@pytest.mark.parametrize("name", CASES)
def test_generate_returns_buildable_candidates_within_the_budget(name, dataset):
    plugin, _, _, d = _prepare(name, dataset)
    prof = plugin.profile(d)
    cands = plugin.generate(prof, 1, 0)
    assert cands, "generate returned no candidate"
    for cfg in cands:
        assert cfg["params"] <= prof["max_params"], cfg
        model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
        assert sum(p.numel() for p in model.parameters()) > 0


@pytest.mark.parametrize("name", CASES)
def test_reference_exists_and_sees_the_same_rows(name, dataset):
    plugin, _, _, d = _prepare(name, dataset)
    ref = plugin.reference(d)
    assert ref, "no classical reference"
    for r in ref:
        assert r["name"] and np.isfinite(r["va"]["score"]) and r["te"]
    if "Xnp" in d:  # the reference reads the same split rows as the networks
        for part in ("tr", "va", "te"):
            assert len(d["Xnp"][part]) == len(d["y" + part]), part


@pytest.mark.parametrize("name", CASES)
def test_profile_is_deterministic_and_holds_no_raw_data(name, dataset):
    plugin, _, _, d = _prepare(name, dataset)
    a, b = plugin.profile(d), plugin.profile(d)
    from dlnet import jsonsafe

    text = jsonsafe.dumps(a, indent=2)
    assert text == jsonsafe.dumps(b, indent=2)

    def longest(v):
        if isinstance(v, dict):
            return max([0, *(longest(x) for x in v.values())])
        if isinstance(v, list | tuple):
            return max([len(v), *(longest(x) for x in v)])
        return 0

    assert longest(json.loads(text)) <= 256, "a profile list this long is raw data"
    assert len(text) < 50_000


@pytest.mark.parametrize("name", CASES)
def test_profile_carries_the_problem_spec_fields(name, dataset):
    """What the ProblemSpec, the recommender and the explorer read: the independent unit of the
    split, the size of each split, the structure of one sample and the noise of a validation score."""
    plugin, _, _, d = _prepare(name, dataset)
    spec = plugin.profile(d)["problem_spec"]
    assert spec["independent_unit"] == plugin.split_unit and spec["independent_unit"]
    size = spec["size"]
    assert size["n_train"] > 0 and size["n_val"] > 0 and size["n_test"] > 0, size
    assert spec["structure"]["modality"] == _base(name) and spec["structure"]["shape"], spec[
        "structure"
    ]
    noise = spec["noise_estimate"]
    assert noise["basis"] and (
        noise["val_sampling_noise"] is None or noise["val_sampling_noise"] >= 0
    )
    if "accuracy" in str(plugin.profile(d)["primary_metric"]):
        assert 0 < noise["val_sampling_noise"] < 0.5  # a binomial standard error, worst case
    assert json.loads(json.dumps(spec)) == spec  # plain JSON, no arrays


@pytest.mark.e2e
@pytest.mark.parametrize("name", CASES)
def test_exported_package_trains_and_predicts_standalone(name, dataset, tmp_path):
    path, extra = dataset(name)
    out = tmp_path / "out"
    argv = ["design", "--data", str(path), "--plugin", _base(name), *extra, "--budget", "40", "--topk", "1",
            "--per-family", "1", "--zoo", "1", "--evolve", "0", "--no-proxies", "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    pkg = next(out.glob("top1_*"))
    cfg = json.loads((pkg / "config.yaml").read_text())
    assert cfg["plugin"] == _base(name)

    # one CPU thread: with several, about 4 % of the runs of an FFT network end in other last bits. MKL
    # listens to its own variable first, which a parallel run of the suite sets
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def run(*a):
        return subprocess.run(
            [sys.executable, *a], cwd=pkg, capture_output=True, text=True, check=False, env=env
        )

    r = run("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")
    assert r.returncode == 0, r.stdout[-800:]

    def trained(seed):
        r = run("train.py", "--data", str(path), "--epochs", "1", "--seed", str(seed),
                *TRAIN_EXTRA.get(name, []))  # fmt: skip
        assert r.returncode == 0, r.stderr[-800:]
        assert (pkg / "model.pt").exists()
        return torch.load(pkg / "model.pt", map_location="cpu", weights_only=True)

    first, again, other = trained(0), trained(0), trained(1)
    # BUG-029: the network was built before the seed was set, so --seed did not repeat
    assert first.keys() == again.keys()
    assert all(torch.equal(first[k], again[k]) for k in first), f"{name}: same seed, other weights"
    assert any(not torch.equal(first[k], other[k]) for k in first), (
        f"{name}: another seed, same weights"
    )
    new = tmp_path / "new.npy"
    if name in NEW_INPUT:  # inputs of a different shape than the training file
        np.save(new, NEW_INPUT[name])
    more = []
    if name in NEW_MSI:
        np.save(tmp_path / "msi.npy", NEW_MSI[name])
        more = ["--msi", str(tmp_path / "msi.npy")]
    r = run("predict.py", "--data", str(new if name in NEW_INPUT else path), *more)
    assert r.returncode == 0, r.stderr[-800:]


# ----------------------------------------------------------------------------- `dlnet plugins`


def test_every_plugin_describes_itself_for_dlnet_plugins():
    from dlnet import plugins_cli

    rows = {r["name"]: r for r in plugins_cli.describe()}
    assert set(rows) == set(NAMES)
    for name, r in rows.items():
        assert r["formats"] and r["tasks"] and r["split_unit"] and r["metrics"], name
        assert all(f.startswith(".") for f in r["formats"]), name


def test_plugins_command_prints_the_table_and_json(capsys):
    assert cli.main(["plugins"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("| plugin |") and all(f"`{n}`" in text for n in NAMES)
    assert cli.main(["plugins", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [d["name"] for d in data] == list(plugins._registry())


def test_noise_estimate_formulas_and_an_unknown_metric():
    from dlnet import problem_spec

    acc = problem_spec._noise("accuracy", 100)
    assert acc["val_sampling_noise"] == pytest.approx(0.05)  # sqrt(0.25 / 100)
    assert problem_spec._noise("neg_rmse", 50)["val_sampling_noise"] == pytest.approx(0.1)
    assert problem_spec._noise("neg_mse", 50)["val_sampling_noise"] == pytest.approx(0.2)
    assert problem_spec._noise("psnr", 50)["val_sampling_noise"] > 0
    unknown = problem_spec._noise("r2", 50)
    assert unknown["val_sampling_noise"] is None and "r2" in unknown["basis"]
