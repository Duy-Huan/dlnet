"""Built-in tiny sample data, one per data plugin, for `dlnet start` (and anyone who wants to try
DLNet without data). Everything is generated here with a fixed seed: nothing is downloaded and the
files are a few hundred kilobytes at most. Each sample has a clear, learnable signal so a run ends
at a meaningful leaderboard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Sample:
    plugin: str
    path: Path
    target: str | None  # --target column of a CSV sample, else None
    what: str  # one line a person can read: what the data is


def _tabular(folder: Path) -> tuple[Path, str]:
    from .cli_tools import make_synthetic_csv

    return make_synthetic_csv(
        folder / "sample_tabular.csv"
    ), "a 240-row table, 6 numeric features, a 2-class label"


def _classes_from_images(rng, n=160, size=12):
    y = rng.integers(0, 2, n)
    X = rng.normal(scale=0.5, size=(n, size, size)).astype(np.float32)
    X[y == 1, :, size // 2 :] += 1.0  # class 1 is bright on the right half
    return X, y


def _image(folder: Path) -> tuple[Path, str]:
    X, y = _classes_from_images(np.random.default_rng(0))
    p = folder / "sample_images.npz"
    np.savez(p, X=X[..., None], y=y)
    return p, "160 grey 12x12 images, 2 classes (bright left or right)"


def _timeseries(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    n, t = 160, 32
    y = rng.integers(0, 2, n)
    grid = np.arange(t)[None, :, None]
    freq = np.where(y == 0, 0.15, 0.4)[:, None, None]
    X = np.sin(2 * np.pi * freq * grid) + rng.normal(scale=0.4, size=(n, t, 2))
    p = folder / "sample_series.npz"
    np.savez(p, X=X.astype(np.float32), y=y)
    return p, "160 series of 32 steps and 2 channels, 2 classes (slow or fast oscillation)"


def _segmentation(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    X = rng.normal(scale=0.4, size=(60, 16, 16, 1)).astype(np.float32)
    mask = np.zeros((60, 16, 16), dtype=np.int64)
    for i in range(60):
        r, c = rng.integers(2, 10, 2)
        mask[i, r : r + 5, c : c + 5] = 1
    X[..., 0] += mask * 1.5
    p = folder / "sample_segmentation.npz"
    np.savez(p, X=X, y=mask)
    return p, "60 images of 16x16 with a bright square, and the per-pixel mask"


def _reconstruction(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(4, 12, 12))
    X = (base[rng.integers(0, 4, 120)] + rng.normal(scale=0.1, size=(120, 12, 12))).astype(
        np.float32
    )
    p = folder / "sample_reconstruction.npz"
    np.savez(p, X=X)
    return p, "120 images of 12x12 built from 4 patterns, no labels (autoencoder)"


def _graph(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    g, n, f = 80, 8, 3
    y = rng.integers(0, 2, g)
    X = rng.normal(size=(g, n, f)).astype(np.float32)
    X[..., 0] += y[:, None] * 1.0
    A = (rng.random((g, n, n)) < 0.3 + 0.3 * y[:, None, None]).astype(np.float32)
    A = np.maximum(A, A.transpose(0, 2, 1))
    p = folder / "sample_graphs.npz"
    np.savez(p, X=X, A=A, y=y)
    return p, "80 graphs of 8 nodes with 3 features each, 2 classes"


def _recsys(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    n = 400
    ids = np.stack([rng.integers(0, 20, n), rng.integers(0, 15, n)], axis=1).astype(np.int64)
    y = (ids[:, 0] % 3 == ids[:, 1] % 3).astype(np.float32)
    p = folder / "sample_interactions.npz"
    np.savez(p, ids=ids, y=y)
    return p, "400 (user, item) interactions with a click label"


def _hsi(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    h = w = 48
    bands, k = 30, 4
    # diagonal stripes: every 16x16 block of the default block split holds all four classes
    gt = 1 + ((np.arange(h)[:, None] + np.arange(w)[None, :]) // 6) % k
    base = np.cumsum(rng.normal(size=(k, bands)), axis=1)
    cube = (base[gt - 1] + rng.normal(scale=0.8, size=(h, w, bands))).astype(np.float32)
    p = folder / "sample_hsi.npz"
    np.savez(p, cube=cube, gt=gt.astype(np.int64))
    return (
        p,
        "a 48x48 hyperspectral scene with 30 bands and 4 land-cover classes (diagonal stripes)",
    )


def _hsi_sr(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(10, 32, 32, 1)) * np.linspace(0.5, 1.5, 8)[None, None, None, :]
    hr = (base + rng.normal(scale=0.05, size=(10, 32, 32, 8))).astype(np.float32)
    p = folder / "sample_hsi_sr.npz"
    np.savez(p, hr=hr)
    return p, "ten 32x32 hyperspectral cubes with 8 bands to super-resolve"


def _restoration(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:32, 0:32] / 32
    turn = rng.uniform(0, 2 * np.pi, (12, 1, 1))
    clean = 128 + 90 * np.sin(2 * np.pi * (2 * xx + yy) + turn) * np.where(
        xx > rng.uniform(0.2, 0.8, (12, 1, 1)), 1, -1
    )
    noisy = np.clip(clean + rng.normal(scale=20, size=clean.shape), 0, 255)
    p = folder / "sample_restoration.npz"
    np.savez(p, noisy=noisy.round().astype(np.uint8), clean=clean.round().astype(np.uint8))
    return p, "twelve 32x32 grey images with noise and the same images without it"


def _audio(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    rec = np.repeat(np.arange(40), 4)  # 40 recordings, 4 windows each: a split keeps them whole
    cls = (np.arange(40) % 2)[rec]
    grid = np.arange(64)[None, :]
    freq = np.where(cls == 0, 0.08, 0.3)[:, None]
    wave = np.sin(2 * np.pi * freq * grid + rng.uniform(0, 6.28, (160, 1)))
    wave = (wave + rng.normal(scale=0.4, size=wave.shape)).astype(np.float32)
    p = folder / "sample_audio.npz"
    np.savez(p, wave=wave, y=cls, recording=rec)
    return p, "160 waveform windows of 64 samples from 40 recordings, 2 classes (low or high tone)"


def _volume(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    subject = np.repeat(np.arange(40), 2)  # 2 volumes per subject: a split keeps them whole
    y = (np.arange(40) % 2)[subject]
    vol = rng.normal(scale=0.5, size=(80, 8, 8, 8)).astype(np.float32)
    vol[y == 1, :, :, 4:] += 1.0  # class 1 is bright on one side
    p = folder / "sample_volume.npz"
    np.savez(p, vol=vol, y=y, subject=subject)
    return p, "80 volumes of 8x8x8 from 40 subjects, 2 classes (bright on one side)"


def _forecasting(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    t = np.arange(600)[:, None]
    series = np.sin(0.3 * t + np.array([[0.0, 1.0]])) + 0.1 * rng.normal(size=(600, 2))
    p = folder / "sample_series_long.npz"
    np.savez(p, series=series.astype(np.float32))
    return p, "one seasonal series of 600 steps and 2 channels to forecast"


def _anomaly(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    lab = (rng.random(200) < 0.25).astype(np.int64)
    X = rng.normal(scale=0.3, size=(200, 12, 12)).astype(np.float32) + np.linspace(0, 1, 12)
    X[lab == 1, 3:9, 3:9] += 2.0
    p = folder / "sample_anomaly.npz"
    np.savez(p, X=X, anomaly=lab)
    return p, "200 grey 12x12 images, a quarter anomalous (a bright patch)"


def _text(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    doc = np.repeat(np.arange(40), 4)
    y = (doc % 2).astype(int)
    words = [["alpha", "beta", "gamma", "delta"], ["omega", "sigma", "theta", "kappa"]]
    text = np.array([" ".join(rng.choice(words[c], 6)) for c in y], dtype="U64")
    p = folder / "sample_text.npz"
    np.savez(p, text=text, y=y, document=doc)
    return p, "160 short passages of 40 documents, 2 classes (two word lists)"


def _pointset(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    obj = np.repeat(np.arange(30), 4)
    y = (obj % 2).astype(int)
    pts = rng.normal(size=(len(y), 24, 3)) * np.where(y == 1, 2.0, 1.0)[:, None, None]
    p = folder / "sample_points.npz"
    np.savez(p, points=pts.astype(np.float32), y=y, object=obj)
    return p, "120 point clouds of 24 points from 30 objects, 2 classes (tight or wide)"


def _video(folder: Path) -> tuple[Path, str]:
    rng = np.random.default_rng(0)
    vid = np.repeat(np.arange(24), 4)
    y = (vid % 2).astype(int)
    clip = rng.normal(scale=0.4, size=(len(y), 4, 8, 8)).astype(np.float32)
    for i in np.flatnonzero(y):
        for f in range(4):
            clip[i, f, f : f + 3, 2:5] += 2.0
    p = folder / "sample_clips.npz"
    np.savez(p, clip=clip, y=y, video=vid)
    return p, "96 clips of 4 frames (8x8) from 24 videos, 2 classes (a patch moves or not)"


SAMPLES: dict[str, Callable[[Path], tuple[Path, str]]] = {
    "tabular": _tabular,
    "image_classification": _image,
    "timeseries": _timeseries,
    "image_segmentation": _segmentation,
    "image_reconstruction": _reconstruction,
    "graph": _graph,
    "recsys": _recsys,
    "hsi": _hsi,
    "hsi_sr": _hsi_sr,
    "image_restoration": _restoration,
    "audio": _audio,
    "volume": _volume,
    "forecasting": _forecasting,
    "anomaly": _anomaly,
    "text": _text,
    "pointset": _pointset,
    "video": _video,
}


def make(plugin: str, folder: Path) -> Sample:
    """Write the sample of `plugin` into `folder` and describe it."""
    folder.mkdir(parents=True, exist_ok=True)
    path, what = SAMPLES[plugin](folder)
    return Sample(plugin, path, "y" if plugin == "tabular" else None, what)
