"""Array datasets: images and time series stored as .npz with X and y (numpy + torch).

Copied verbatim into every exported image / timeseries package so that train.py can rebuild the
exact same data.

    image       X (N, H, W) or (N, H, W, C)   -> tensors (N, C, H, W)
    timeseries  X (N, T)    or (N, T, C)      -> tensors (N, C, T)
y has one label (classification) or one number (regression) per sample.
    segmentation  X as for image, y (N, H, W) integer class of every pixel
                  (pixels with a negative label are ignored in the loss and in the metrics)
"""

from __future__ import annotations

import numpy as np
import torch

try:  # inside the dlnet package
    from . import core
except ImportError:  # inside an exported package (core.py sits next to this file)
    import core

KINDS = ("image", "timeseries", "segmentation", "graph", "ids", "reconstruction")
GROUPED = (
    "audio",
    "volume",
    "video",
)  # kinds whose split keeps an independent unit (recording, subject) whole
IGNORE = -100  # label of pixels that do not count (torch CrossEntropyLoss default)


def load(path: str, x_key: str | None = None, y_key: str | None = None):
    z = np.load(path)
    if not hasattr(z, "files"):
        raise SystemExit(f"{path}: need a .npz file with the arrays X and y")
    xk, yk = x_key or "X", y_key or "y"
    missing = [k for k in (xk, yk) if k not in z.files]
    if missing:
        raise SystemExit(f"{path}: arrays {missing} not found (has {z.files}); use --x-key/--y-key")
    X, y = np.asarray(z[xk]), np.asarray(z[yk])
    if "A" in z.files and X.ndim == 3 and z["A"].shape == (X.shape[0], X.shape[1], X.shape[1]):
        X = np.concatenate(
            [X, np.asarray(z["A"])], -1
        )  # graphs: features then adjacency, (G, N, F + N)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]  # a one-column target matrix is a vector
    if len(X) != len(y) or y.ndim not in (1, 2, 3):
        raise SystemExit(f"{path}: X {X.shape} and y {y.shape} must have one row per sample")
    return X, y


def load_groups(path: str, key: str | None) -> np.ndarray | None:
    """The array naming the independent unit of each sample (audio: the recording), or None."""
    if not key:
        return None
    z = np.load(path)
    if key not in z.files:
        raise SystemExit(f"{path}: array {key!r} not found (has {z.files}); use --group-key")
    return np.asarray(z[key])


def split_by_groups(y: np.ndarray, groups: np.ndarray, task: str, seed: int):
    """60/20/20 split of the GROUPS (stratified on each group's majority label), so every group
    stays whole: windows of one recording never straddle train, validation and test."""
    ids = np.unique(groups)
    if len(ids) < 3:
        raise SystemExit(f"{len(ids)} recording(s): a split needs at least 3 recordings")
    first = np.array([np.flatnonzero(groups == g)[0] for g in ids])
    if task == "classification":
        label = np.array([np.bincount(y[groups == g]).argmax() for g in ids])
    else:
        label = y[first]
    parts = core.stratified_split(label, task, seed)
    return tuple(np.flatnonzero(np.isin(groups, ids[p])) for p in parts)


def kind_of(X: np.ndarray, y: np.ndarray | None = None) -> str | None:
    """Guess the kind from the shapes. (N, S, S) is read as square grey images."""
    if y is not None and y.ndim == 3:
        return "segmentation" if X.ndim in (3, 4) and y.shape == X.shape[:3] else None
    if X.ndim == 4:
        return "image"
    if X.ndim == 3:
        return "image" if X.shape[1] == X.shape[2] else "timeseries"
    return None


def layout_note(d: dict) -> str | None:
    """A question when the arrays of `d` look like PyTorch's (N, C, H, W) or (N, C, T): DLNet reads
    the last axis as the channels, so such data trains, on pixels taken for channels (BUG-093)."""
    names = {"image": "H, W", "segmentation": "H, W", "reconstruction": "H, W",
             "volume": "D, H, W", "video": "T, H, W", "timeseries": "T"}.get(d.get("kind", ""))  # fmt: skip
    if names is None:
        return None
    ch, *size = d["shape"]  # as the network gets it: the last axis of the file comes first
    if len(size) == 1:
        odd = ch > size[0]
    else:  # a square image has its two equal sizes before the channels, not after the first axis
        odd = len(set(size)) > 1 and (size[-1] == ch or (ch > 4 and min(size) <= 4))
    if not odd:
        return None
    n = len(size)
    back = ", ".join(str(i) for i in (0, *range(2, n + 2), 1))
    was = ", ".join(str(v) for v in (*size, ch))
    return (f"X is (N, {was}) and is read as (N, {names}, C): {ch} channels. If the channels come first in "
            f"your file, (N, C, {names}) as in PyTorch, save X.transpose({back})")  # fmt: skip


def to_channels_first(X: np.ndarray, kind: str) -> np.ndarray:
    """(N, H, W[, C]) -> (N, C, H, W) or (N, T[, C]) -> (N, C, T), C-CONTIGUOUS float32.

    Contiguity matters: a transposed view kept channels-last strides through fancy indexing, and
    torch 2.15 then crashed (double free / segfault) in multi-threaded convolution backward on
    3-channel images. See tests/test_regression.py.
    """
    X = X.astype(np.float32)
    if kind == "volume":
        X = X[..., None] if X.ndim == 4 else X
        if X.ndim != 5:
            raise SystemExit(f"volumes must be (N, D, H, W) or (N, D, H, W, C), got {X.shape}")
        return np.ascontiguousarray(X.transpose(0, 4, 1, 2, 3))
    if kind == "image":
        if X.ndim == 3:
            X = X[..., None]
        if X.ndim != 4:
            raise SystemExit(f"image data must be (N, H, W) or (N, H, W, C), got {X.shape}")
        return np.ascontiguousarray(X.transpose(0, 3, 1, 2))
    if X.ndim == 2:
        X = X[..., None]
    if X.ndim != 3:
        raise SystemExit(f"time series must be (N, T) or (N, T, C), got {X.shape}")
    return np.ascontiguousarray(X.transpose(0, 2, 1))


def build(X: np.ndarray, y: np.ndarray, kind: str, task: str, seed: int = 0, groups=None) -> dict:
    """Split 60/20/20 (stratified), standardise per channel with TRAIN statistics, return tensors.

    `groups` (audio: the recording of each window): the split is made over the groups, so a group
    is never in two splits."""
    # a waveform is laid out as a series, a clip as a volume whose depth is time
    layout = {"audio": "timeseries", "video": "volume"}.get(kind, kind)
    X = to_channels_first(X, layout)
    if not np.isfinite(X).all():
        raise SystemExit("X contains NaN or infinite values; clean the data first")
    y, classes = core.encode_target(y, task)
    if groups is None:
        tr, va, te = core.stratified_split(y, task, seed)
    else:
        tr, va, te = split_by_groups(y, np.asarray(groups), task, seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few samples ({len(y)}) for a 60/20/20 split")
    axes = (0, *range(2, X.ndim))
    mu = X[tr].mean(axis=axes, keepdims=True)
    sd = core.spread(X[tr], axes, keepdims=True)
    Xs = ((X - mu) / sd).astype(np.float32)
    d = {
        "task": task, "classes": classes, "in_dim": int(X.shape[1]), "seed": seed, "kind": kind,
        "shape": [int(s) for s in X.shape[1:]], "y_raw": {}, "Xnp": {},
        "preprocess": {"type": "channels", "layout": layout, "mean": mu.ravel(), "std": sd.ravel()},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = {
            k: np.asarray(groups)[i] for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True)
        }
    if task == "regression":
        if y.ndim == 2:  # multi-output: each target standardised on its own
            d["y_mean"], d["y_std"] = y[tr].mean(0).tolist(), core.spread(y[tr]).tolist()
            d["out_dim"] = y.shape[1]
        else:
            d["y_mean"], d["y_std"] = float(y[tr].mean()), float(core.spread(y[tr]))
            d["out_dim"] = 1
        yt = ((y - np.asarray(d["y_mean"])) / np.asarray(d["y_std"])).astype(np.float32)
        d["primary"] = "neg_rmse"
    else:
        yt = y
        d["out_dim"] = len(classes)
        if task == "multilabel":
            d["out_dim"], d["primary"] = int(y.shape[1]), "f1_macro"
        else:
            counts = np.bincount(y[tr])
            d["primary"] = "accuracy" if counts.min() / counts.max() > 0.3 else "balanced_accuracy"
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k] = torch.from_numpy(Xs[i])
        d["y" + k] = torch.from_numpy(yt[i])
        d["y_raw"][k] = y[i]
        d["Xnp"][k] = Xs[i].reshape(len(i), -1)  # flattened view for the classical baselines
    return d


def build_segmentation(X: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Images + per-pixel masks. Whole IMAGES are split 60/20/20, so no pixel of a validation or
    test image is seen in training. Standardised per channel with TRAIN statistics."""
    X = to_channels_first(X, "image")
    if y.shape != (X.shape[0], *X.shape[2:]):
        raise SystemExit(f"masks {y.shape} must be (N, H, W) matching the images {X.shape}")
    if not np.isfinite(X).all():
        raise SystemExit("X contains NaN or infinite values; clean the data first")
    y = y.astype(np.int64)
    classes = np.unique(y[y >= 0])
    lut = np.full(int(classes.max()) + 1, IGNORE, dtype=np.int64)
    lut[classes] = np.arange(len(classes))
    yi = np.where(y >= 0, lut[np.clip(y, 0, None)], IGNORE)
    perm = np.random.default_rng(seed).permutation(len(X))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    tr, va, te = perm[:a], perm[a:b], perm[b:]
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few images ({len(X)}) for a 60/20/20 split")
    mu = X[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = core.spread(X[tr], (0, 2, 3), keepdims=True)
    Xs = ((X - mu) / sd).astype(np.float32)
    d = {
        "task": "classification", "classes": classes.tolist(), "in_dim": int(X.shape[1]),
        "out_dim": len(classes), "seed": seed, "kind": "segmentation", "primary": "miou",
        "shape": [int(s) for s in X.shape[1:]], "y_raw": {}, "Xnp": {},
        "preprocess": {"type": "channels", "layout": "image", "mean": mu.ravel(), "std": sd.ravel()},
    }  # fmt: skip
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k] = torch.from_numpy(Xs[i])
        d["y" + k] = torch.from_numpy(yi[i])
        d["y_raw"][k] = yi[i]
        d["Xnp"][k] = Xs[i].reshape(len(i), -1)
    return d


def build_any(X, y, kind: str, task: str, seed: int = 0, groups=None) -> dict:
    """Dispatch on the kind stored in config.yaml (used by the exported train.py)."""
    if kind == "pointset":
        return build_points(X, y, task, seed, groups)
    if kind in GROUPED:
        return build(X, y, kind, task, seed, groups)
    if kind == "segmentation":
        return build_segmentation(X, y, seed)
    if kind == "graph":
        return build_graph(X, y, task, seed)
    if kind == "ids":
        return build_ids(X, y, task, seed)
    if kind == "reconstruction":
        return build_reconstruction(X, seed)
    return build(X, y, kind, task, seed)


# ---------------------------------------------------------------- graphs and categorical ids


def graph_stats(Xp: np.ndarray) -> np.ndarray:
    """Hand-made features of packed graphs (G, N, F + N) for the classical baselines (no learning).

    Per graph: density, degree mean / std / max, triangles per node, global clustering, the five
    largest eigenvalues of the normalised Laplacian, and per-feature mean and std over nodes.
    """
    g, n, w = Xp.shape
    f = w - n
    out = []
    for gi in range(g):
        a, x = Xp[gi, :, f:], Xp[gi, :, :f]
        deg = a.sum(1)
        tri = float(np.trace(np.linalg.matrix_power(a, 3))) / 6.0
        triples = float((deg * (deg - 1)).sum()) / 2.0
        d = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
        lap = np.eye(n) - d[:, None] * a * d[None, :]
        ev = np.sort(np.linalg.eigvalsh(lap))[::-1][:5]
        ev = np.pad(ev, (0, max(0, 5 - len(ev))))
        out.append(
            [
                a.sum() / max(n * (n - 1), 1),
                deg.mean(),
                deg.std(),
                deg.max(),
                tri / n,
                3 * tri / max(triples, 1e-9),
                *ev,
                *x.mean(0),
                *x.std(0),
            ]
        )
    return np.asarray(out, dtype=np.float32)


def build_graph(Xp: np.ndarray, y: np.ndarray, task: str, seed: int = 0) -> dict:
    """Graph-level prediction. Xp (G, N, F + N): features then adjacency. Whole graphs are split 60/20/20."""
    if Xp.ndim != 3 or Xp.shape[2] <= Xp.shape[1]:
        raise SystemExit(f"packed graphs must be (G, N, F + N) with F >= 1, got {Xp.shape}")
    n = Xp.shape[1]
    f = Xp.shape[2] - n
    Xp = Xp.astype(np.float32)
    if not np.isfinite(Xp).all():
        raise SystemExit("graphs contain NaN or infinite values")
    yt, classes = core.encode_target(y, task)
    tr, va, te = core.stratified_split(yt, task, seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few graphs ({len(y)}) for a 60/20/20 split")
    mu, sd = (
        Xp[tr][..., :f].mean((0, 1)),
        core.spread(Xp[tr][..., :f], (0, 1)),
    )  # node features only; adjacency untouched
    Xs = Xp.copy()
    Xs[..., :f] = (Xs[..., :f] - mu) / sd
    stats = graph_stats(Xs)
    sm, ss = stats[tr].mean(0), core.spread(stats[tr])
    return _finish(
        {
            "kind": "graph",
            "shape": [n, f + n],
            "in_dim": f,
            "preprocess": {"type": "graph", "features": f, "mean": mu, "std": sd},
        },
        Xs,
        (stats - sm) / ss,
        yt,
        classes,
        y,
        task,
        (tr, va, te),
    )


def build_ids(ids: np.ndarray, y: np.ndarray, task: str, seed: int = 0) -> dict:
    """Interactions of categorical fields (user, item, ...) -> a label or a number. ids (N, F) integers."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise SystemExit("ids must be a (N, F) array of non-negative integers")
    cards = [
        int(ids[:, j].max()) + 1 for j in range(ids.shape[1])
    ]  # all rows: unseen-in-train ids keep their initial embedding
    yt, classes = core.encode_target(y, task)
    tr, va, te = core.stratified_split(yt, task, seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few interactions ({len(y)}) for a 60/20/20 split")
    if sum(cards) > 5000:
        raise SystemExit(f"{sum(cards)} ids in total: the one-hot reference baselines need <= 5000")
    onehot = np.zeros((len(ids), sum(cards)), dtype=np.float32)
    off = np.cumsum([0, *cards[:-1]])
    for j in range(ids.shape[1]):
        onehot[np.arange(len(ids)), off[j] + ids[:, j]] = 1.0
    return _finish(
        {
            "kind": "ids",
            "shape": cards,
            "in_dim": len(cards),
            "cards": cards,
            "preprocess": {"type": "ids", "cards": cards},
        },
        ids.astype(np.int64),
        onehot,
        yt,
        classes,
        y,
        task,
        (tr, va, te),
    )


PAD, UNK = 0, 1  # token ids: padding, a character or word the training documents never had


def encode_text(docs, vocab: list, max_len: int) -> np.ndarray:
    """Documents -> (N, max_len) int64 ids: characters of `vocab` start at 2, others are UNK, the
    rest is PAD. Pure Python, no tokenizer dependency (also used by inference.py)."""
    index = {c: i + 2 for i, c in enumerate(vocab)}
    out = np.zeros((len(docs), max_len), dtype=np.int64)
    for i, doc in enumerate(docs):
        ids = [index.get(c, UNK) for c in str(doc)[:max_len]]
        out[i, : len(ids)] = ids
    return out


def build_text(X, y, task: str, seed: int = 0, groups=None, max_len: int = 128,
               max_vocab: int = 256) -> dict:  # fmt: skip
    """Documents -> token ids. `X` is an array of strings (read character by character: the
    vocabulary is the `max_vocab` most frequent characters of the TRAINING documents, 0 = padding,
    1 = unknown, texts cut or padded to `max_len`) or an integer array (N, L) of ids already
    tokenized. The split is made over `groups` (the document of each row) when given, so rows of
    one document never straddle train and test. The classical baselines read the relative
    frequency of every token (ids hashed into 2048 buckets above that)."""
    X = np.asarray(X)
    if max_len < 1:
        raise SystemExit("--max-len must be at least 1")
    char = X.dtype.kind in "US" and X.ndim == 1
    if not char and not (X.dtype.kind in "iu" and X.ndim == 2):
        raise SystemExit(
            f"text must be an array of strings (N,) or integer token ids (N, L), got {X.dtype} {X.shape}"
        )
    if not char and X.min() < 0:
        raise SystemExit("token ids must be non-negative integers")
    yt, classes = core.encode_target(y, task)
    if groups is None:
        tr, va, te = core.stratified_split(yt, task, seed)
    else:
        tr, va, te = split_by_groups(yt, np.asarray(groups), task, seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few documents ({len(yt)}) for a 60/20/20 split")
    if char:
        count: dict = {}
        for doc in X[tr]:
            for c in str(doc):
                count[c] = count.get(c, 0) + 1
        ranked = sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[: max_vocab - 2]
        vocab = [c for c, _ in ranked]
        ids, n_vocab = encode_text(X, vocab, max_len), len(vocab) + 2
    else:
        vocab, ids = None, X[:, :max_len].astype(np.int64)
        n_vocab = int(ids.max()) + 1
    buckets = min(n_vocab, 2048)
    flat = np.zeros((len(ids), buckets), dtype=np.float32)
    for j in range(ids.shape[1]):
        keep = ids[:, j] != PAD
        np.add.at(flat, (np.flatnonzero(keep), ids[keep, j] % buckets), 1.0)
    flat /= np.maximum(flat.sum(1, keepdims=True), 1.0)
    length = int(ids.shape[1])
    d = {
        "kind": "text", "shape": [n_vocab] * length, "in_dim": length, "cards": [n_vocab] * length,
        "preprocess": {"type": "text", "mode": "char" if char else "tokens", "vocab": vocab,
                       "max_len": length, "n_vocab": n_vocab},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = {
            k: np.asarray(groups)[i] for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True)
        }
    return _finish(d, ids, flat, yt, classes, y, task, (tr, va, te))


def build_points(X, y, task: str, seed: int = 0, groups=None) -> dict:
    """Sets of points (N, P, D): no order, no grid. The split is made over `groups` (the object each
    set was sampled from) when given. Every coordinate is standardised with TRAINING statistics over
    all points of all training sets. The classical baselines read order-free statistics of each set
    (mean, std, min, max of every coordinate), so a permutation of the points changes nothing."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3:
        raise SystemExit(
            f"points must be (N, P, D): sets of P points with D coordinates, got {X.shape}"
        )
    if not np.isfinite(X).all():
        raise SystemExit("points contain NaN or infinite values")
    yt, classes = core.encode_target(y, task)
    if groups is None:
        tr, va, te = core.stratified_split(yt, task, seed)
    else:
        tr, va, te = split_by_groups(yt, np.asarray(groups), task, seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few sets ({len(yt)}) for a 60/20/20 split")
    mu, sd = X[tr].mean(axis=(0, 1)), core.spread(X[tr], (0, 1))
    Xs = ((X - mu) / sd).astype(np.float32)
    flat = np.concatenate([Xs.mean(1), Xs.std(1), Xs.min(1), Xs.max(1)], axis=1).astype(
        np.float32
    )  # order-free summary of every set
    d = {
        "kind": "pointset", "shape": [int(X.shape[1]), int(X.shape[2])], "in_dim": int(X.shape[2]),
        "preprocess": {"type": "channels", "layout": "points", "mean": mu, "std": sd},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = {
            k: np.asarray(groups)[i] for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True)
        }
    return _finish(d, Xs, flat, yt, classes, y, task, (tr, va, te))


def _finish(d, X, flat, yt, classes, y, task, splits):
    """Common tail: tensors per split, classical-baseline view `Xnp`, target scaling, primary metric."""
    tr, va, te = splits
    d.update(task=task, classes=classes, y_raw={}, Xnp={}, keys={})
    if task == "regression":
        if yt.ndim == 2:
            d["y_mean"], d["y_std"] = yt[tr].mean(0), core.spread(yt[tr], axis=0)
            d["out_dim"] = int(yt.shape[1])
        else:
            d["y_mean"], d["y_std"] = float(yt[tr].mean()), float(core.spread(yt[tr]))
            d["out_dim"] = 1
        tt = ((yt - d["y_mean"]) / d["y_std"]).astype(np.float32)
        d["primary"] = "neg_rmse"
    elif task == "multilabel":
        tt = yt.astype(np.float32)
        d["out_dim"], d["primary"] = int(yt.shape[1]), "f1_macro"
    else:
        tt = yt
        d["out_dim"] = len(classes)
        counts = np.bincount(yt[tr])
        d["primary"] = "accuracy" if counts.min() / counts.max() > 0.3 else "balanced_accuracy"
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k], d["y" + k] = torch.from_numpy(X[i]), torch.from_numpy(tt[i])
        d["y_raw"][k], d["Xnp"][k] = yt[i], flat[i]
    return d


# ------------------------------------------------------------------------- reconstruction


def load_x(path: str, x_key: str | None = None):
    """Images only (no labels): .npz with X (N, H, W) or (N, H, W, C)."""
    z = np.load(path)
    xk = x_key or "X"
    if not hasattr(z, "files") or xk not in z.files:
        raise SystemExit(f"{path}: need a .npz file with the array {xk!r}")
    return np.asarray(z[xk])


def build_reconstruction(X: np.ndarray, seed: int = 0) -> dict:
    """Unsupervised: the target of every image is the image itself. Split 60/20/20, standardise per channel."""
    X = to_channels_first(X, "image")
    if not np.isfinite(X).all():
        raise SystemExit("X contains NaN or infinite values")
    perm = np.random.default_rng(seed).permutation(len(X))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    tr, va, te = perm[:a], perm[a:b], perm[b:]
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few images ({len(X)}) for a 60/20/20 split")
    mu = X[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = core.spread(X[tr], (0, 2, 3), keepdims=True)
    Xs = ((X - mu) / sd).astype(np.float32)
    d = {
        "task": "reconstruction", "classes": None, "in_dim": int(X.shape[1]), "out_dim": int(X.shape[1]),
        "kind": "reconstruction", "primary": "neg_mse", "shape": [int(s) for s in X.shape[1:]], "keys": {},
        "y_raw": {}, "Xnp": {}, "seed": seed,
        "preprocess": {"type": "channels", "layout": "image", "mean": mu.ravel(), "std": sd.ravel()},
    }  # fmt: skip
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k] = d["y" + k] = torch.from_numpy(
            Xs[i]
        )  # the same tensor: the target is the input
        d["y_raw"][k] = Xs[i]
        d["Xnp"][k] = Xs[i].reshape(len(i), -1)
    return d


def build_anomaly(X: np.ndarray, anomaly: np.ndarray, seed: int = 0) -> dict:
    """Images + a 0/1 label per image (1 = anomalous). The detector is an autoencoder that learns
    NORMAL images only: the labelled images are split 60/20/20 stratified on the label, the
    anomalies of the training part are dropped (and counted in `warnings`), validation and test
    keep both classes and are scored by AUROC of the reconstruction error. Statistics come from the
    normal training images only."""
    X = to_channels_first(X, "image")
    lab = np.asarray(anomaly)
    if lab.ndim != 1 or len(lab) != len(X) or not np.isin(lab, (0, 1)).all():
        raise SystemExit(f"anomaly must be one 0/1 value per image, got shape {lab.shape}")
    if not np.isfinite(X).all():
        raise SystemExit("X contains NaN or infinite values")
    lab = lab.astype(np.int64)
    if min((lab == 0).sum(), (lab == 1).sum()) < 3:
        raise SystemExit("anomaly detection needs both normal and anomalous images (3 of each)")
    tr, va, te = core.stratified_split(lab, "classification", seed)
    dropped = int(lab[tr].sum())
    tr = tr[lab[tr] == 0]
    mu = X[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = core.spread(X[tr], (0, 2, 3), keepdims=True)
    Xs = ((X - mu) / sd).astype(np.float32)
    d = {
        "task": "anomaly", "classes": None, "in_dim": int(X.shape[1]), "out_dim": int(X.shape[1]),
        "kind": "reconstruction", "primary": "auroc", "shape": [int(s) for s in X.shape[1:]], "keys": {},
        "y_raw": {}, "Xnp": {}, "seed": seed,
        "preprocess": {"type": "channels", "layout": "image", "mean": mu.ravel(), "std": sd.ravel()},
        "warnings": [],
    }  # fmt: skip
    d["warnings"].append(  # a stratified split of >= 3 anomalies always puts some in training
        f"{dropped} anomalies in the training split are left out of training "
        "(the detector learns normal images only)"
    )
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k] = d["y" + k] = torch.from_numpy(Xs[i])  # the target is the input
        d["y_raw"][k] = lab[i]
        d["Xnp"][k] = Xs[i].reshape(len(i), -1)
    return d


def build_forecast(series: np.ndarray, lookback: int, horizon: int, seed: int = 0) -> dict:
    """One long series (T,) or (T, C) -> windows (lookback L in, the next `horizon` H steps out).

    Honest split in TIME ORDER: train = the first 60 % of the samples, validation the next 20 %,
    test the last 20 %, with a gap of `horizon` samples between segments, and every window lies
    wholly inside one segment, so no sample is shared by two splits and no evaluation window looks
    at a training target. Per-channel statistics come from the training segment only. The output
    is the H x C future flattened (row-major), a multi-output regression."""
    s = np.asarray(series, dtype=np.float32)
    s = s[:, None] if s.ndim == 1 else s
    if s.ndim != 2 or not np.isfinite(s).all():
        raise SystemExit(f"series must be (T,) or (T, C) and finite, got {s.shape}")
    span, t = lookback + horizon, len(s)
    a, b = int(0.6 * t), int(0.8 * t)
    seg = {"tr": (0, a), "va": (a + horizon, b), "te": (b + horizon, t)}
    if min(hi - lo - span + 1 for lo, hi in seg.values()) < 2:
        raise SystemExit(
            f"series of {t} samples is too short for lookback {lookback} + horizon {horizon} "
            "in three time-ordered segments with gaps: shorten the window or give more data"
        )
    mu, sd = s[:a].mean(0), core.spread(s[:a])
    z = ((s - mu) / sd).astype(np.float32)
    d = {
        "task": "regression", "classes": None, "in_dim": int(s.shape[1]), "seed": seed,
        "kind": "forecast", "primary": "neg_rmse", "out_dim": horizon * s.shape[1],
        "shape": [int(s.shape[1]), lookback], "y_raw": {}, "Xnp": {},
        "info": {"lookback": lookback, "horizon": horizon, "gap": horizon, "samples": t,
                 "segments": {k: [int(v[0]), int(v[1])] for k, v in seg.items()}},
        "preprocess": {"type": "channels", "layout": "forecast", "mean": mu, "std": sd,
                       "lookback": lookback, "horizon": horizon},
    }  # fmt: skip
    xs, ys = {}, {}
    for k, (lo, hi) in seg.items():
        starts = np.arange(lo, hi - span + 1)
        xs[k] = np.stack([z[i : i + lookback].T for i in starts]).astype(np.float32)  # (N, C, L)
        ys[k] = np.stack([s[i + lookback : i + span].ravel() for i in starts])  # (N, H * C)
    d["y_mean"], d["y_std"] = float(ys["tr"].mean()), float(core.spread(ys["tr"], axis=None))
    for k in seg:
        d["X" + k] = torch.from_numpy(np.ascontiguousarray(xs[k]))
        d["y" + k] = torch.from_numpy(((ys[k] - d["y_mean"]) / d["y_std"]).astype(np.float32))
        d["y_raw"][k] = ys[k]
        d["Xnp"][k] = xs[k].reshape(len(xs[k]), -1)
    return d
