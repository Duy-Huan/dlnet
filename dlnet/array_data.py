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

import zipfile

import numpy as np
import torch

try:  # inside the dlnet package
    from . import core
except ImportError:  # inside an exported package (core.py sits next to this file)
    import core

KINDS = ("image", "timeseries", "segmentation", "graph", "ids", "reconstruction")
IGNORE = -100  # label of pixels that do not count (torch CrossEntropyLoss default)


def _open_npz(path: str, need: str):
    """Open a `.npz` archive safely without ever letting `np.load` suggest `allow_pickle=True`
    on a CSV or other non-archive file (BUG-332)."""
    if not zipfile.is_zipfile(path):
        raise SystemExit(
            f"{path}: not a .npz archive ({need}); import CSV or other formats with `dlnet import {path}`"
        )
    return np.load(path, allow_pickle=False)


def load(path: str, x_key: str | None = None, y_key: str | None = None):
    z = _open_npz(path, "need a .npz file with the arrays X and y")
    xk, yk = x_key or "X", y_key or "y"
    missing = [k for k in (xk, yk) if k not in z.files]
    if missing:
        raise SystemExit(f"{path}: arrays {missing} not found (has {z.files}); use --x-key/--y-key")
    X, y = _text(z[xk]), _text(z[yk])
    if "A" in z.files and X.ndim == 3 and z["A"].shape == (X.shape[0], X.shape[1], X.shape[1]):
        X = np.concatenate(
            [X, np.asarray(z["A"])], -1
        )  # graphs: features then adjacency, (G, N, F + N)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]  # a one-column target matrix is a vector
    y = _mask(y)
    if not X.ndim or not y.ndim or len(X) != len(y):
        raise SystemExit(f"{path}: X {X.shape} and y {y.shape} must have one row per sample")
    if y.ndim > 3:
        raise SystemExit(f"{path}: y {y.shape} must be (N,), (N, targets) or, for masks, (N, H, W)")
    return X, y


def load_graph(path: str, x_key: str | None = None, y_key: str | None = None):
    """`load` of a graph file, which must have the adjacency `A` (G, N, N): without it the last node
    features would be read as one."""
    X, y = load(path, x_key, y_key)
    with np.load(path) as z:
        n, a = z[x_key or "X"].shape[:2], z["A"].shape if "A" in z.files else None
    if len(n) < 2 or a != (*n, n[1]):
        want = f"{(*n, n[1])}" if len(n) == 2 else "(G, N, N)"
        raise SystemExit(f"{path}: a graph file needs the adjacency matrices 'A' of shape {want}, "
                         f"{'it has none' if a is None else f'got {a}'}")  # fmt: skip
    return X, y


def _text(a) -> np.ndarray:
    """`a` with byte strings (dtype S: HDF5, C) as text: a label must be writable as JSON."""
    a = np.asarray(a)
    return np.char.decode(a, "utf-8") if a.dtype.kind == "S" else a


def _mask(y: np.ndarray) -> np.ndarray:
    """Masks (N, H, W, 1), the layout of Keras, as (N, H, W)."""
    return y[..., 0] if y.ndim == 4 and y.shape[-1] == 1 else y


def _real(X) -> np.ndarray:
    """A copy of `X` to compute the statistics on and to centre: float32, or float64 for numbers that
    float32 does not hold. The cast to float32 comes after centring: map coordinates (4600000.25) keep
    steps of half a metre in float32 (BUG-137). `inference._numbers` follows the same rule."""
    X = np.asarray(X)
    if X.dtype.kind == "c":
        raise SystemExit("the array holds complex numbers: save the real and the imaginary part as two "
                         "channels, e.g. np.stack([X.real, X.imag], -1)")  # fmt: skip
    return X.astype(np.result_type(X.dtype, np.float32) if X.dtype.kind in "biuf" else np.float32)


def _moments(X: np.ndarray, axis):
    """(mean, `core.spread`) of the training values over `axis`, summed in float64, in the dtype of
    `X`. numpy adds the rows of a (T, C) array one by one: a running float32 sum, whose rounding
    errors grew larger than the signal in long series (BUG-143)."""
    wide = X.astype(np.float64)
    return wide.mean(axis=axis).astype(X.dtype), core.spread(wide, axis).astype(X.dtype)


def load_groups(path: str, key: str | None) -> np.ndarray | None:
    """The array naming the independent unit of each sample (audio: the recording), or None."""
    if not key:
        return None
    z = _open_npz(path, f"need a .npz file with the array {key!r}")
    if key not in z.files:
        raise SystemExit(f"{path}: array {key!r} not found (has {z.files}); use --group-key")
    return _text(z[key])


def split_by_groups(y: np.ndarray, groups: np.ndarray, task: str, seed: int):
    """60/20/20 split of the GROUPS (stratified on each group's majority label), so every group
    stays whole: windows of one recording never straddle train, validation and test."""
    if groups.ndim == 2 and groups.shape[1] == 1:
        groups = groups[:, 0]
    if groups.shape != (len(y),):
        raise SystemExit(f"the group array needs one id per sample ({len(y)},), got {groups.shape}")
    if groups.dtype.kind == "f" and np.isnan(groups).any():
        raise SystemExit(f"the group array has {int(np.isnan(groups).sum())} NaN value(s): give every "
                         "sample the id of its group")  # fmt: skip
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


def _split(y: np.ndarray, task: str, seed: int, groups=None):
    """60/20/20 of the samples, or of the groups when given."""
    if groups is None:
        return core.stratified_split(y, task, seed)
    return split_by_groups(y, np.asarray(groups), task, seed)


def _group_parts(groups, parts) -> dict:
    """The group ids of the rows of every part of the split."""
    ids = np.asarray(groups).reshape(-1)
    return {k: ids[i] for k, i in zip(("tr", "va", "te"), parts, strict=True)}


def kind_of(X: np.ndarray, y: np.ndarray | None = None) -> str | None:
    """Guess the kind from the shapes. (N, S, S) is read as square grey images."""
    y = None if y is None else _mask(y)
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
             "volume": "D, H, W", "video": "T, H, W", "timeseries": "T", "audio": "T"}.get(d.get("kind", ""))  # fmt: skip
    if d.get("kind") == "pointset":  # (N, 3, P): a few "points" (xyz, normal) of many coordinates
        p, dim = d["shape"]
        return None if p > 6 or dim <= p else (
            f"points is (N, {p}, {dim}) and is read as (N, P, D): {p} points with {dim} coordinates. If the "
            f"coordinates come first in your file, (N, D, P) as in PyTorch, save points.transpose(0, 2, 1)")  # fmt: skip
    if names is None:
        return None
    x = "wave" if d["kind"] == "audio" else "X"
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
    return (f"{x} is (N, {was}) and is read as (N, {names}, C): {ch} channels. If the channels come first in "
            f"your file, (N, C, {names}) as in PyTorch, save {x}.transpose({back})")  # fmt: skip


def to_channels_first(X: np.ndarray, kind: str) -> np.ndarray:
    """(N, H, W[, C]) -> (N, C, H, W) or (N, T[, C]) -> (N, C, T), C-CONTIGUOUS, in the dtype of `_real`.

    Contiguity matters: a transposed view kept channels-last strides through fancy indexing, and
    torch 2.15 then crashed (double free / segfault) in multi-threaded convolution backward on
    3-channel images. See tests/test_regression.py.
    """
    X = _real(X)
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


def _standardised(X: np.ndarray, mu, sd) -> np.ndarray:
    """(X - mu) / sd as float32. `X`, a copy made by `_real`, is overwritten (no second float64 array)."""
    X -= mu
    X /= sd
    return X.astype(np.float32, copy=False)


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
    tr, va, te = _split(y, task, seed, groups)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few samples ({len(y)}) for a 60/20/20 split")
    axes = (0, *range(2, X.ndim))
    mu = X[tr].mean(axis=axes, keepdims=True)
    sd = core.spread(X[tr], axes, keepdims=True)
    Xs = _standardised(X, mu, sd)
    d = {
        "task": task, "classes": classes, "in_dim": int(X.shape[1]), "seed": seed, "kind": kind,
        "shape": [int(s) for s in X.shape[1:]], "y_raw": {}, "Xnp": {},
        "preprocess": {"type": "channels", "layout": layout, "mean": mu.ravel(), "std": sd.ravel()},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = _group_parts(groups, (tr, va, te))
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
            counts = np.bincount(y[tr], minlength=len(classes))
            d["primary"] = "accuracy" if counts.min() / counts.max() > 0.3 else "balanced_accuracy"
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k] = torch.from_numpy(Xs[i])
        d["y" + k] = torch.from_numpy(yt[i])
        d["y_raw"][k] = y[i]
        d["Xnp"][k] = Xs[i].reshape(len(i), -1)  # flattened view for the classical baselines
    return d


def build_segmentation(X: np.ndarray, y: np.ndarray, seed: int = 0, groups=None) -> dict:
    """Images + per-pixel masks. Whole IMAGES (whole `groups` of them, when given) are split 60/20/20,
    so no pixel of a validation or test image is seen in training. Standardised per channel with TRAIN statistics."""
    X = to_channels_first(X, "image")
    if y.shape != (X.shape[0], *X.shape[2:]):
        raise SystemExit(f"masks {y.shape} must be (N, H, W) matching the images {X.shape}")
    if not np.isfinite(X).all():
        raise SystemExit("X contains NaN or infinite values; clean the data first")
    if y.dtype.kind == "f" and (y[np.isfinite(y)] % 1).any():
        raise SystemExit("a mask holds the class number of every pixel, a whole number")
    y = np.where(np.isfinite(y), y, IGNORE).astype(np.int64)
    classes = np.unique(y[y >= 0])
    if groups is None:
        perm = np.random.default_rng(seed).permutation(len(X))
        a, b = int(0.6 * len(X)), int(0.8 * len(X))
        tr, va, te = perm[:a], perm[a:b], perm[b:]
    else:  # masks have no class to stratify on
        tr, va, te = split_by_groups(np.zeros(len(X)), np.asarray(groups), "regression", seed)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few images ({len(X)}) for a 60/20/20 split")
    if len(classes) < 2:
        what = (
            f"only one class ({classes[0]})" if len(classes) else "no labelled pixel (all negative)"
        )
        raise ValueError(f"the masks have {what}; a model needs at least two classes")
    lut = np.full(int(classes.max()) + 1, IGNORE, dtype=np.int64)
    lut[classes] = np.arange(len(classes))
    yi = np.where(y >= 0, lut[np.clip(y, 0, None)], IGNORE)
    mu = X[tr].mean(axis=(0, 2, 3), keepdims=True)
    sd = core.spread(X[tr], (0, 2, 3), keepdims=True)
    Xs = _standardised(X, mu, sd)
    d = {
        "task": "classification", "classes": classes.tolist(), "in_dim": int(X.shape[1]),
        "out_dim": len(classes), "seed": seed, "kind": "segmentation", "primary": "miou",
        "shape": [int(s) for s in X.shape[1:]], "y_raw": {}, "Xnp": {},
        "preprocess": {"type": "channels", "layout": "image", "mean": mu.ravel(), "std": sd.ravel()},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = _group_parts(groups, (tr, va, te))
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
    if kind == "segmentation":
        return build_segmentation(X, y, seed, groups)
    if kind == "graph":
        return build_graph(X, y, task, seed, groups)
    if kind == "ids":
        return build_ids(X, y, task, seed, groups)
    if kind == "reconstruction":
        return build_reconstruction(X, seed)
    return build(X, y, kind, task, seed, groups)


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


def build_graph(Xp: np.ndarray, y: np.ndarray, task: str, seed: int = 0, groups=None) -> dict:
    """Graph-level prediction. Xp (G, N, F + N): features then adjacency. Whole graphs (whole `groups`
    of them, when given) are split 60/20/20."""
    if Xp.ndim != 3 or Xp.shape[2] <= Xp.shape[1]:
        raise SystemExit(f"packed graphs must be (G, N, F + N) with F >= 1, got {Xp.shape}")
    n = Xp.shape[1]
    f = Xp.shape[2] - n
    Xp = _real(Xp)
    if not np.isfinite(Xp).all():
        raise SystemExit("graphs contain NaN or infinite values")
    yt, classes = core.encode_target(y, task)
    tr, va, te = _split(yt, task, seed, groups)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few graphs ({len(y)}) for a 60/20/20 split")
    mu, sd = _moments(Xp[tr][..., :f], (0, 1))  # node features only; adjacency untouched
    Xp[..., :f] = (Xp[..., :f] - mu) / sd
    Xs = Xp.astype(np.float32, copy=False)
    stats = graph_stats(Xs)
    sm, ss = stats[tr].mean(0), core.spread(stats[tr])
    return _finish(
        {
            "kind": "graph",
            "shape": [n, f + n],
            "in_dim": f,
            "preprocess": {"type": "graph", "features": f, "mean": mu, "std": sd},
            **({} if groups is None else {"groups": _group_parts(groups, (tr, va, te))}),
        },
        Xs,
        (stats - sm) / ss,
        yt,
        classes,
        y,
        task,
        (tr, va, te),
    )


def build_ids(ids: np.ndarray, y: np.ndarray, task: str, seed: int = 0, groups=None) -> dict:
    """Interactions of categorical fields (user, item, ...) -> a label or a number. ids (N, F) integers.
    `groups` (the session or user of each row): the split keeps every group whole."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise SystemExit("ids must be a (N, F) array of non-negative integers")
    cards = [
        int(ids[:, j].max()) + 1 for j in range(ids.shape[1])
    ]  # all rows: unseen-in-train ids keep their initial embedding
    yt, classes = core.encode_target(y, task)
    tr, va, te = _split(yt, task, seed, groups)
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
            **({} if groups is None else {"groups": _group_parts(groups, (tr, va, te))}),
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
        text = doc.decode("utf-8") if isinstance(doc, bytes) else str(doc)
        ids = [index.get(c, UNK) for c in text[:max_len]]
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
    tr, va, te = _split(yt, task, seed, groups)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few documents ({len(yt)}) for a 60/20/20 split")
    if char:
        count: dict = {}
        for doc in X[tr]:
            for c in str(doc):
                count[c] = count.get(c, 0) + 1
        ranked = sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[: max_vocab - 2]
        vocab = [c for c, _ in ranked]
        ids = encode_text(X, vocab, max_len)
        # the size of the embedding, not its content, counts the characters of ALL documents: every split
        # of --cv-splits trains the same network
        n_vocab = min(len(set().union(*map(str, X))), max_vocab - 2) + 2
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
        d["groups"] = _group_parts(groups, (tr, va, te))
    return _finish(d, ids, flat, yt, classes, y, task, (tr, va, te))


def build_points(X, y, task: str, seed: int = 0, groups=None) -> dict:
    """Sets of points (N, P, D): no order, no grid. The split is made over `groups` (the object each
    set was sampled from) when given. Every coordinate is standardised with TRAINING statistics over
    all points of all training sets. The classical baselines read order-free statistics of each set
    (mean, std, min, max of every coordinate), so a permutation of the points changes nothing."""
    X = _real(X)
    if X.ndim != 3:
        raise SystemExit(
            f"points must be (N, P, D): sets of P points with D coordinates, got {X.shape}"
        )
    if not np.isfinite(X).all():
        raise SystemExit("points contain NaN or infinite values")
    yt, classes = core.encode_target(y, task)
    tr, va, te = _split(yt, task, seed, groups)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"too few sets ({len(yt)}) for a 60/20/20 split")
    mu, sd = _moments(X[tr], (0, 1))
    Xs = _standardised(X, mu, sd)
    flat = np.concatenate([Xs.mean(1), Xs.std(1), Xs.min(1), Xs.max(1)], axis=1).astype(
        np.float32
    )  # order-free summary of every set
    d = {
        "kind": "pointset", "shape": [int(X.shape[1]), int(X.shape[2])], "in_dim": int(X.shape[2]),
        "preprocess": {"type": "channels", "layout": "points", "mean": mu, "std": sd},
    }  # fmt: skip
    if groups is not None:
        d["groups"] = _group_parts(groups, (tr, va, te))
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
        counts = np.bincount(yt[tr], minlength=len(classes))
        d["primary"] = "accuracy" if counts.min() / counts.max() > 0.3 else "balanced_accuracy"
    for k, i in zip(("tr", "va", "te"), (tr, va, te), strict=True):
        d["X" + k], d["y" + k] = torch.from_numpy(X[i]), torch.from_numpy(tt[i])
        d["y_raw"][k], d["Xnp"][k] = yt[i], flat[i]
    return d


# ------------------------------------------------------------------------- reconstruction


def load_x(path: str, x_key: str | None = None):
    """Images or series only (no labels): .npz with X or series."""
    xk = x_key or "X"
    z = _open_npz(path, f"need a .npz file with the array {xk!r}")
    if xk not in z.files:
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
    Xs = _standardised(X, mu, sd)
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
    Xs = _standardised(X, mu, sd)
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
    at a training target. Per-channel statistics come from the training segment only, for the
    inputs and for the targets. The output is the H x C future flattened (row-major), a multi-output
    regression; one step of one channel is a plain regression, y (N,)."""
    s = _real(series)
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
    mu, sd = _moments(s[:a], 0)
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
    # every channel has its own level and unit: the mean and spread of its training targets, repeated
    # for the H steps (one pair for all channels hid them behind the distance between them, BUG-136)
    my, sy = _moments(ys["tr"].reshape(-1, horizon, s.shape[1]), (0, 1))
    if d["out_dim"] == 1:
        ys = {k: v[:, 0] for k, v in ys.items()}
    if s.shape[1] == 1:
        d["y_mean"], d["y_std"] = float(my[0]), float(sy[0])
    else:
        d["y_mean"], d["y_std"] = np.tile(my, horizon), np.tile(sy, horizon)
    for k in seg:
        d["X" + k] = torch.from_numpy(np.ascontiguousarray(xs[k]))
        d["y" + k] = torch.from_numpy(((ys[k] - d["y_mean"]) / d["y_std"]).astype(np.float32))
        d["y_raw"][k] = ys[k]
        d["Xnp"][k] = xs[k].reshape(len(xs[k]), -1)
    return d
