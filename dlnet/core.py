"""Shared data and training utilities (numpy + torch + pandas only).

This file is copied verbatim into every exported baseline package.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:  # inside the dlnet package: epochs count against a work budget (dlnet/clock.py)
    from .clock import spend as _spend
except ImportError:  # inside an exported package there is no budget

    def _spend(_epochs):
        return None


try:  # MLflow tracking (dlnet/mlflow_log.py, copied next to this file in an exported package)
    from . import mlflow_log as _mlflow
except ImportError:  # an exported package
    try:
        import mlflow_log as _mlflow
    except ImportError:  # a package exported before MLflow tracking existed
        _mlflow = None


# --------------------------------------------------------------------------- data


def target_names(target: str) -> list[str]:
    """`--target a,b` names several target columns; a single name stays a single target."""
    return [t.strip() for t in str(target).split(",") if t.strip()] or [str(target)]


def load_csv(path: str, target: str, warnings: list | None = None):
    """Features (float32, NaN kept for TRAIN-median imputation), labels, column names.

    A text column whose values are almost all numbers (>= 90 %) is read as numbers, the rest
    becoming missing: one-hot encoding it would turn every distinct number into a column (a
    50-row file gave 133 columns and test accuracy 0.54 instead of 0.95, audit S6). Warnings are
    printed and appended to `warnings`."""
    import pandas as pd

    def warn(msg):
        print(f"[load] {msg}")
        if warnings is not None:
            warnings.append(msg)

    df = read_table(path)
    targets = target_names(target)  # "a,b" = several targets (multi-output regression)
    for t in targets:
        if t not in df.columns:
            import difflib

            cols = [str(c) for c in df.columns]
            close = [c for c in cols if c.lower() == t.lower()] or difflib.get_close_matches(
                t, cols, n=3
            )
            hint = f"; did you mean {close}?" if close else ""
            raise SystemExit(
                f"--target {t!r} is not a column of {path}{hint} Columns: {list(df.columns)}"
            )
    df = df.dropna(subset=targets)  # a row without a label cannot be used
    comma = "decimal" in table_format(path)
    if len(targets) == 1 and not pd.api.types.is_numeric_dtype(df[targets[0]]):
        num = _to_numbers(df[targets[0]], comma)
        ok = num.notna()
        if 0.9 <= ok.mean() < 1:
            text = f"target {targets[0]!r}: {int((~ok).sum())} row(s) hold {sorted(set(df[targets[0]][~ok]))[:5]}"
            if (num[ok] % 1 != 0).any():  # a quantity: these rows have no label
                warn(f"{text}, not a number; they are left out")
                df = df[ok].assign(**{targets[0]: num[ok]})
            else:
                warn(f"{text} beside whole numbers: read as a class of its own; empty those cells "
                     "if they mean that there is no label")  # fmt: skip
    y = df[targets[0]].to_numpy() if len(targets) == 1 else df[targets].to_numpy(np.float32)
    feats = df.drop(columns=targets)
    if not len(feats.columns):
        raise ValueError(
            f"{path} has no column besides the target: there is nothing to predict from"
        )
    text_cols = [c for c in feats.columns if not pd.api.types.is_numeric_dtype(feats[c])
                 and not pd.api.types.is_bool_dtype(feats[c])]  # fmt: skip
    for c in text_cols:
        num = _to_numbers(feats[c], comma)
        n, ok = int(feats[c].notna().sum()), int(num.notna().sum())
        if n and ok / n >= 0.9:
            warn(
                f"column {c!r} is numeric with {n - ok} non-numeric value(s); those are treated as missing"
            )
            feats[c] = num
        elif feats[c].nunique() > 50:
            warn(f"column {c!r} has {feats[c].nunique()} distinct text values: one-hot encoding adds as many "
                 "columns; drop or encode it yourself if it is an identifier or free text")  # fmt: skip
    for c in feats.columns:
        if (
            feats[c].dtype.kind in "iuf"
            and feats[c].std() < 1e-5 * abs(feats[c].mean())
            and feats[c].nunique() > 1
        ):
            warn(f"column {c!r} only changes in the last digits of a large number (32-bit numbers keep about 7): "
                 "subtract a constant from it first")  # fmt: skip
    X = pd.get_dummies(feats)
    X = X.apply(pd.to_numeric, errors="coerce").astype("float32")
    # Missing features stay NaN here; prepare() imputes with TRAIN medians (no test leakage).
    # An infinite cell is a missing value too: it would poison scalers and distances downstream.
    inf = _no_number(X.to_numpy(dtype=np.float32))
    for j in np.flatnonzero(inf.any(axis=0)):
        warn(
            f"column {X.columns[j]!r} has {int(inf[:, j].sum())} infinite value(s); "
            "those are treated as missing"
        )
    X = X.mask(inf)
    return X.to_numpy(dtype=np.float32), y, list(X.columns)


def _no_number(X: np.ndarray) -> np.ndarray:
    """Cells that are infinite, or +/-3.4028235e38: the largest float32, which raster files write where
    there is no data. It becomes infinite as soon as a column is scaled (BUG-130)."""
    return np.abs(X) >= np.finfo(np.float32).max


def table_format(path) -> dict:
    """How the table in `path` is written: the arguments of `pandas.read_csv` that differ from the
    defaults. The separator (comma, tab, semicolon, bar) is the one the header has most of; decimal commas
    are only looked for without a comma as separator; a spreadsheet's "Unicode text" is UTF-16."""
    with open(path, "rb") as f:
        start = f.read(1 << 16)
        if start.count(b"\n") < 2:  # thousands of columns
            start += f.read(1 << 22)
    wide = start[:2] in (b"\xff\xfe", b"\xfe\xff")
    text = start.decode("utf-16" if wide else "utf-8", "replace")
    lines = [ln for ln in text.splitlines() if ln.strip()] or [""]
    header = re.sub(r'"[^"]*"', "", lines[0])
    sep = max("\t,;|" if str(path).lower().endswith(".tsv") else ",\t;|", key=header.count)
    out = {} if sep == "," else {"sep": sep}
    if out:
        cells = [c.strip(' "') for ln in lines[1:] for c in ln.split(sep)]
        if any(re.fullmatch(r"[+-]?\d+,\d+([eE][+-]?\d+)?", c) for c in cells) and not any(
            re.fullmatch(r"[+-]?\d+\.\d+([eE][+-]?\d+)?", c) for c in cells
        ):
            out["decimal"] = ","
    return {**out, "encoding": "utf-16"} if wide else out


def read_table(path, **kw):
    """The table in `path` as a DataFrame, in the format `table_format` finds."""
    import pandas as pd

    try:  # low_memory reads a long column in pieces, and can give one column numbers AND text
        return pd.read_csv(path, low_memory=False, **table_format(path), **kw)
    except UnicodeDecodeError as e:
        raise ValueError(
            f"{path} is not UTF-8 text: save it as `CSV UTF-8` in the spreadsheet program ({e})"
        ) from None


def _to_numbers(col, comma: bool):
    """A column as numbers, a cell that is not one becoming missing. pandas leaves the whole column as
    text for one such cell: true/false, and the decimal commas of the others, are still to be read."""
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(col):
        if comma:
            col = col.map(lambda v: v.replace(",", ".") if isinstance(v, str) else v)
        col = col.map(lambda v: {"true": 1, "false": 0}.get(str(v).strip().lower(), v))
    return pd.to_numeric(col, errors="coerce")


def load_features(path: str, columns: list, target: str | None = None) -> np.ndarray:
    """Features of a NEW table in the column layout of training (predict.py).

    What a column is was decided by the TRAINING file, so it is read from `columns`, never from the
    values of this file, which can be a few rows (BUG-089): a name in `columns` is a number, a name
    that starts the names of one-hot columns is a category (its text is compared as written). A cell
    that is not a number, and a column that is not in the file, stay missing: they are imputed with
    the TRAIN median. What was not usable is printed."""
    skip = target_names(target) if target else []
    header = [str(c) for c in read_table(path, nrows=0).columns if str(c) not in skip]
    owner = {}  # one-hot column -> the column of the file it comes from
    for name in columns:
        bases = [c for c in header if c not in columns and name.startswith(f"{c}_")]
        if name not in header and bases:
            owner[name] = max(bases, key=len)
    absent = [c for c in columns if c not in header and c not in owner]
    if len(absent) == len(columns):
        raise SystemExit(f"{path} has none of the columns the model was trained on: "
                         f"{', '.join(columns[:20])}. Its first line is: {', '.join(header[:20])}")  # fmt: skip
    if absent:
        print(f"[load] no column {', '.join(absent[:20])}: filled with the training median")
    df = read_table(path, dtype=dict.fromkeys(owner.values(), str))
    comma = "decimal" in table_format(path)
    X = np.full((len(df), len(columns)), np.nan, dtype=np.float32)
    for j, name in enumerate(columns):
        if name in owner:
            X[:, j] = df[owner[name]] == name[len(owner[name]) + 1 :]
        elif name in header:
            num = _to_numbers(df[name], comma)
            X[:, j] = num.to_numpy(dtype=np.float32, na_value=np.nan)
            if bad := int(df[name].notna().sum() - num.notna().sum()):
                print(
                    f"[load] column {name!r}: {bad} value(s) that are not numbers are treated as missing"
                )
    for base in dict.fromkeys(owner.values()):
        known = {name[len(base) + 1 :] for name, of in owner.items() if of == base}
        if new := sorted(set(df[base].dropna()) - known):
            print(f"[load] column {base!r}: the training data did not have {new[:10]}")
    X[_no_number(X)] = np.nan  # as in load_csv
    return X


def _whole(y: np.ndarray) -> bool:
    """Whole numbers? Five levels of 1e-9 are not: `allclose` takes them all for 0."""
    r = np.round(y)
    return y.dtype.kind in "iu" or bool(np.allclose(y, r) and (r.any() or not y.any()))


def detect_task(y: np.ndarray, labels: bool = False) -> str:
    """classification | regression, guessed from the targets.

    Strings and booleans are classes; whole numbers with at most 20 distinct values are classes.
    `labels=True` (image, series, graph, ids files, whose `y` is normally a label array): an
    INTEGER-typed y holding the consecutive codes 0..K-1 or 1..K, every one at least twice, is a
    label set of any size. Without it the 37 breeds of Oxford-IIIT Pet were silently fitted as a
    regression (agent.md 9.10). Still ambiguous cases get a warning from `task_note`.
    Several columns (K > 1): all 0/1 = `multilabel`, anything else a multi-output `regression`."""
    if y.ndim == 2:
        binary = y.dtype.kind in "biu" or np.isin(y, (0, 1)).all()
        return "multilabel" if binary and np.isin(y, (0, 1)).all() else "regression"
    if y.dtype.kind in "OSUb":
        return "classification"
    integer_like = _whole(y)
    values, counts = np.unique(y, return_counts=True)
    if integer_like and len(values) <= 20:
        return "classification"
    consecutive = values[0] in (0, 1) and values[-1] - values[0] + 1 == len(values)
    if labels and y.dtype.kind in "iu" and counts.min() >= 2 and consecutive:
        return "classification"
    return "regression"


def task_note(y: np.ndarray, task: str) -> str | None:
    """Warning for a guessed task that could as well be the other one (whole numbers, many values;
    one-hot rows)."""
    if task == "multilabel" and y.shape[1] > 1 and (y.sum(axis=1) == 1).all():
        return ("every row of the target has exactly one 1 and was read as multilabel; if these are one-hot "
                "classes, save the class numbers instead (y.argmax(1))")  # fmt: skip
    if task == "multilabel" or y.ndim == 2 or y.dtype.kind in "OSUb" or not _whole(y):
        return None
    k = len(np.unique(y))
    if k <= 20 or k > len(y) // 2:
        return None
    other = "regression" if task == "classification" else "classification"
    return (f"the target holds {k} distinct whole numbers and was read as {task}; "
            f"if it is a {other} target, run again with --task {other}")  # fmt: skip


def encode_target(y: np.ndarray, task: str):
    """(targets for the loss, class names or None); refuses targets nothing can be learned from."""
    if y.dtype.kind == "f" and not np.isfinite(y).all():
        bad = np.argwhere(~np.isfinite(y))
        what = "1 value that is" if len(bad) == 1 else f"{len(bad)} values that are"
        raise ValueError(
            f"the target has {what} NaN or infinite, the first in sample {bad[0][0] + 1}: "
            "remove those samples or give them a label"
        )
    if task == "classification":
        classes, yi = np.unique(y, return_inverse=True)
        if len(classes) == 1:
            raise ValueError(
                f"every sample has the same label ({classes[0]}); a model needs at least two classes"
            )
        return yi.astype(np.int64), classes.tolist()
    if task == "multilabel":
        return y.astype(np.float32), list(range(y.shape[1]))
    return y.astype(np.float32), None


_FIXED_TEST = None  # seed of the shared held-out test set, set by `fixed_test`
FIXED_TEST_USED = 0  # how many splits honoured it (a plugin with its own splitter does not)


@contextlib.contextmanager
def fixed_test(seed: int):
    """Inside this block `stratified_split` keeps the test rows of the split made with `seed` and
    re-splits only the other rows into train / validation (cross-fold test sets must not overlap
    the rows architecture, hyperparameters and epochs are selected on)."""
    global _FIXED_TEST
    old, _FIXED_TEST = _FIXED_TEST, seed
    try:
        yield
    finally:
        _FIXED_TEST = old


_SPLITS: list | None = None  # the splits made inside `recorded_splits`


@contextlib.contextmanager
def recorded_splits():
    """Collects the (train, val, test) rows of every `stratified_split` made inside the block."""
    global _SPLITS
    old, _SPLITS = _SPLITS, []
    try:
        yield _SPLITS
    finally:
        _SPLITS = old


def stratified_split(y: np.ndarray, task: str, seed: int, frac=(0.6, 0.2, 0.2), honor_fixed=True):
    parts = _stratified_split(y, task, seed, frac, honor_fixed)
    if _SPLITS is not None:
        _SPLITS.append(parts)
    return parts


def _stratified_split(y: np.ndarray, task: str, seed: int, frac, honor_fixed):
    global FIXED_TEST_USED
    if honor_fixed and _FIXED_TEST is not None and seed != _FIXED_TEST:
        FIXED_TEST_USED += 1
        te = _stratified_split(y, task, _FIXED_TEST, frac, honor_fixed=False)[2]
        rest = np.setdiff1d(np.arange(len(y)), te)
        w = frac[0] / (frac[0] + frac[1])
        a, b = _split_two(y[rest], task, seed, w)
        return rest[a], rest[b], te
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    groups = [idx[y == c] for c in np.unique(y)] if task == "classification" else [idx]
    tr, va, te = [], [], []
    for g in groups:
        g = rng.permutation(g)
        a = int(len(g) * frac[0])
        b = a + int(len(g) * frac[1])
        if len(g) >= 3:  # every group with >= 3 members is present in every split
            a = max(a, 1)
            b = min(max(b, a + 1), len(g) - 1)
        tr += list(g[:a])
        va += list(g[a:b])
        te += list(g[b:])
    return np.array(tr), np.array(va), np.array(te)


def _split_two(y: np.ndarray, task: str, seed: int, w: float):
    """Stratified train / validation split (fraction `w` for train) of the rows left after the test set."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    groups = [idx[y == c] for c in np.unique(y)] if task == "classification" else [idx]
    tr, va = [], []
    for g in groups:
        g = rng.permutation(g)
        a = int(len(g) * w)
        if len(g) >= 2:
            a = min(max(a, 1), len(g) - 1)
        tr += list(g[:a])
        va += list(g[a:])
    return np.array(tr), np.array(va)


LEFT_OUT = (
    1e12  # the divisor of a table column that never changes in the training rows: it becomes 0
)


def _std(X: np.ndarray, axis, mean: np.ndarray) -> np.ndarray:
    """Standard deviation in float64 around `mean` (float64, kept dimensions), a block of rows at a
    time: `X.std(dtype=np.float64)` makes a float64 copy of a whole image set."""
    axes = tuple(range(X.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    step = max(1, 2**22 * len(X) // max(X.size, 1)) if 0 in axes else max(len(X), 1)
    total = np.zeros(mean.shape)
    for i in range(0, len(X), step):
        total += np.square(X[i : i + step] - mean).sum(axis=axes, keepdims=True)
    return np.sqrt(total / math.prod(X.shape[a] for a in axes))


def spread(X: np.ndarray, axis=0, keepdims: bool = False, constant: float = 1.0) -> np.ndarray:
    """Standard deviation of the TRAINING values: the divisor of a standardised input.

    A column that never changes there has none. Divided by the 1e-6 that guards the division, a category
    or a value that only other rows have became an input of a million, and one such row ruined the score
    of every network (BUG-095). It gets `constant`: 1 keeps the unit of the data (the rule of
    scikit-learn's StandardScaler). Rounding noise around a constant counts as no change. The 1e-6 is
    not added to a small deviation: a column in farad or metre (1e-9) vanished behind it (BUG-096).
    The sums run in float64: numpy adds the rows of a float32 table one by one in float32, and from
    about 100000 rows on a column with a large level had a wrong mean and deviation (BUG-143)."""
    kind = X.dtype if X.dtype.kind == "f" else np.dtype(np.float64)
    mean = X.mean(axis=axis, keepdims=True, dtype=np.float64)
    sd, mean = _std(X, axis, mean), np.abs(mean)
    if not keepdims:
        sd, mean = (a.squeeze(axis) for a in (sd, mean))
    still = X.max(axis=axis, keepdims=keepdims) == X.min(axis=axis, keepdims=keepdims)
    still = still | (sd <= 8 * np.finfo(kind).eps * mean)
    sd = np.where(sd < 1e-3, sd, sd + 1e-6)
    return np.where(still, constant, sd).astype(kind)


def target_note(d: dict) -> str | None:
    """Warning for a quantity whose unit hides it: too small for the tables, or the last digits of a
    large number."""
    if d.get("y_std") is None:
        return None
    mu, sd = np.atleast_1d(d["y_mean"]), np.atleast_1d(d["y_std"])
    if (sd < 1e-5 * np.abs(mu)).any():
        return ("the target only changes in the last digits of a large number (the network works with 32-bit "
                "numbers, about 7 digits): subtract a constant from it first")  # fmt: skip
    if sd.max() < 1e-3:
        return (f"the target changes by about {sd.max():.0e}: tables and plots show scores with 4 decimals, so "
                "save it in a smaller unit (nF instead of F)")  # fmt: skip
    return None


def prepare(X, y, task: str, seed: int = 0, split=None) -> dict:
    """Split 60/20/20 (or use an explicit `split=(tr, va, te)`), standardise with train statistics, return tensors."""
    y, classes = encode_target(y, task)
    tr, va, te = stratified_split(y, task, seed) if split is None else split
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(
            f"too few samples ({len(y)}) for a 60/20/20 split: "
            f"train={len(tr)} val={len(va)} test={len(te)}"
        )
    X = X.astype(np.float32, copy=True)
    med = np.nanmedian(X[tr], axis=0)  # impute with TRAIN medians only
    med = np.where(np.isnan(med), 0.0, med)
    bad = np.isnan(X)
    X[bad] = np.take(med, np.nonzero(bad)[1])
    # nothing can be learned from a column that never changes in the training rows: it is left out, as
    # the linear models and the trees of the reference do
    mu = X[tr].mean(0, dtype=np.float64).astype(np.float32)  # float64: see `spread` (BUG-143)
    sd = spread(X[tr], constant=LEFT_OUT)
    with np.errstate(over="ignore"):
        Xs = ((X - mu) / sd).astype(np.float32)
    over = ~np.isfinite(Xs)  # a number so large that it is infinite in the unit of the column
    Xs[over] = np.take((med - mu) / sd, np.nonzero(over)[1])
    d = {"task": task, "classes": classes, "in_dim": X.shape[1], "seed": seed,
         "preprocess": {"type": "table", "median": med, "mean": mu, "std": sd}}  # fmt: skip
    if over.any():
        note = (
            f"{int(over.sum())} value(s) are too large for the scale of their column in the "
            "training rows; those are treated as missing"
        )
        d["warnings"] = [note]
        print(f"[load] {note}")
    if task == "multilabel":
        d["y_raw"] = {k: y[i].astype(np.int64) for k, i in zip(("tr", "va", "te"), (tr, va, te))}
        d["out_dim"] = y.shape[1]
        yt = y
    elif task == "regression":
        d["y_raw"] = {k: y[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
        if y.ndim == 2 and y.shape[1] > 1:  # multi-output: each target standardised on its own
            d["y_mean"] = y[tr].mean(0, dtype=np.float64).tolist()
            d["y_std"] = spread(y[tr]).tolist()
            d["out_dim"] = y.shape[1]
        else:
            y = y.reshape(len(y))
            d["y_raw"] = {k: y[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
            d["y_mean"] = float(y[tr].mean(dtype=np.float64))
            d["y_std"] = float(spread(y[tr]))
            d["out_dim"] = 1
        yt = ((y - np.asarray(d["y_mean"])) / np.asarray(d["y_std"])).astype(np.float32)
    else:
        yt = y
        d["out_dim"] = len(classes)
        d["y_raw"] = {k: y[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
    for k, i in zip(("tr", "va", "te"), (tr, va, te)):
        d["X" + k] = torch.from_numpy(Xs[i])
        d["y" + k] = torch.from_numpy(yt[i])
    d["Xnp"] = {k: Xs[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
    d["split"] = {"unit": "row", "train": tr, "val": va, "test": te}
    balance = 1.0
    if (
        task == "classification"
    ):  # minlength: a class without training rows counts, whatever its code
        counts = np.bincount(y[tr], minlength=len(classes))
        balance = counts.min() / counts.max()
    d["primary"] = (
        "neg_rmse"
        if task == "regression"
        else "f1_macro"
        if task == "multilabel"
        else ("accuracy" if balance > 0.3 else "balanced_accuracy")
    )
    return d


def _ssim(t: np.ndarray, p: np.ndarray, win: int = 7) -> float:
    """Mean SSIM over every band of every image (Wang et al. 2004; uniform 7x7 window, data range 1)."""
    a = torch.from_numpy(np.ascontiguousarray(t, dtype=np.float64)).reshape(-1, 1, *t.shape[-2:])
    b = torch.from_numpy(np.ascontiguousarray(p, dtype=np.float64)).reshape(-1, 1, *p.shape[-2:])
    w = min(win, *t.shape[-2:])
    f = lambda x: nn.functional.avg_pool2d(x, w, 1)
    ma, mb = f(a), f(b)
    va, vb, cov = f(a * a) - ma**2, f(b * b) - mb**2, f(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma**2 + mb**2 + c1) * (va + vb + c2))
    return float(s.mean())


def _uiqi(t: np.ndarray, p: np.ndarray, win: int = 8) -> float:
    """Universal image quality index, mean over every band of every image (Wang and Bovik, IEEE Signal
    Processing Letters 9(3), 2002): Q = 4 cov(x, y) mx my / ((var x + var y) (mx^2 + my^2)) in 8x8
    windows moved pixel by pixel. As in the authors' `img_qi.m`, a window without variance in both
    images counts its luminance part 2 mx my / (mx^2 + my^2) only, and 1 when it is black in both."""
    a = torch.from_numpy(np.ascontiguousarray(t, dtype=np.float64)).reshape(-1, 1, *t.shape[-2:])
    b = torch.from_numpy(np.ascontiguousarray(p, dtype=np.float64)).reshape(-1, 1, *p.shape[-2:])
    w = min(win, *t.shape[-2:])
    f = lambda x: nn.functional.avg_pool2d(x, w, 1)
    ma, mb = f(a), f(b)
    level = ma**2 + mb**2
    var, cov = f(a * a) + f(b * b) - level, f(a * b) - ma * mb
    dark = level == 0
    flat = var <= 1e-12 * level  # rounding of the two sums, not a variance
    light = torch.where(dark, 1.0, 2 * ma * mb / torch.where(dark, 1.0, level))
    return float(torch.where(flat, light, light * 2 * cov / torch.where(flat, 1.0, var)).mean())


def sr_metrics(y_true, y_pred, scale: int = 1) -> dict:
    """Super-resolution metrics on (N, bands, H, W) scaled to [0, 1]: MPSNR (mean over bands of the
    PSNR with peak 1, the error pooled over all images: the score), MSSIM, SAM (mean spectral angle,
    degrees), ERGAS (Wald 2000), RMSE and UIQI (Wang and Bovik 2002).

    `psnr_image` and `ssim_image` are the mean over the images of the value of each image, as most
    super-resolution papers average. The mean of the logarithms is never below the logarithm of the
    mean error, so `psnr_image` >= `psnr`. Every image has the same size, so the mean SSIM over all
    windows is the mean over the images already: `ssim_image` = `ssim`."""
    t, p = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    ssim, m = _ssim(t, p), sr_errors(t, p, scale)
    return {"psnr": m["psnr"], "ssim": ssim, "sam": m["sam"], "ergas": m["ergas"], "rmse": m["rmse"],
            "psnr_image": m["psnr_image"], "ssim_image": ssim, "uiqi": _uiqi(t, p), "score": m["psnr"]}  # fmt: skip


def sr_errors(t: np.ndarray, p: np.ndarray, scale: int = 1) -> dict:
    """The metrics of `sr_metrics` that need no windows: fast enough for every picture of a run."""
    mse_i = ((t - p) ** 2).mean(axis=(2, 3))  # (images, bands)
    mse_b = mse_i.mean(0)
    psnr = float(np.mean(10 * np.log10(1.0 / np.maximum(mse_b, 1e-12))))
    nt, np_ = np.linalg.norm(t, axis=1), np.linalg.norm(p, axis=1)
    ok = (nt > 0) & (np_ > 0)
    cos = np.clip((t * p).sum(1)[ok] / (nt[ok] * np_[ok]), -1.0, 1.0)
    sam = float(np.degrees(np.arccos(cos)).mean()) if ok.any() else 0.0
    mu_b = t.mean(axis=(0, 2, 3))
    ergas = float(100.0 / scale * np.sqrt(np.mean(mse_b / np.maximum(mu_b**2, 1e-12))))
    per_image = float(np.mean(10 * np.log10(1.0 / np.maximum(mse_i, 1e-12))))
    return {"psnr": psnr, "sam": sam, "ergas": ergas, "rmse": float(np.sqrt(mse_b.mean())),
            "psnr_image": per_image}  # fmt: skip


def anomaly_metrics(y_true, score, primary: str = "auroc") -> dict:
    """AUROC (rank statistic, ties count half: Mann-Whitney U / (n_pos n_neg)) and average
    precision of the scores against 0/1 labels: sum over the distinct scores of the recall gained there
    times the precision there, so equal scores count together, whatever the order of the rows (as
    scikit-learn's average_precision_score)."""
    y, s = np.asarray(y_true).astype(bool), np.asarray(score, dtype=np.float64)
    if not np.isfinite(s).all():
        return {"auroc": float("nan"), "average_precision": float("nan"), "score": float("nan")}
    n1, n0 = int(y.sum()), int((~y).sum())
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv.ravel()]  # 1-based, ties share the mean rank
    auroc = float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    hits = np.bincount(inv.ravel(), weights=y)[
        ::-1
    ]  # anomalies at each distinct score, highest first
    precision = np.cumsum(hits) / np.cumsum(counts[::-1])
    ap = float((precision * hits).sum() / n1)
    m = {"auroc": auroc, "average_precision": ap}
    m["score"] = m[primary]
    return m


def _restoration():
    """restoration_data.py, which is next to this file, in DLNet and in a package."""
    return importlib.import_module(f"{__package__ or ''}.restoration_data".lstrip("."))


def compute_metrics(y_true, y_pred, task: str, primary: str, scale: int = 1) -> dict:
    if task == "super_resolution":
        return sr_metrics(y_true, y_pred, scale)
    if task == "restoration":
        return _restoration().metrics(y_true, y_pred, scale)
    if task == "regression":
        rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        # several outputs: the mean of each output's R2; float64: the sums run over the rows (BUG-143)
        t2 = y_true.reshape(len(y_true), -1).astype(np.float64)
        r2 = float(
            np.mean(
                1
                - np.sum((t2 - y_pred.reshape(t2.shape)) ** 2, 0)
                / np.maximum(np.sum((t2 - t2.mean(0)) ** 2, 0), 1e-12)
            )
        )
        m = {"rmse": rmse, "r2": r2}
        m["score"] = -rmse
        return m
    if task == "multilabel":  # y_true, y_pred: (N, K) indicator matrices
        t, p = np.asarray(y_true, dtype=bool), np.asarray(y_pred, dtype=bool)
        tp, fp, fn = ((t & p).sum(0), (~t & p).sum(0), (t & ~p).sum(0))
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)  # a label absent everywhere scores 1
        micro = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
        m = {"f1_macro": float(f1.mean()), "f1_micro": float(micro),
             "hamming_accuracy": float((t == p).mean()),
             "subset_accuracy": float((t == p).all(1).mean())}  # fmt: skip
        m["score"] = m[primary]
        return m
    if (
        task == "anomaly"
    ):  # y_true: 0/1 labels, y_pred: one anomaly score per sample (higher = odder)
        return anomaly_metrics(y_true, y_pred, primary)
    if task == "reconstruction":  # y_true is the input itself; lower MSE is better
        mse = float(np.mean((y_true - y_pred) ** 2))
        rng = float(y_true.max() - y_true.min()) or 1.0
        return {
            "mse": mse,
            "psnr": float(10 * np.log10(rng**2 / max(mse, 1e-12 * rng**2))),
            "score": -mse,
        }
    if y_true.ndim > 1:  # dense prediction: one label per pixel, negative labels are ignored
        keep = y_true >= 0
        y_true, y_pred = y_true[keep], y_pred[keep]
    acc = float(np.mean(y_true == y_pred))
    recalls = [np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]
    pe = sum(
        np.mean(y_true == c) * np.mean(y_pred == c)
        for c in np.unique(np.concatenate([y_true, y_pred]))
    )
    m = {
        "accuracy": acc,
        "balanced_accuracy": float(np.mean(recalls)),
        "kappa": float((acc - pe) / (1 - pe + 1e-12)),
    }
    if primary == "miou":  # mean over the classes present in y_true of |A and B| / |A or B|
        m["miou"] = float(
            np.mean(
                [
                    np.sum((y_true == c) & (y_pred == c)) / np.sum((y_true == c) | (y_pred == c))
                    for c in np.unique(y_true)
                ]
            )
        )
    m["score"] = m[primary]
    return m


# --------------------------------------------------------- what a model did on every sample
#
# Two models are compared on the SAME samples (dlnet/paired.py), so a finalist, a reference and a
# finished training keep what the primary metric needs of every sample, not the predictions: the
# squared error of every band (PSNR), the squared error (RMSE, MSE), hit and class (accuracy,
# balanced accuracy), counts per class (mIoU, macro F1). AUROC and average precision have no such
# sum over samples: there the score and the label of every sample are kept.


def _class_counts(y, p, classes):
    """Per image and class: pixels of the class, hits, |prediction or label| (labels < 0 do not count)."""
    n, k = len(y), len(classes)
    size, hit, union = (np.zeros((n, k), dtype=np.int32) for _ in range(3))
    axes = tuple(range(1, y.ndim))
    for j, c in enumerate(classes):
        t, q = y == c, (p == c) & (y >= 0)
        size[:, j], hit[:, j], union[:, j] = (m.sum(axis=axes) for m in (t, t & q, t | q))
    return size, hit, union


def sample_stats(y_true, y_pred, primary: str) -> dict | None:
    """What the metric `primary` needs of every sample: `{"kind": primary, <arrays of one row per
    sample>, "truth": digest of the targets}`; None for a metric without a paired comparison.
    `paired.score` computes the metric of a (re)sample from it; for the whole split it is the
    `score` of `compute_metrics`. Restored images are scored one by one: `image_stats`."""
    y, p = np.asarray(y_true), np.asarray(y_pred)
    out: dict = {"kind": primary}
    if primary in ("neg_rmse", "neg_mse"):
        out["se"] = ((y - p) ** 2).reshape(len(y), -1).mean(1, dtype=np.float64)
    elif primary == "psnr":
        d = y.astype(np.float64) - p
        out["se"] = (d**2).mean(axis=(2, 3)).astype(np.float32)
    elif primary in ("auroc", "average_precision"):
        out["label"], out["value"] = y.astype(np.int8), p.astype(np.float64)
    elif primary == "f1_macro":
        t, q = y.astype(bool), p.astype(bool)
        out["both"], out["any"] = (2 * (t & q)).astype(np.int8), (t * 1 + q).astype(np.int8)
    elif primary in ("accuracy", "balanced_accuracy", "miou") and y.ndim > 1:
        out["size"], out["hit"], out["union"] = _class_counts(y, p, np.unique(y[y >= 0]))
    elif primary in ("accuracy", "balanced_accuracy"):
        out["class"], out["hit"] = y.astype(np.int32), (y == p).astype(np.int8)
    else:
        return None
    out["truth"] = _digest(y)
    return out


def _digest(y: np.ndarray) -> np.ndarray:
    return np.array(hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()[:16])


def image_stats(y_true, y_pred, scale: int = 1) -> dict:
    """`sample_stats` of restored images: the score is the mean over the images of the PSNR of each one, so
    that number is all there is to keep of an image (`sample_stats` pools the squared error instead, as
    the PSNR of super-resolution does)."""
    y = np.asarray(y_true)
    value = _restoration().per_image(y, y_pred, scale)["psnr"]
    return {"kind": "mean", "value": value, "truth": _digest(y)}


UNIT_BLOCK = 16  # side of the spatial blocks of labelled pixels that count as one unit


def _pixel_blocks(data: dict, rows):
    """The spatial block of every labelled pixel of a scene (`rows`: row * width + column)."""
    info = data["info"]
    side, width = max(UNIT_BLOCK, int(info.get("block") or 0)), int(info["cube_shape"][1])
    r, c = np.divmod(np.asarray(rows, dtype=np.int64), width)
    return (r // side) * (width // side + 1) + c // side, f"block of {side} x {side} pixels"


def sample_units(data: dict, split: str) -> dict:
    """Which samples of `split` ("va", "te") depend on each other: `{"units", "unit", "clustered"}`.

    `units`: one id per sample, equal ids = one independent unit; None = every sample is its own and
    nothing says which row of the file it is. In this order: `data["units"]` (written by the data
    module), the group of a grouped split, a time block of twice the horizon of a forecast (errors
    of an h-step forecast depend on each other over h - 1 steps, Diebold and Mariano, JBES 13(3),
    1995; Carlstein's non-overlapping blocks, Annals of Statistics 14(3), 1986), the spatial block of
    a labelled pixel, the cube of a split by cube, else the row number of the sample."""
    n, info = len(data["y_raw"][split]), data.get("info") or {}
    name = {"va": "val", "te": "test"}[split]
    parts = data.get("split") or data.get("sample_rows") or {}
    own, groups = (data.get(k) or {} for k in ("units", "groups"))
    word = parts.get("unit") or "sample"
    if split in own:
        ids = np.asarray(own[split])
        if len(np.unique(ids)) < n:  # several pixels of one block, several tiles of one cube
            word = {
                "pixel": "spatial block",
                "tile": "cube",
                "image": "group",
                "sample": "unit",
            }.get(word, word)
        return {"units": ids, "unit": word, "clustered": True}
    if split in groups:
        key = str((data.get("keys") or {}).get("group_key") or "group")
        return {"units": np.asarray(groups[split]), "unit": key, "clustered": True}
    if data.get("kind") == "forecast":
        side = 2 * int(info["horizon"])
        return {
            "units": np.arange(n) // side,
            "unit": f"time block of {side} windows",
            "clustered": True,
        }
    rows = parts.get(name)
    if rows is None:
        return {"units": None, "unit": word, "clustered": False}
    if word == "pixel" and "cube_shape" in info:
        ids, word = _pixel_blocks(data, rows)
        return {"units": ids, "unit": word, "clustered": True}
    if word == "cube":
        return {"units": np.repeat(rows, n // len(rows)), "unit": word, "clustered": True}
    return {"units": np.asarray(rows), "unit": word, "clustered": False}


def samples_of(tr, split: str) -> dict | None:
    """`sample_stats` with the units, from the last `tr.evaluate(split)`; None when the trainer keeps no
    prediction (it diverged) or the metric has no paired comparison."""
    data, pred = getattr(tr, "data", None), getattr(tr, "last_pred", None)
    return None if data is None or pred is None else samples_from(data, split, pred)


def samples_from(data: dict, split: str, pred) -> dict | None:
    """What a model that predicts `pred` did on every sample of `split`."""
    y = data["y_raw"][split]
    if data.get("task") == "restoration":
        st: dict | None = image_stats(y, pred, data["scale"])
    else:
        st = sample_stats(y, pred, data["primary"])
    return None if st is None else {**st, **sample_units(data, split)}


def save_samples(path, parts: dict) -> None:
    """Write `{"va": statistics, "te": ...}` as one .npz (arrays named `va.se`, ...); parts that are
    None are left out."""
    arrays = {f"{sp}.{k}": np.asarray(v) for sp, st in parts.items() if st is not None
              for k, v in st.items() if v is not None}  # fmt: skip
    tmp = Path(f"{path}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------------ device

DEVICE, AMP = "auto", "auto"  # defaults of every Trainer; `dlnet design --device/--amp` sets them
# Training recipe (`dlnet design --recipe`): "modern" = augmentation for images (random shifts of up
# to 1/8 of the side; horizontal flips for colour images and for segmentation, applied to image and
# mask together) and label smoothing 0.1 for classification; "plain" = neither (DLNet <= 0.21).
# Measured by the audit on a standard ResNet: removing both cost 2.3 test points on Fashion-MNIST
# and 17.3 on CIFAR-10 (qa/reports/v0.19.0). train_full adds a linear warm-up to its cosine.
RECIPE = "modern"
RECIPES = {
    "modern": {"augment": True, "label_smoothing": 0.1},
    "plain": {"augment": False, "label_smoothing": 0.0},
}


def pick_device(name="auto") -> torch.device:
    """auto = the first CUDA GPU, else Apple MPS, else the CPU. An explicit device must exist."""
    mps = getattr(torch.backends, "mps", None)
    has_mps = mps is not None and mps.is_available()
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "mps" if has_mps else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            f"device {name!r}: torch sees no CUDA GPU (torch.cuda.is_available() is False)"
        )
    if dev.type == "mps" and not has_mps:
        raise ValueError(f"device {name!r}: Apple MPS is not available")
    return dev


def amp_dtype(device: torch.device, amp="auto"):
    """Autocast dtype, or None for full precision.

    auto = bfloat16 on a CUDA GPU that supports it, else float16 (with loss scaling); full
    precision on the CPU and on MPS. bf16 / fp16 force a dtype (also on the CPU, for testing).
    """
    if amp in (None, "off"):
        return None
    if amp == "auto":
        if device.type != "cuda":
            return None
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[amp]


# ------------------------------------------------------------------------ training


def loss_for(task: str, label_smoothing: float = 0.0) -> nn.Module:
    """L1 for super-resolution and restoration (EDSR, RCAN, SSPSR, DRUNet train with it), MSE for regression and
    reconstruction, cross-entropy for classification."""
    if task in ("super_resolution", "restoration"):
        return nn.L1Loss()
    if task in ("regression", "reconstruction", "anomaly"):
        return nn.MSELoss()
    if task == "multilabel":
        return nn.BCEWithLogitsLoss()
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def members(model, out, y):
    """(output, target) for the loss. An ensemble model (TabM) returns (B, k, out) in training:
    every member gets its own loss, averaged (Gorishniy et al. 2025, sec. 3), not the loss of the
    averaged prediction. In evaluation the output is (B, out) already, and `y` may have one or two
    dimensions (several targets, multilabel: BUG-032), so only the output tells the two apart."""
    k = getattr(model, "ensemble_k", 0)
    if k and out.dim() == 3:
        return out.flatten(0, 1), y.repeat_interleave(k, dim=0)
    return out, y


def to_channels_last(model: nn.Module) -> nn.Module:
    """NHWC for the 4-D weights of the 2-D convolutions only (BUG-024).

    `model.to(memory_format=torch.channels_last)` raises "required rank 4 tensor" as soon as a
    weight has another rank (Conv3d: 5-D), so every 3-D network was dropped on CUDA. Other 4-D
    tensors are left alone too: the (h, w, c, 2) complex weight of the Fourier ops needs a last
    dimension of stride 1 for `view_as_complex`."""
    for m in model.modules():
        if isinstance(m, nn.modules.conv._ConvNd) and m.weight.dim() == 4:
            m._apply(
                lambda t: t.contiguous(memory_format=torch.channels_last) if t.dim() == 4 else t
            )
    return model


PAIRED = ("hsi_sr", "restoration")  # the target is an image: flips and transposes act on both


# how often, and for how long at most, a training step is repeated to predict the time of an epoch
PROBE_PASSES, PROBE_SECONDS = 5, 2.0
START_BYTES = 2e9  # images a super-resolution network starts from: kept in memory up to this size


class Trainer:
    """Resumable trainer (needed for successive halving)."""

    def __init__(
        self,
        model: nn.Module,
        data: dict,
        lr=1e-3,
        wd=1e-4,
        batch=128,
        seed=0,
        device=None,
        amp=None,
        recipe=None,
        optimizer="adamw",
    ):
        torch.manual_seed(seed)
        self.recipe = RECIPES[recipe or RECIPE]
        self.device = pick_device(DEVICE if device is None else device)
        self.amp = amp_dtype(self.device, AMP if amp is None else amp)
        # NHWC is faster for convolutions on GPUs (tensor cores); on the CPU it is left as is
        self.channels_last = self.device.type == "cuda" and data["Xtr"][[0]].dim() == 4
        model.to(self.device)
        if self.channels_last:  # pragma: no cover - needs a CUDA GPU (CI has none)
            to_channels_last(model)
        self.model, self.data, self.batch = model, data, batch
        # AdamW is DLNet's recipe; sgd / adam exist to train a paper baseline as its authors did
        if optimizer == "sgd":
            self.opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=0.9)
        elif optimizer == "adam":
            self.opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        elif optimizer == "adamw":
            self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        else:
            raise ValueError(f"unknown optimizer {optimizer!r}: adamw, adam or sgd")
        # float16 needs loss scaling against gradient underflow; bfloat16 and float32 do not
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp is torch.float16)
        self.gen = torch.Generator().manual_seed(seed)
        self.epochs_done = 0
        self.epoch_losses: list[
            float
        ] = []  # mean training loss of every epoch (TSE, dlnet/search.py)
        self.seconds = 0.0
        self.loss_fn = loss_for(data["task"], self.recipe["label_smoothing"])
        kind = self.kind = data.get("kind")
        self.augment = (
            self.recipe["augment"]
            and kind in ("image", "segmentation", *PAIRED)
            and data.get("flips", True)
        )
        # the module that makes the image a super-resolution network starts from (hsi_sr_ref.BackProjection)
        self.start = next((m for m in model.modules() if getattr(m, "is_start", False)), None)
        if self.start is not None and self.start.directed:
            self.augment = False
        if self.augment and kind not in PAIRED:
            c, h, w = data["shape"][:3]
            self.shift = 0 if kind == "segmentation" else max(1, min(h, w) // 8)
            self.flip = kind == "segmentation" or c == 3  # digits and letters must not be mirrored

    def _dihedral(self, xb, yb):
        """Super-resolution: the same random horizontal flip, vertical flip and transpose of each
        input tile and its target (the 8 dihedral transforms, as EDSR / RCAN train)."""
        n = xb.shape[0]
        for f in (lambda t: t.flip(-1), lambda t: t.flip(-2), lambda t: t.transpose(-1, -2)):
            m = (torch.rand(n, generator=self.gen) < 0.5).to(xb.device)[:, None, None, None]
            xb, yb = torch.where(m, f(xb), xb), torch.where(m, f(yb), yb)
        return xb, yb

    def _augment(self, xb, yb):
        """Random shift (zero padding) and horizontal flip per sample, on the training device.

        One affine resampling at integer pixel offsets: exact pixel values, no host round trip."""
        n = xb.shape[0]
        g = self.gen
        sign = torch.ones(n)
        if self.flip:
            sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 1, 1] = sign, 1.0
        if self.shift:
            h, w = xb.shape[-2:]
            d = torch.randint(-self.shift, self.shift + 1, (n, 2), generator=g).float()
            theta[:, 0, 2], theta[:, 1, 2] = 2 * d[:, 0] / w, 2 * d[:, 1] / h
        theta = theta.to(xb.device, xb.dtype)
        grid = nn.functional.affine_grid(theta, list(xb.shape), align_corners=False)
        xb = nn.functional.grid_sample(
            xb, grid, mode="nearest", padding_mode="zeros", align_corners=False
        )
        if yb.dim() == 3:  # segmentation mask: the same flip (no shift for masks)
            yb = torch.where((sign < 0).to(yb.device)[:, None, None], yb.flip(-1), yb)
        return xb.contiguous(memory_format=torch.channels_last) if self.channels_last else xb, yb

    def split(self, key: str):
        """data[key] on the training device: copied once per data dict and device, unless it
        would take more than half of the free GPU memory (then batches are copied one by one)."""
        t = self.data[key]
        if self.device.type == "cpu" or t.device == self.device:
            return t
        cache = self.data.setdefault("_on_device", {})
        if (key, str(self.device)) not in cache:
            free = (
                torch.cuda.mem_get_info(self.device)[0] if self.device.type == "cuda" else math.inf
            )
            cache[key, str(self.device)] = t.to(self.device) if t.nbytes < free / 2 else t
        return cache[key, str(self.device)]

    def _starts(self, split: str, X=None, step: int = 0):
        """What `self.start` makes of the inputs `X` (default: the tiles `X<split>`): iterations are slow (50
        of them made an epoch 6 to 11 times longer), the inputs are always the same, so it is done once per
        data set. None without such a module, for tiles that change (fresh noise) and above `START_BYTES`."""
        X = self.data["X" + split] if X is None else X
        if self.start is None or not isinstance(X, torch.Tensor):
            return None
        if 4 * X.numel() * self.start.scale**2 > START_BYTES:
            return None
        kept = self.data.setdefault("_start_images", {})
        key = split, self.start.steps, self.start.degradation, tuple(X.shape)
        if key not in kept:
            step = step or self.data.get("eval_batch", 1024)
            made = [self.start.image(self.batch_of(X, torch.arange(i, min(i + step, len(X))))).cpu()
                    for i in range(0, len(X), step)]  # fmt: skip
            kept[key] = torch.cat(made)
        return kept[key]

    def _keep(self, xb, images) -> None:
        """The network finds the image of the batch `xb` instead of computing it (`images` None: it computes)."""
        if self.start is not None:
            self.start.kept = None if images is None else (xb, images)

    def batch_of(self, t, idx):
        """Rows `idx` of `t` (a tensor or a lazy store) on the training device."""
        out = t[idx.to(t.device)].to(self.device, non_blocking=True)
        if self.channels_last and out.dim() == 4:
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def _autocast(self):
        if self.amp is None:  # full precision: no autocast context (some device types have none)
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.amp)

    def _batch_loss(self, xb, yb):
        """The training loss of one batch (inside the autocast context)."""
        out, yl = members(self.model, self.model(xb), yb)
        out = out.squeeze(-1) if self.data["task"] == "regression" else out
        loss = self.loss_fn(out.float(), yl)
        kl = getattr(self.model, "kl_loss", None)  # variational bottleneck (VAE)
        if kl is not None and (k := kl()) is not None:
            loss = loss + self.model.kl_weight * k
        aux = getattr(self.model, "balance_loss", None)  # mixture-of-experts balancing loss
        if aux is not None and (a := aux()) is not None:
            loss = loss + a.float()
        return loss

    def _after_step(self):
        """Called after every optimiser step (a diffusion trainer updates its EMA here)."""

    def eval_cost(self, split: str = "va") -> float:
        """Cost of one `evaluate(split)` on the budget clock, on top of the epochs: one forward
        pass is negligible next to an epoch, a diffusion sampler is not (dlnet/diffusion.py)."""
        return 0.0

    def snapshot(self) -> dict:
        """The weights a best-validation checkpoint keeps."""
        return copy.deepcopy(self.model.state_dict())

    def restore(self, state: dict) -> None:
        """Load a `snapshot()` back into the model."""
        self.model.load_state_dict(state)

    def probe_epoch_seconds(self) -> float:
        """Seconds one training epoch should take, from timed forward + backward passes of a batch.

        Prediction for an untrained candidate on the time budget: FLOPs miss what Python loops
        cost (MambaVision, KAT, xLSTM ran 10-100x slower than their FLOPs said and overran a 90 s
        budget by 10+ minutes; agent.md 9.10). The first pass on a GPU also loads and tunes the
        kernels, up to 800 times the time of the next ones (BUG-353), so passes are repeated until
        they stop getting faster, for at most `PROBE_SECONDS`. Weights, buffers, gradients and the
        RNG are left as they were, so training afterwards is unchanged."""
        X, y = self.split("Xtr"), self.split("ytr")
        n = min(self.batch, len(X))
        if n < 2:
            return 0.0
        idx = torch.arange(n)
        rng = _get_rng(self)
        buffers = {
            k: v.clone()
            for k, v in self.model.state_dict().items()
            if k not in dict(self.model.named_parameters())
        }
        self.model.train()
        S, best, spent = self._starts("tr"), float("inf"), 0.0
        for _ in range(PROBE_PASSES):
            t0 = self._now()
            xb = self.batch_of(X, idx)
            self._keep(xb, None if S is None else self.batch_of(S, idx))
            with self._autocast():
                loss = self._batch_loss(xb, self.batch_of(y, idx))
            loss.backward()
            sec = self._now() - t0
            self.opt.zero_grad(set_to_none=True)
            settled, best = sec > 0.7 * best, min(best, sec)
            spent += sec
            if settled or spent > PROBE_SECONDS:
                break
        self._keep(None, None)
        self.model.load_state_dict(buffers, strict=False)
        _set_rng(self, rng)
        return best * math.ceil(len(X) / self.batch)

    def _now(self) -> float:
        """The time when everything given to the device so far has run (kernels run asynchronously)."""
        if self.device.type == "cuda":  # pragma: no cover - needs a CUDA GPU
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def fit(self, epochs: int, scheduler=None):
        t0 = time.time()
        X, y, S = self.split("Xtr"), self.split("ytr"), self._starts("tr")
        self.model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(X), generator=self.gen)
            steps, bad = 0, torch.zeros((), device=self.device)
            total = torch.zeros((), device=self.device)
            for i in range(0, len(X), self.batch):
                b = perm[i : i + self.batch]
                if len(b) < 2:
                    continue
                xb, yb, sb = self.batch_of(X, b), self.batch_of(y, b), None
                if S is not None:  # goes through the flips together with the target
                    yb = torch.cat([yb, self.batch_of(S, b)], 1)
                if self.augment:
                    aug = self._dihedral if self.kind in PAIRED else self._augment
                    xb, yb = aug(xb, yb)
                if S is not None:
                    yb, sb = yb.tensor_split(2, 1)
                self._keep(xb, sb)
                with self._autocast():
                    loss = self._batch_loss(xb, yb)
                steps += 1
                bad += ~torch.isfinite(loss.detach())  # counted on the device: no sync per batch
                total += loss.detach().float()
                self.opt.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.scaler.step(self.opt)
                self.scaler.update()
                self._after_step()
            # one host sync per epoch; an epoch without one finite loss means the model diverged
            if steps and self.device.type != "meta" and int(bad) == steps:
                raise FloatingPointError(
                    f"training diverged: every loss of epoch {self.epochs_done + 1} is NaN/inf"
                )
            meta = self.device.type == "meta"  # stands in for a GPU in tests: no values
            self.last_train_loss = float(total / steps) if steps and not meta else math.nan
            self.epoch_losses.append(self.last_train_loss)
            if scheduler is not None:
                scheduler.step()
            self.epochs_done += 1
            _spend(1)
        self._keep(None, None)
        if self.device.type == "cuda":  # pragma: no cover - needs a CUDA GPU (CI has none)
            torch.cuda.synchronize(self.device)  # kernels run asynchronously: time what ran
        self.seconds += time.time() - t0

    def _outputs(self, X, S, step: int) -> torch.Tensor:
        """What the network makes of the inputs `X` (`S`: the images it starts from, made before)."""
        outs = []
        for i in range(0, len(X), step):
            rows = torch.arange(i, min(i + step, len(X)))
            xb = self.batch_of(X, rows)
            self._keep(xb, None if S is None else self.batch_of(S, rows))
            with self._autocast():
                outs.append(self.model(xb))
        self._keep(None, None)
        return torch.cat([o.float().cpu() for o in outs])

    def _windows(self, split: str, windows) -> torch.Tensor:
        """The outputs for the windows of a validation or test region (hsi_sr_data.Windows)."""
        S = self._starts(split, windows.x, windows.batch)
        return self._outputs(windows.x, S, windows.batch)

    @torch.no_grad()
    def evaluate(self, split: str) -> dict:
        """The metrics of a split. When the data has its images in one piece (`data["whole"]`, a
        hsi_sr_data.Region), the network restores these and the blocks of the targets are cut out of the
        result: a tile alone would have a wrong border on every side (BUG-349)."""
        self.model.eval()
        d, self.scored = self.data, None
        region = d.get("whole", {}).get(split)
        if region is None:
            step = d.get("eval_batch", 1024)
            out = self._outputs(self.split("X" + split), self._starts(split), step)
        else:
            out, side = region.restore(lambda w: self._windows(split, w))
            self.scored = region.text(side)
        diverged = not torch.isfinite(out).all()
        if diverged:  # only the names of the metrics are used below
            out = torch.zeros_like(out)
        if d["task"] in ("reconstruction", "super_resolution", "restoration"):
            pred = out.numpy()
        elif d["task"] == "regression":
            pred = out.squeeze(-1).numpy() * d["y_std"] + d["y_mean"]
        elif d["task"] == "multilabel":
            pred = (out > 0).numpy().astype(np.int64)
        elif d["task"] == "anomaly":  # reconstruction error of every image
            pred = ((out - d["X" + split].float().cpu()) ** 2).flatten(1).mean(1).numpy()
        else:
            pred = out.argmax(1).numpy()
        self.last_pred = None if diverged else pred  # `report_final`: the per-class accuracies
        m = compute_metrics(d["y_raw"][split], pred, d["task"], d["primary"], d.get("scale", 1))
        return dict.fromkeys(m, math.nan) if diverged else m


def make_trainer(cfg: dict, model, data, seed=0, fresh=False, **kw) -> Trainer:
    """The trainer of a candidate config: a diffusion trainer when `cfg["diffusion"]` is set
    (`dlnet/diffusion.py`), else the plain one. `cfg` holds lr, wd and batch. `fresh`: the model
    was just built for training (its output head starts near zero for a diffusion model); never
    set it on a trained model, as `evaluate_saved` of the notebook does not."""
    if cfg.get("diffusion"):
        try:
            from . import diffusion
        except ImportError:  # pragma: no cover - an exported package (tested in a subprocess)
            import diffusion
        if fresh:
            diffusion.start_at_condition(model, cfg["diffusion"])
        return diffusion.DiffusionTrainer(
            model, data, diffusion=cfg["diffusion"], lr=cfg["lr"], wd=cfg["wd"], batch=cfg["batch"],
            seed=seed, **kw,
        )  # fmt: skip
    return Trainer(model, data, lr=cfg["lr"], wd=cfg["wd"], batch=cfg["batch"], seed=seed, **kw)


CKPT_SECONDS = 300.0  # a tracked run is saved at least this often, however long its epochs are


def train_full(
    model,
    data,
    lr,
    wd,
    batch,
    epochs,
    seed=0,
    device=None,
    amp=None,
    recipe=None,
    optimizer="adamw",
    diffusion=None,
):
    """Full recipe: linear warm-up (5 % of the epochs, at least 1) then cosine decay, keep the
    best-validation checkpoint. `diffusion`: the diffusion block of the config (trains the model
    with SR3's noise-prediction loss and scores it on DDIM samples; evaluation is sparse).

    `DLNET_PACK` (set by `dlnet pack`, see `pack_mode`): `splits:<file>` writes the split and stops,
    `eval:<model.pt>` scores the stored weights instead of training."""
    mode, arg = pack_mode()
    if mode == "splits":
        dump_split(data, arg)
        raise SystemExit(0)
    tr = make_trainer(
        {"lr": lr, "wd": wd, "batch": batch, "diffusion": diffusion}, model, data, seed,
        fresh=True, device=device, amp=amp, recipe=recipe, optimizer=optimizer,
    )  # fmt: skip
    if mode == "eval":  # the weights of a pack: no training, report_final scores them
        tr.restore(torch.load(arg, map_location="cpu", weights_only=True))
        tr.history = []
        return tr, None
    if os.environ.get("DLNET_PREFLIGHT") == "1":  # `dlnet benchmark`: check only, train nothing
        preflight(tr, model)
    warm = max(1, epochs // 20)

    def factor(e):  # e = epochs finished
        if e < warm:
            return (e + 1) / (warm + 1)
        return 0.5 * (1 + math.cos(math.pi * (e - warm) / max(epochs - warm, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(tr.opt, factor)
    best, best_state = -math.inf, None
    tr.history = []  # one row per epoch: training loss, validation score, learning rate
    start = 0
    track = track_dir()
    if track is not None:
        track.mkdir(parents=True, exist_ok=True)
        ck = track / "last.pt"
        if os.environ.get("DLNET_RESUME") == "1" and ck.exists():  # continue an interrupted run
            s = torch.load(ck, map_location="cpu", weights_only=True)
            model.load_state_dict(s["model"])
            tr.opt.load_state_dict(s["opt"])
            sched.load_state_dict(s["sched"])
            best, best_state, tr.history, start = (
                s["best"],
                s["best_state"],
                s["history"],
                s["epoch"],
            )
            if s.get("scaler"):  # float16: the loss scale the run had settled at (BUG-165)
                tr.scaler.load_state_dict(s["scaler"])
            if "ema" in s:  # the averaged weights of a diffusion model
                tr.ema.load_state_dict(s["ema"])
            if (
                "rng" in s
            ):  # the batch order and the dropout of the next epochs go on where they stopped
                _set_rng(tr, s["rng"])
            truncate_metrics(track, start)  # the epochs after the checkpoint are about to be redone
    every, saved = max(1, int(os.environ.get("DLNET_CKPT_EVERY") or 5)), time.monotonic()
    for e in range(start, epochs):
        t0 = time.perf_counter()
        lr = tr.opt.param_groups[0]["lr"]
        tr.fit(1, scheduler=sched)
        due = getattr(
            tr, "eval_due", None
        )  # a diffusion model is scored on samples: not every epoch
        v = tr.evaluate("va")["score"] if due is None or due(e + 1, epochs) else None
        tr.history.append({"epoch": e + 1, "train_loss": tr.last_train_loss, "val": v, "lr": lr})
        if v is not None and v > best:
            best, best_state = v, tr.snapshot()
        if track is not None:
            mem = torch.cuda.max_memory_allocated() / 2**20 if tr.device.type == "cuda" else None
            track_row(
                track, {**tr.history[-1], "seconds": time.perf_counter() - t0, "gpu_mem_mb": mem}
            )
            late = time.monotonic() - saved >= CKPT_SECONDS
            if e == 0 or late or (e + 1) % every == 0 or e + 1 == epochs:  # BUG-051
                state = {"model": model.state_dict(), "opt": tr.opt.state_dict(), "sched": sched.state_dict(),
                         "best": best, "best_state": best_state, "history": tr.history, "epoch": e + 1,
                         "rng": _get_rng(tr), "scaler": tr.scaler.state_dict()}  # fmt: skip
                if hasattr(tr, "ema"):
                    state["ema"] = tr.ema.state_dict()
                torch.save(state, track / "last.pt.tmp")
                os.replace(track / "last.pt.tmp", track / "last.pt")
                saved = time.monotonic()
    if best_state is None:  # no epoch had a finite validation score (NaN never beats -inf)
        raise FloatingPointError(
            f"training diverged: no finite validation score in {epochs} epoch(s)"
        )
    tr.restore(best_state)
    return tr, best


def env_info(device, threads=None) -> dict:
    """What decides whether a number repeats bit for bit: the device kind, the CPU threads in use,
    the torch build and, on a GPU, its name. Written next to the scores of a run (`dlnet pack`)."""
    dev = torch.device(device)
    return {"device": dev.type, "threads": threads or torch.get_num_threads(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}  # fmt: skip


def pack_mode() -> tuple[str, str]:
    """`(mode, argument)` of the environment variable `DLNET_PACK`: `splits:<file>` or
    `eval:<weights>`; `("", "")` for a normal run."""
    mode, _, arg = os.environ.get("DLNET_PACK", "").partition(":")
    return (mode, arg) if mode in ("splits", "eval") and arg else ("", "")


def dump_split(data, path) -> None:
    """Write the split of `data` (the row numbers of train, val and test) as JSON to `path`:
    `{unit, train, val, test}`, or `{unit: null}` for a data kind that does not keep them."""
    split = data.get("split")
    doc = {"unit": None} if split is None else {k: _plain(v) for k, v in split.items()}
    Path(path).write_text(json.dumps(doc), encoding="utf-8")


def _get_rng(tr) -> dict:
    """The random state a resumed run needs to repeat the run that was not stopped (BUG-029)."""
    rng = {"gen": tr.gen.get_state(), "torch": torch.get_rng_state()}
    if tr.device.type == "cuda":  # pragma: no cover - needs a CUDA GPU (CI has none)
        rng["cuda"] = torch.cuda.get_rng_state(tr.device)
    return rng


def _set_rng(tr, rng: dict) -> None:
    tr.gen.set_state(rng["gen"])
    torch.set_rng_state(rng["torch"])
    if "cuda" in rng and tr.device.type == "cuda":  # pragma: no cover - needs a CUDA GPU
        torch.cuda.set_rng_state(rng["cuda"], tr.device)


def track_dir():
    """The folder training progress is recorded in (DLNET_TRACK), or None: set by `dlnet trials` and the
    dashboard so that every epoch of a run is kept (metrics.jsonl), whichever machine runs it."""
    d = os.environ.get("DLNET_TRACK")
    return Path(d) if d else None


def _json_safe(x):
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)) and not math.isfinite(x):
        return None  # NaN / inf are not JSON
    if isinstance(x, np.generic):
        return x.item()
    return x


def track_row(folder, row) -> None:
    """Append one line to <folder>/metrics.jsonl (one JSON object, flushed, so a viewer can follow it)."""
    safe = _json_safe(row)
    with open(Path(folder) / "metrics.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(safe) + "\n")
    _mlflow_call(folder, "row", safe)


def _mlflow_call(folder, method: str, *args) -> None:
    """Hand a row to the MLflow tracker when MLFLOW_TRACKING_URI is set. Tracking never stops training:
    whatever goes wrong here is one warning, and nothing else."""
    if _mlflow is None or not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        tracker = _mlflow.tracker(folder, resume=os.environ.get("DLNET_RESUME") == "1")
        if tracker is not None:
            getattr(tracker, method)(*args)
    except Exception as e:  # noqa: BLE001 - see above
        print(f"warning: MLflow tracking failed: {e}", file=sys.stderr)


def truncate_metrics(folder, epoch: int) -> None:
    """Keep only the epoch rows up to `epoch` in <folder>/metrics.jsonl (and drop any closing row), so a
    resumed run does not append the epochs it replays a second time."""
    f = Path(folder) / "metrics.jsonl"
    if not f.exists():
        return
    keep = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not row.get("final") and row.get("epoch", 0) <= epoch:
            keep.append(line)
    tmp = f.with_name(f"metrics.jsonl.{os.getpid()}.tmp")
    tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
    os.replace(tmp, f)


def preflight(tr, model) -> None:
    """`DLNET_PREFLIGHT=1`: one forward and backward pass on a real batch of the training split,
    then exit without training. A network that carries `dlnet_preflight` (the wrapper of a user's
    network, dlnet/benchmark_wrapper.py) does the checks and says what to change; any other
    network just has to survive the pass. The last stdout line is `DLNET_PREFLIGHT {json}`."""
    check = getattr(model, "dlnet_preflight", None)
    if check is None:
        n = min(tr.batch, len(tr.data["Xtr"]))
        xb, yb = (
            tr.batch_of(tr.split("Xtr"), torch.arange(n)),
            tr.batch_of(tr.split("ytr"), torch.arange(n)),
        )
        tr.model.train()
        tr._batch_loss(xb, yb).backward()
        res = {"ok": True, "batch_shape": list(xb.shape), "warnings": []}
    else:
        res = check(tr)
    print("DLNET_PREFLIGHT " + json.dumps(res), flush=True)
    raise SystemExit(0 if res["ok"] else 3)


def per_class_recall(tr, split: str) -> dict | None:
    """Accuracy of every class on a split of a classification task (one label per sample), from the
    last `tr.evaluate(split)`; None for any other task or a trainer that keeps no prediction."""
    data, pred = getattr(tr, "data", None), getattr(tr, "last_pred", None)
    if data is None or pred is None or data["task"] != "classification":
        return None  # another kind of task, or a trainer whose evaluate() keeps no prediction
    y = data["y_raw"][split]
    if getattr(y, "ndim", 0) != 1:
        return None
    return {str(c): float(np.mean(pred[y == c] == c)) for c in np.unique(y)}


def _keep_view(tr, track) -> None:
    """The picture of the test region (view_keep.py, which is next to this file)."""
    with contextlib.suppress(ImportError):  # this file alone: a package of an older version
        name = f"{__package__ or ''}.view_keep".lstrip(".")
        importlib.import_module(name).of_training(tr, track)


SAMPLES = "samples.npz"  # in the folder of a trial: what the network did on every sample


def report_final(tr) -> None:
    """The last lines of train.py: print the validation and test scores (as always) and, when the run
    is tracked, record them as the closing row of metrics.jsonl."""
    val = tr.evaluate("va")
    per_class = {"val": per_class_recall(tr, "va")}
    samples = {"va": samples_of(tr, "va")}
    test = tr.evaluate("te")
    samples["te"] = samples_of(tr, "te")
    per_class["test"] = per_class_recall(tr, "te")
    if getattr(tr, "scored", None):
        print("scored: the network restores a validation or test image " + tr.scored)
    print("val :", val)
    print("test:", test)
    track = track_dir()
    if track is not None:
        _keep_view(tr, track)
        params = sum(p.numel() for p in tr.model.parameters())
        save_samples(track / SAMPLES, samples)  # `dlnet benchmark` pairs two networks with it
        # the environment: what a research pack needs to pick the tolerance of a number
        env = env_info(getattr(tr, "device", "cpu"))
        track_row(track, {"final": True, "val": val, "test": test, "params": params, "env": env,
                          "per_class": per_class})  # fmt: skip
        (track / "result.json").write_text(
            json.dumps(_json_safe({"val": val, "test": test, "params": params, "env": env})),
            encoding="utf-8",
        )


# ------------------------------------------------------------------------ artifacts


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def save_artifacts(model, data, out_dir=".", diffusion=None) -> None:
    """Write model.pt (weights) and preprocess.json (everything predict.py needs to turn a new
    file into model input and the output back into labels: TRAIN statistics, columns, classes)."""
    import json
    from pathlib import Path

    out = Path(out_dir)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    meta = {"task": data["task"], "kind": data.get("kind"), "classes": data.get("classes"),
            "y_mean": data.get("y_mean"), "y_std": data.get("y_std"),
            "shape": data.get("shape"), "preprocess": data.get("preprocess")}  # fmt: skip
    if diffusion:  # predict.py samples with the DDIM sampler of dlnet/diffusion.py
        meta["diffusion"] = diffusion
    (out / "preprocess.json").write_text(json.dumps(_plain(meta), indent=1), encoding="utf-8")
    track = track_dir()
    if track is not None:
        _mlflow_call(track, "model")  # weights go to MLflow only with DLNET_MLFLOW_MODEL=1
