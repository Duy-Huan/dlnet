"""Hyperspectral data handling (numpy + scipy + torch).

Copied verbatim into every exported HSI package so that train.py can rebuild the exact same data.
"""

from __future__ import annotations

import numpy as np
import torch

try:  # inside the dlnet package
    from . import core
except ImportError:  # inside an exported package (core.py sits next to this file)
    import core  # type: ignore[no-redef]

DEFAULT_FRAC = {
    "pixel": (0.1, 0.1, 0.8),
    "block": (0.25, 0.1, 0.65),
    "disjoint": (0.25, 0.15, 0.6),
}
MIN_PART = 5  # pixels: a class with fewer in train, validation or test is not judged
TRIALS = 48  # random placements per class (four times as many for a class of up to 300 pixels)
RESTARTS = 12  # moves of blocked classes to the front before one of them is given up


# --------------------------------------------------------------------------- loading


def read_mat(path) -> dict[str, np.ndarray]:
    """The arrays of a MATLAB file, by name. MATLAB 7.3 files are HDF5: they need the package h5py,
    and store the axes in the reverse order. (Several files have this function: each is copied alone.)"""
    from scipy.io import loadmat

    try:
        found = loadmat(path)
        return {k: v for k, v in found.items() if k[:2] != "__" and isinstance(v, np.ndarray)}
    except NotImplementedError:  # scipy's answer to version 7.3
        try:
            import h5py
        except ImportError:
            raise ValueError(
                f"{path} is a MATLAB 7.3 file (HDF5), which needs the Python package h5py. Convert it: "
                "in MATLAB `save('scene.mat', 'cube', 'gt', '-v7')` with your own names, or in a Python "
                "that has h5py read the arrays and write them with numpy.savez"
            ) from None
        with h5py.File(path, "r") as f:
            return {
                k: np.array(v).T
                for k, v in f.items()
                if getattr(getattr(v, "dtype", None), "kind", "") in ("b", "i", "u", "f")
            }


def _arrays(path: str) -> dict[str, np.ndarray]:
    p = str(path).lower()
    if p.endswith(".mat"):
        return read_mat(path)
    if p.endswith(".npz"):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    if p.endswith(".npy"):
        return {"array": np.load(path)}
    raise ValueError(f"unsupported file type: {path} (use .mat, .npz or .npy)")


def _named(arrs: dict, key: str, ndim: int, option: str, path) -> np.ndarray:
    """The array that `option` names; the error shows what the file has."""
    if key not in arrs:
        has = ", ".join(f"{k} {v.shape}" for k, v in sorted(arrs.items()))
        raise ValueError(f"no array {key!r} in {path} ({option}): it has {has}")
    if arrs[key].ndim != ndim:
        want = "a cube is (height, width, bands)" if ndim == 3 else "labels are (height, width)"
        raise ValueError(f"{option} {key} has the shape {arrs[key].shape}: {want}")
    return arrs[key]


def _finite(cube: np.ndarray) -> np.ndarray:
    """`cube` as float32; one NaN would spread over the statistics and every patch around it."""
    if cube.dtype.kind == "c":
        raise ValueError("the cube holds complex numbers: save the magnitude, or two sets of bands")
    cube = cube.astype(np.float32)
    bad = ~np.isfinite(cube)
    if bad.any():
        r, c, b = np.argwhere(bad)[0]
        raise ValueError(
            f"the cube has {int(bad.sum())} values that are NaN or infinite in "
            f"{int(bad.any(axis=2).sum())} pixel(s), the first at row {r}, column {c}, band {b} "
            "(counted from 0): fill them in, or remove the band or the part of the scene without data"
        )
    return cube


def load(
    path: str, gt_path: str | None = None, cube_key: str | None = None, gt_key: str | None = None
):
    """Return (cube float32 [H,W,B], gt int [H,W]; 0 = unlabeled)."""
    arrs = _arrays(path)
    cubes = {k: v for k, v in arrs.items() if v.ndim == 3}
    if cube_key:
        cube = _named(arrs, cube_key, 3, "--cube-key", path)
    elif len(cubes) == 1:
        cube = next(iter(cubes.values()))
    else:
        raise ValueError(f"cannot pick the cube among {sorted(arrs)}; pass --cube-key")
    garrs = _arrays(gt_path) if gt_path else arrs
    gts = {k: v for k, v in garrs.items() if v.ndim == 2 and v.shape == cube.shape[:2]}
    if gt_key:
        gt = _named(garrs, gt_key, 2, "--gt-key", gt_path or path)
    elif len(gts) == 1:
        gt = next(iter(gts.values()))
    else:
        raise ValueError(
            f"cannot pick the ground truth among {sorted(garrs)}; pass --gt and/or --gt-key"
        )
    if gt.shape != cube.shape[:2]:
        raise ValueError(f"ground truth {gt.shape} does not match cube {cube.shape}")
    gt = np.rint(gt).astype(np.int64)
    classes = np.unique(gt[gt > 0])
    if len(classes) < 2:
        what = f"only one class ({classes[0]})" if len(classes) else "no labelled pixel"
        raise ValueError(f"the ground truth has {what}; a model needs at least two classes")
    return _finite(cube), gt


def load_cube(path: str, cube_key: str | None = None) -> np.ndarray:
    """Only the cube (no ground truth): for predicting a class map of a new scene."""
    arrs = _arrays(path)
    cubes = {k: v for k, v in arrs.items() if v.ndim == 3}
    if cube_key:
        return _finite(_named(arrs, cube_key, 3, "--cube-key", path))
    if len(cubes) != 1:
        raise ValueError(f"cannot pick the cube among {sorted(arrs)}; pass --cube-key")
    return _finite(next(iter(cubes.values())))


def load_scene(path: str, trained_key: str | None = None) -> np.ndarray:
    """The cube of a scene for predict.py: the one named as in training (`trained_key`) when the file
    has it, else the only cube of the file, whatever its name."""
    arrs = _arrays(path)
    if trained_key in arrs:
        return load_cube(path, trained_key)
    if sum(v.ndim == 3 for v in arrs.values()) != 1:
        want = f"the one named {trained_key!r} in training" if trained_key else "only one"
        raise ValueError(f"cannot pick the cube among {sorted(arrs)}: save {want}")
    return load_cube(path)


# --------------------------------------------------------------------------- splitting


def _close(r, c, r2, c2, patch) -> np.ndarray:
    """For every pixel (r, c): does its patch share an input pixel with the patch of one of (r2, c2)?

    Two windows of side `patch` = 2 radius + 1 share no pixel when the Chebyshev distance of their
    centres is at least `patch` (arXiv:2609.01786: d >= 2 r + 1). Patches at the border of the scene
    are filled by reflection, which only repeats pixels of the same window."""
    out = np.zeros(len(r), dtype=bool)
    if not len(r2) or not len(r):
        return out
    from scipy.ndimage import maximum_filter1d

    reach = patch - 1
    r0, c0 = r2.min() - reach, c2.min() - reach
    grid = np.zeros((r2.max() + reach - r0 + 1, c2.max() + reach - c0 + 1), dtype=np.uint8)
    grid[r2 - r0, c2 - c0] = 1
    for axis in (0, 1):
        grid = maximum_filter1d(grid, 2 * reach + 1, axis=axis, mode="constant")
    y, x = r - r0, c - c0
    inside = (y >= 0) & (y < grid.shape[0]) & (x >= 0) & (x < grid.shape[1])
    out[inside] = grid[y[inside], x[inside]] > 0
    return out


def _wanted(n: int, frac, per_class) -> tuple[int, int]:
    """(training, validation) pixels wanted of a class with `n` pixels. Counts per class take at most
    half of the class for training and half of the rest for validation: 50 + 50 of the 20 pixels of
    Oats (Indian Pines) become the usual 10 + 5."""
    if per_class:
        a = max(1, min(per_class[0], n // 2))
        return a, min(per_class[1], (n - a) // 2)
    return max(MIN_PART, round(frac[0] * n)), max(MIN_PART, round(frac[1] * n))


# ---- the disjoint split: every class in compact groups of pixels, a patch apart from each other


def _groups(r, c, m: int, size: int, patch: int, rng, far: bool):
    """`m` compact groups of up to `size` of the pixels (r, c), at least `patch` apart, or None. A group
    is a start pixel and its nearest pixels, so it is a small connected region or a contiguous part of
    a large one; `far`: each start lies far from the groups before it."""
    free, dist, out = np.ones(len(r), dtype=bool), np.full(len(r), np.inf), []
    for k in range(m):
        idx = np.flatnonzero(free)
        if len(idx) < MIN_PART:
            return None
        s = idx[np.argmax(dist[idx])] if far and k else idx[rng.integers(len(idx))]
        dy, dx = np.abs(r - r[s]), np.abs(c - c[s])
        d = np.maximum(dy, dx)
        near = (d + 1e-3 * np.hypot(dy, dx))[idx]
        take = idx[np.argsort(near, kind="stable")[:size]]
        out.append(take)
        free &= ~_close(r, c, r[take], c[take], patch)
        dist = np.minimum(dist, d)
    return out


def _place_class(r, c, dev_ok, test_ok, want, patch, rng):
    """The groups for training and validation and the test pixels of one class, or None.

    `dev_ok` / `test_ok`: pixels that the classes before leave for the groups / for test. The best of
    many random placements: groups as large as wanted, and as many test pixels as possible."""
    n, dev = len(r), sum(want)
    idx = np.flatnonzero(dev_ok)
    many = (6, 3, 2) if dev / 6 >= patch**2 else (3, 2)
    best = None
    for t in range(TRIALS * (4 if n <= 300 else 1) if len(idx) >= 2 * MIN_PART else 0):
        m = many[t % len(many)]
        n_val = _n_val(m, want)
        full = max(-(-want[0] // (m - n_val)), -(-want[1] // n_val), 1)
        shrink = (1, 1, 0.75, 0.5, 0.3, 0.1)[rng.integers(6)] if full < 4 * patch**2 else 1
        size = max(min(MIN_PART, full), round(full * shrink))
        got = _groups(r[idx], c[idx], m, size, patch, rng, bool(rng.integers(2)))
        if got is None:
            continue
        got = [idx[g] for g in got]
        used = np.concatenate(got)
        test = test_ok & ~_close(r, c, r[used], c[used], patch)
        if test.sum() < MIN_PART:
            continue
        score = (
            min(1, min(map(len, got)) / full) ** 0.5
            + min(1, test.sum() / max(1, n - dev)) ** 0.5
            + (0.05 if m > 2 else 0)
        )
        if best is None or score > best[0]:
            best = (score, got, test)
    return best and best[1:]


def _n_val(m: int, want) -> int:
    """How many of the `m` groups of a class are for validation."""
    return min(max(round(m * want[1] / max(sum(want), 1)), 1), m - 1)


def _place(rows, cols, labels, wants, patch, seed, drop=False):
    """Groups and test pixels of all classes: `(test, (groups, small, wants, order, near))`, the second
    part is the input of `_assign`. `groups`: (class, pixel numbers); a class in `small` {class: why}
    cannot be split: all its pixels are one group, or with `drop` none.

    The smallest class chooses first. A class that could be split alone, but not next to the ones
    before it, moves to the front (`RESTARTS` times before one is given up); one that cannot be split comes before
    all others, so that it takes no test pixels from a class that has already chosen."""
    size = np.bincount(labels).tolist()
    order = sorted(range(len(size)), key=size.__getitem__)
    small: dict[int, str] = {}
    moves = tries = 0
    while True:
        rng = np.random.default_rng([seed, tries])  # another try draws other groups
        tries += 1
        groups = [] if drop else [(k, np.flatnonzero(labels == k)) for k in small]
        test, no_dev, no_test = (np.zeros(len(rows), dtype=bool) for _ in range(3))
        for _, idx in groups:
            no_test |= _close(rows, cols, rows[idx], cols[idx], patch)
        failed = None
        for k in order:
            idx = np.flatnonzero(labels == k)
            r, c = rows[idx], cols[idx]
            got = _place_class(r, c, ~no_dev[idx], ~no_test[idx], wants[k], patch, rng)
            if got is None:
                failed = k
                break
            groups += [(k, idx[g]) for g in got[0]]
            test[idx[got[1]]] = True
            used = idx[np.concatenate(got[0])]
            no_test |= _close(rows, cols, rows[used], cols[used], patch)
            no_dev |= _close(rows, cols, r[got[1]], c[got[1]], patch)
        if failed is None:
            place = (groups, small, wants, [*small, *order], _nearness(rows, cols, groups, patch))
            lost = _assign(*place, seed)[2] if order else []
            if not lost:
                return test, place
            failed = lost[0]
        idx = np.flatnonzero(labels == failed)
        every = np.ones(len(idx), dtype=bool)
        r, c = rows[idx], cols[idx]
        alone = _place_class(r, c, every, every, wants[failed], patch, rng) is not None
        order.remove(failed)
        if alone and moves < RESTARTS:
            moves += 1
            order = [failed, *sorted(order, key=size.__getitem__)]
        else:
            small[failed] = _why(r, c, patch, alone)
            moves = 0


def _nearness(rows, cols, groups, patch) -> np.ndarray:
    """[group, pixel]: is the pixel less than a patch away from the group?"""
    near = np.zeros((len(groups), len(rows)), dtype=bool)
    for i, (_, g) in enumerate(groups):
        near[i] = _close(rows, cols, rows[g], cols[g], patch)
    return near


def _why(r, c, patch: int, alone: bool) -> str:
    """Why a class cannot be split without sharing pixels."""
    box = f"its {len(r)} pixels lie within {np.ptp(r) + 1} x {np.ptp(c) + 1} pixels"
    if alone:
        return f"{box}, too close to the parts of the neighbouring classes"
    return (f"{box}, and training, validation and test need three groups of at least {MIN_PART} "
            f"pixels that are {patch} pixels apart")  # fmt: skip


def _keep_apart(groups, part, order, near) -> list[np.ndarray]:
    """What is left of every group when validation and training pixels that are less than a patch apart
    are not both used: the class that comes first in `order` keeps its pixels."""
    taken = [np.zeros(near.shape[1], dtype=bool) for _ in range(2)]  # near a kept group of the part
    left = [np.zeros(0, dtype=np.int64)] * len(groups)
    rank = {k: i for i, k in enumerate(order)}
    for i in sorted(range(len(groups)), key=lambda i: rank[groups[i][0]]):
        idx = groups[i][1]
        left[i] = idx[~taken[1 - part[i]][idx]]
        if len(left[i]):
            taken[part[i]] |= near[i]
    return left


def _assign(groups, small, wants, order, near, seed):
    """Training (0) or validation (1) for every group: `(part, what is left of each group, classes
    without pixels in one of the two)`.

    Every class gives its share of groups to validation. The choice is random, then improved class by
    class so that few pixels of one part lie near the other part; the best of 20 starts."""
    from itertools import combinations

    rng = np.random.default_rng(seed)
    rank = np.array([order.index(k) for k, _ in groups])
    cost = np.array([[near[j][idx].mean() for j in range(len(groups))] for _, idx in groups])
    cost = np.where(
        rank[:, None] > rank[None, :], cost, 0
    )  # who comes later in `order` loses pixels
    cost = cost + cost.T
    mine = {k: [i for i, (c, _) in enumerate(groups) if c == k] for k in order if k not in small}
    best = None
    for _ in range(20):
        part = np.zeros(len(groups), dtype=np.int64)
        for k, own in mine.items():
            part[rng.permutation(own)[: _n_val(len(own), wants[k])]] = 1
        for _ in range(3):
            for k in rng.permutation(list(mine)):
                own = mine[int(k)]
                options = []
                for val in combinations(own, int(part[own].sum())):
                    trial = part.copy()
                    trial[own] = 0
                    trial[list(val)] = 1
                    loss = sum(cost[i][trial != trial[i]].sum() for i in own)
                    options.append((round(float(loss), 6), rng.random(), trial))
                part = min(options, key=lambda o: o[:2])[2]
        left = _keep_apart(groups, part, order, near)
        n = {k: [sum(len(left[i]) for i in own if part[i] == p) for p in (0, 1)]
             for k, own in mine.items()}  # fmt: skip
        lost = [k for k, v in n.items() if min(v) < min(MIN_PART, *wants[k])]
        kept = sum(min(1, v[p] / max(1, wants[k][p])) for k, v in n.items() for p in (0, 1))
        if best is None or (-len(lost), kept) > best[0]:
            best = ((-len(lost), kept), (part, left, lost))
        if not lost:
            break
    return best[1]


def _disjoint(rows, cols, labels, seed, test_seed, frac, per_class, patch, drop):
    """Part of every pixel (-1: left out) of the disjoint split, and the classes that cannot be split.

    `test_seed` places the groups and the test pixels, `seed` says which groups are for validation: the
    splits of one design share the test pixels."""
    wants = [_wanted(int(n), frac, per_class) for n in np.bincount(labels)]
    test, place = _place(rows, cols, labels, wants, patch, test_seed, drop)
    groups, small = place[:2]
    if len(wants) - len(small) < 2:
        raise ValueError(
            f"--split disjoint can put only {len(wants) - len(small)} of {len(wants)} classes into "
            f"training, validation and test without shared pixels at --patch {patch}. Use a smaller "
            "--patch, a scene with more labelled ground, or --split pixel (as many papers do; the "
            "scores are then optimistic and DLNet says so)"
        )
    part, left, lost = _assign(*place, seed)
    if lost:  # this seed found no choice for every class: the one of the first split has one
        part, left, _ = _assign(*place, test_seed)
    sid = np.where(test, 2, -1)
    rng = np.random.default_rng(seed)
    for k, want in enumerate(wants):
        for p in (0, 1):
            own = [left[i] for i, (c, _) in enumerate(groups) if c == k and part[i] == p]
            idx = np.concatenate(own) if own else np.zeros(0, dtype=np.int64)
            if per_class and k not in small and len(idx) > want[p]:  # the exact count
                idx = np.sort(rng.permutation(idx)[: want[p]])
            sid[idx] = p
    return sid, small


# ---- splits by pixel, by block and from a file


def _pixel(labels, seed, test_seed, frac, per_class):
    """Part of every pixel of the stratified random split."""
    sid = np.empty(len(labels), dtype=np.int64)
    rng, again = np.random.default_rng(test_seed), np.random.default_rng(seed)
    for c in range(labels.max() + 1):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n = len(idx)
        if per_class:
            ntr, nva = _wanted(n, None, per_class)
        else:
            ntr = min(max(round(frac[0] * n), min(3, max(n - 2, 1))), n)
            nva = min(max(round(frac[1] * n), 1 if n >= 3 else 0), n - ntr)
        if seed != test_seed:  # another split of one design: the same test pixels
            idx[: ntr + nva] = again.permutation(idx[: ntr + nva])
        sid[idx[:ntr]], sid[idx[ntr : ntr + nva]], sid[idx[ntr + nva :]] = 0, 1, 2
    return sid


def _blocks(gt, rows, cols, labels, seed, frac, patch, block):
    """(part, keep) of every pixel of the block split."""
    from scipy.ndimage import maximum_filter, minimum_filter

    K, (H, W) = labels.max() + 1, gt.shape
    nby, nbx = -(-H // block), -(-W // block)
    nb = nby * nbx
    bid = (np.arange(H)[:, None] // block) * nbx + (np.arange(W)[None, :] // block)
    best = None
    for t in range(300):
        order = np.random.default_rng(seed * 1000 + t).permutation(nb)
        ntr, nva = max(1, round(frac[0] * nb)), max(1, round(frac[1] * nb))
        bsplit = np.full(nb, 2)
        bsplit[order[:ntr]] = 0
        bsplit[order[ntr : ntr + nva]] = 1
        smap = bsplit[bid]
        s = smap[rows, cols]
        cov = tuple(len(np.unique(labels[s == k])) for k in (0, 2, 1))
        if best is None or cov > best[0]:
            best = (cov, smap)
        if cov[0] == K and cov[1] == K:
            break
    smap = best[1]
    r = patch // 2
    same = minimum_filter(smap, size=2 * r + 1, mode="nearest") == maximum_filter(
        smap, size=2 * r + 1, mode="nearest"
    )
    return smap[rows, cols], same[rows, cols]


VAL_SHARE = 0.2  # of the training pixels of a split file


def _val_from_train(rows, cols, labels, sid, per_class, patch, seed):
    """Take validation from the training pixels of a split file: `(part, words)`; part -1: left out.

    Per class one compact group whose patches share nothing with the rest of the training pixels: the
    training pixels around it are left out, but every class keeps at least half of its own. A class
    where that is impossible gives none. When training and test overlap already, or no class can give
    such a group, the pixels are taken at random."""
    sid, rng = sid.copy(), np.random.default_rng(seed)
    count = np.bincount(labels[sid == 0], minlength=labels.max() + 1)
    asked = per_class[1] if per_class else None
    want = [min(asked or max(1, round(VAL_SHARE * n)), n // 2) for n in count]
    tr, te = sid == 0, sid == 2
    if not _close(rows[te], cols[te], rows[tr], cols[tr], patch).any():
        out, none = sid.copy(), []
        for k in np.argsort(count, kind="stable"):
            best = None
            for _ in range(TRIALS if want[k] else 0):
                now = np.flatnonzero(out == 0)
                r, c, own = rows[now], cols[now], np.flatnonzero(labels[now] == k)
                s = own[rng.integers(len(own))]
                d = np.maximum(np.abs(r[own] - r[s]), np.abs(c[own] - c[s]))
                take = own[np.argsort(d, kind="stable")[: want[k]]]
                lost = _close(r, c, r[take], c[take], patch)
                left = np.bincount(labels[now][~lost], minlength=len(count))
                if (2 * left >= count).all() and (best is None or lost.sum() < best[0]):
                    best = (lost.sum(), now[take], now[lost])
            if best is None:
                none.append(int(k))
            else:
                out[best[2]], out[best[1]] = -1, 1
        if (out == 1).any():
            return out, (f"compact groups that share no pixel with the training patches; "
                         f"{int((out == -1).sum())} training pixels next to them are left out"), none  # fmt: skip
    for k, n in enumerate(want):
        sid[rng.permutation(np.flatnonzero((labels == k) & (sid == 0)))[:n]] = 1
    return sid, "at random, because groups without shared pixels are not possible", []


def _from_masks(gt, masks, per_class, patch, seed):
    """Rows, columns, classes, labels and parts of a split file (`load_split`)."""
    where = {k: masks.get(k) for k in ("train", "val", "test")}
    sid_map = np.full(gt.shape, -1)
    for p, m in enumerate(where.values()):
        if m is not None:
            sid_map[np.asarray(m) > 0] = p
    rows, cols = np.nonzero((gt > 0) & (sid_map >= 0))
    classes, labels = np.unique(gt[rows, cols], return_inverse=True)
    sid, notes = sid_map[rows, cols], {}
    if where["val"] is None:
        sid, how, none = _val_from_train(rows, cols, labels, sid, per_class, patch, seed)
        n = int((sid == 1).sum())
        notes["val_note"] = f"the {n} validation pixels were taken from the training pixels: {how}"
        if none:
            some = ", ".join(str(classes[k]) for k in none)
            notes["val_note"] += (f". Class(es) {some} have no validation pixels: a group of them would "
                                  "share pixels with their training patches")  # fmt: skip
    return rows, cols, classes, labels, sid, notes


def make_split(gt, mode, seed, frac, patch, block, per_class=None, small="keep-train", masks=None):
    """Split labeled pixels into train/val/test (ids 0/1/2).

    pixel: stratified random split per class (common in the literature, but the patches of
           train and test pixels overlap, so accuracy can be inflated).
    disjoint: per class compact groups of pixels, the parts at least `patch` pixels apart (Chebyshev),
           so that no two parts share an input pixel; every class that has room is in all parts.
    block: the image is cut into square blocks; whole blocks go to one split, and pixels whose
           patch window touches another split are dropped, so no patch crosses a split boundary.
    file:  the maps `masks` {train, test, val or None}.
    per_class: (training, validation) pixels per class instead of `frac` (pixel, disjoint).
    small: a class that `disjoint` cannot split stays in training only (`keep-train`) or is left out
           of the problem (`drop`).
    Returns rows, cols, labels (0-based dense), split_id, keep mask, info.
    """
    if mode not in ("pixel", "disjoint", "block", "file"):
        raise ValueError(f"split must be 'pixel', 'disjoint', 'block' or 'file', got {mode!r}")
    fixed = core._FIXED_TEST if mode != "block" else None
    if fixed is not None:  # an extra split of a design keeps the test pixels of the first one
        core.FIXED_TEST_USED += 1
    test_seed = seed if fixed is None else fixed
    notes: dict = {}
    n_labeled = int((gt > 0).sum())
    if mode == "file":
        rows, cols, classes, labels, sid, notes = _from_masks(gt, masks, per_class, patch, seed)
    else:
        rows, cols = np.nonzero(gt > 0)
        classes, labels = np.unique(gt[rows, cols], return_inverse=True)
    if mode == "pixel":
        sid = _pixel(labels, seed, test_seed, frac, per_class)
    if mode == "disjoint":
        drop = small == "drop"
        sid, none = _disjoint(rows, cols, labels, seed, test_seed, frac, per_class, patch, drop)
        notes["small_classes"] = [
            {"class": int(classes[k]), "pixels": int((labels == k).sum()), "why": none[k]}
            for k in sorted(none)
        ]
        if drop and none:
            stay = ~np.isin(labels, list(none))
            rows, cols, sid = rows[stay], cols[stay], sid[stay]
            classes, labels = np.unique(gt[rows, cols], return_inverse=True)
    if mode == "block":
        sid, keep = _blocks(gt, rows, cols, labels, seed, frac, patch, block)
    else:
        keep = sid >= 0
    info = {"n_labeled": n_labeled, "classes": classes.tolist(), **notes}
    info["n_dropped_by_margin"] = int((~keep).sum())
    return rows, cols, labels, sid, keep, info


def _units(gt, r, c, side: int, by_region: bool) -> np.ndarray:
    """A cluster number for every pixel (r, c): neighbouring pixels are not independent samples.

    `by_region`: the connected region of its class, cut into parts of about `side` x `side`; else the
    square block of the scene."""
    if not by_region:
        return (r // side) * (gt.shape[1] // side + 1) + c // side
    from scipy.ndimage import find_objects, label

    region, first = np.zeros(gt.shape, dtype=np.int64), 0
    for k in np.unique(gt[r, c]):
        lab, n = label(gt == k, structure=np.ones((3, 3)))
        region += np.where(lab > 0, lab + first, 0)
        first += n
    cells = np.zeros(gt.shape, dtype=np.int64)
    for i, box in enumerate(find_objects(region)):
        h, w = (s.stop - s.start for s in box)
        ny, nx = max(1, round(h / side)), max(1, round(w / side))
        cell = (np.arange(h)[:, None] * ny // h) * nx + np.arange(w)[None, :] * nx // w
        here = region[box] == i + 1
        cells[box][here] = cell[here]
    pair = np.stack([region[r, c], cells[r, c]], 1)
    return np.unique(pair, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _class_pixels(gt, classes, y, s) -> list[dict]:
    """Pixels per class and part; `left_out`: labelled pixels that no part uses."""
    out = []
    for k, name in enumerate(classes):
        n = {p: int(((y == k) & (s == i)).sum()) for i, p in enumerate(("train", "val", "test"))}
        out.append({"class": name, **n, "left_out": int((gt == name).sum()) - sum(n.values())})
    return out


# ------------------------------------------------------------------------ split files


def class_names(classes, path, gt_path=None) -> dict[str, str] | None:
    """{class number: name} from an array `class_names` or `label_names` of the ground-truth file or of the
    data file: one name per class, or one more when 0 (unlabelled) has a name too. None without them."""
    keys = ("class_names", "label_names")
    for p in (gt_path, path):
        found: dict = {}
        try:
            if str(p).lower().endswith(".mat"):
                from scipy.io import loadmat

                found = loadmat(p, variable_names=keys)
            elif str(p).lower().endswith(".npz"):
                with np.load(p) as z:
                    found = {k: z[k] for k in keys if k in z.files}
        except Exception:  # noqa: BLE001 - scipy has errors of its own for a damaged file; names are an extra
            found = {}
        for k in keys:
            names = [_text(v) for v in np.asarray(found.get(k, [])).ravel()]
            if len(names) in (len(classes), len(classes) + 1):
                names = names[len(names) - len(classes) :]
                return {str(c): n for c, n in zip(classes, names, strict=True)}
    return None


def _text(name) -> str:
    """A name out of a cell of a .mat file or an array of strings."""
    return str(name.ravel()[0] if isinstance(name, np.ndarray) and name.size else name).strip()


NAMES = {  # the names of the maps in a split file; the others are those of published masks
    "train": ("train", "TR", "train_gt", "TRLabel"),
    "test": ("test", "TE", "test_gt", "TSLabel"),
    "val": ("val",),
}


def _maps_of(path: str) -> dict[str, np.ndarray]:
    """The maps of a split file, or of two files `train.mat,test.mat`."""
    from pathlib import Path

    files = [path] if Path(path).exists() else [p.strip() for p in path.split(",")]
    for f in files:
        if not Path(f).exists():
            raise ValueError(
                f"--split-file {f}: file not found (one file with the maps train and test, or two "
                "files: train.mat,test.mat)"
            )
    if len(files) == 2:
        maps = {}
        for part, f in zip(("train", "test"), files, strict=True):
            flat = {k: v for k, v in _arrays(f).items() if v.ndim == 2 and min(v.shape) > 1}
            if len(flat) != 1:
                raise ValueError(f"--split-file: {f} must hold one map (height, width), it has "
                                 f"{', '.join(sorted(flat)) or 'none'}")  # fmt: skip
            maps[part] = next(iter(flat.values()))
        return maps
    arrs = _arrays(path)
    maps = {p: arrs[n] for p, names in NAMES.items() for n in names[::-1] if n in arrs}
    if missing := [p for p in ("train", "test") if p not in maps]:
        raise ValueError(
            f"--split-file {path} has no map {missing[0]!r}: it has {', '.join(sorted(arrs))}. Save two "
            "integer maps of the size of the ground truth (class number, 0 = not used): "
            "numpy.savez('split.npz', train=train, test=test)"
        )
    return maps


def load_split(path: str, gt: np.ndarray) -> dict[str, np.ndarray | None]:
    """The maps {train, val or None, test} of `--split-file`, checked against the ground truth. A map
    of 0 and 1 gives positions only; its labels are those of the ground truth."""
    maps = _maps_of(str(path))
    for part, m in maps.items():
        if m.shape != gt.shape:
            turned = " It looks transposed: save its .T." if m.shape == gt.shape[::-1] else ""
            raise ValueError(f"--split-file: the map {part!r} has the shape {m.shape}, the ground truth "
                             f"{gt.shape}; both must cover the same scene.{turned}")  # fmt: skip
        m = maps[part] = np.rint(m).astype(np.int64)
        if not (m > 0).any() and part != "val":
            raise ValueError(f"--split-file: the map {part!r} is empty (no pixel above 0)")
        off = (m > 0) & (gt <= 0)
        if off.any():
            r, c = np.argwhere(off)[0]
            raise ValueError(
                f"--split-file: {int(off.sum())} pixel(s) of the map {part!r} are unlabelled in the "
                f"ground truth, the first at row {r}, column {c} (counted from 0): use the ground "
                "truth that belongs to the maps, or set those pixels of the map to 0"
            )
        wrong = (m > 0) & (m != gt)
        if m.max(initial=0) > 1 and wrong.any():
            r, c = np.argwhere(wrong)[0]
            raise ValueError(
                f"--split-file: {int(wrong.sum())} pixel(s) of the map {part!r} have another class than "
                f"the ground truth, the first at row {r}, column {c} (counted from 0): {m[r, c]} instead "
                f"of {gt[r, c]}. Use the same class numbers in both, or a map of 0 and 1"
            )
    for a, b in (("train", "test"), ("train", "val"), ("val", "test")):
        both = (maps.get(a, np.zeros(1)) > 0) & (maps.get(b, np.zeros(1)) > 0)
        if both.any():
            raise ValueError(f"--split-file: {int(both.sum())} pixel(s) are in both maps {a!r} and {b!r}: "
                             "each pixel belongs to one part, set it to 0 in the other map")  # fmt: skip
    return {k: maps.get(k) for k in ("train", "val", "test")}


def save_split(path: str, data: dict, gt: np.ndarray) -> None:
    """Write the split of `data` as three maps (class number, 0 = not used) for `--split-file`."""
    maps = {}
    for part in ("train", "val", "test"):
        flat = np.zeros(gt.size, dtype=np.int32)
        flat[data["split"][part]] = gt.reshape(-1)[data["split"][part]]
        maps[part] = flat.reshape(gt.shape)
    p = str(path).lower()
    if p.endswith(".mat"):
        from scipy.io import savemat

        savemat(path, maps, do_compression=True)
    elif p.endswith(".npz"):
        np.savez_compressed(path, train=maps["train"], val=maps["val"], test=maps["test"])
    else:
        raise ValueError(f"--save-split {path}: give a name that ends in .npz or .mat")


def pack_parts(data: dict, shape) -> dict:
    """The split of `data` as text for config.yaml (a split that came from a file)."""
    import base64
    import zlib

    flat = np.zeros(int(np.prod(shape[:2])), dtype=np.uint8)
    for i, part in enumerate(("train", "val", "test"), 1):
        flat[data["split"][part]] = i
    text = base64.b64encode(zlib.compress(flat.tobytes(), 9)).decode("ascii")
    return {"shape": [int(v) for v in shape[:2]], "zlib": text}


def _unpack_parts(doc: dict, gt: np.ndarray) -> dict[str, np.ndarray]:
    """The maps {train, val, test} of `pack_parts`."""
    import base64
    import zlib

    if list(gt.shape) != list(doc["shape"]):
        raise ValueError(
            f"this package was made from a split file for a scene of {doc['shape'][0]} x "
            f"{doc['shape'][1]} pixels, the ground truth has {gt.shape[0]} x {gt.shape[1]}"
        )
    flat = np.frombuffer(zlib.decompress(base64.b64decode(doc["zlib"])), dtype=np.uint8)
    return {p: flat.reshape(gt.shape) == i for i, p in enumerate(("train", "val", "test"), 1)}


# ------------------------------------------------------------------------ tensor rank


def multilinear_rank(cube: np.ndarray, energy: float = 0.99, max_dim: int = 4000) -> list[int]:
    """The multilinear rank at one share of the energy, see `multilinear_ranks`."""
    return multilinear_ranks(cube, (energy,), max_dim)[0]


def multilinear_ranks(cube: np.ndarray, energies, max_dim: int = 4000) -> list[list[int]]:
    """Estimate the multilinear (Tucker/HOSVD) rank: singular-value energy of each mode unfolding, one
    rank (rows, columns, bands) per share in `energies` from the same three decompositions.

    The means and the energies are float64 (a float32 running sum over a large scene is off by more
    than a small signal on a large offset); a constant cube has rank 1 in every mode."""
    dtype = np.result_type(cube.dtype, np.float32)
    X = cube - cube.mean(axis=(0, 1), keepdims=True, dtype=np.float64).astype(dtype)
    out: list[list[int]] = [[] for _ in energies]
    for mode in range(3):
        M = np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)
        if M.shape[1] > max_dim:  # subsample columns for speed
            M = M[:, np.random.default_rng(0).choice(M.shape[1], max_dim, replace=False)]
        M = M.astype(np.float64)
        w = np.linalg.eigvalsh(M @ M.T)[::-1].clip(0)
        for ranks, energy in zip(out, energies):
            r = int(np.searchsorted(np.cumsum(w), energy * w.sum())) + 1
            ranks.append(min(r, len(w)))
    return out


# ---------------------------------------------------------------------------- patches


class PatchStore:
    """Lazy patches: indexing returns [n, C, p, p] gathered from the padded cube."""

    def __init__(self, cube_pad: torch.Tensor, rows, cols, patch: int):
        self.r = patch // 2
        self.cube = cube_pad  # [H+2r, W+2r, C]
        self.rows = torch.as_tensor(rows) + self.r
        self.cols = torch.as_tensor(cols) + self.r
        self.off = torch.arange(-self.r, self.r + 1)

    def __len__(self):
        return len(self.rows)

    @property
    def device(self):
        return self.cube.device

    @property
    def nbytes(self) -> int:
        return self.cube.nbytes + self.rows.nbytes + self.cols.nbytes

    def to(self, device):
        """The same patches gathered on `device` (a GPU cuts patches itself, no host copy)."""
        out = PatchStore.__new__(PatchStore)
        out.r, out.cube = self.r, self.cube.to(device)
        out.rows, out.cols, out.off = (t.to(device) for t in (self.rows, self.cols, self.off))
        return out

    def __getitem__(self, idx):
        idx = torch.as_tensor(idx, device=self.rows.device)
        ys = self.rows[idx][:, None] + self.off[None, :]
        xs = self.cols[idx][:, None] + self.off[None, :]
        return self.cube[ys[:, :, None], xs[:, None, :]].permute(0, 3, 1, 2).contiguous()


def _block_sizes(split, block, patch):
    """Block sizes to try: the requested one, then smaller ones (a quarter less each time, never
    below patch + 2: a smaller block has no pixel whose patch stays inside it). A coarse block
    grid of a small scene can put all of one class into the validation/test blocks; smaller
    blocks spread the classes over the splits. Whole blocks still go to one split and patches that
    touch another split are dropped, so the split stays leak-free at every size."""
    sizes = [block]
    while split == "block" and max(sizes[-1] * 3 // 4, patch + 2) < sizes[-1]:
        sizes.append(max(sizes[-1] * 3 // 4, patch + 2))
    return sizes


def build(cube, gt, split="pixel", seed=0, patch=9, pca=30, frac=None, block=16, per_class=None,
          small="keep-train", masks=None) -> dict:  # fmt: skip
    """Split (see `make_split`), fit the spectral stem on TRAIN pixels only, and return the data dict
    for Trainer."""
    frac = tuple(frac) if frac else DEFAULT_FRAC.get(split, ())
    best = None
    for b in _block_sizes(split, block, patch):
        cand = make_split(gt, split, seed, frac, patch, b, per_class, small, masks)
        sid_k = cand[3][cand[4]]
        n_cls = len(np.unique(cand[2][cand[4]][sid_k == 0]))
        usable = all(np.any(sid_k == i) for i in (0, 1, 2))
        if best is None or (usable, n_cls) > best[0]:  # earlier (larger) blocks win ties
            best = ((usable, n_cls), b, cand)
        if usable and n_cls == len(cand[5]["classes"]):
            break  # every class is in train
    assert best is not None  # _block_sizes always yields at least the requested size
    _, block, (rows, cols, labels, sid, keep, info) = best  # the block size actually used
    r, c, y, s = rows[keep], cols[keep], labels[keep], sid[keep]
    tr = s == 0
    way_out = {
        "file": "add pixels to the maps of --split-file",
        "block": "use a smaller --block-size / --patch, a larger --frac, or --split disjoint",
    }.get(split, "use a smaller --patch, a larger --frac, or more labelled pixels")
    sizes = {n: int((s == i).sum()) for n, i in (("train", 0), ("val", 1), ("test", 2))}
    if min(sizes.values()) == 0:
        raise ValueError(f"a split is empty ({sizes}); {way_out}")

    seen = np.unique(y[tr])
    if len(seen) < 2:  # no classifier (nor a reference) can be fitted on one class
        K = len(info["classes"])
        miss = [info["classes"][k] for k in range(K) if k not in set(seen.tolist())]
        raise ValueError(
            f"the {split} split leaves only {len(seen)} class in the training set "
            f"({int(tr.sum())} training pixels; classes missing from train: {miss}): {way_out}"
        )

    spec = cube[r[tr], c[tr]].astype(np.float64)
    mean, std = spec.mean(0), core.spread(spec)
    Z = (spec - mean) / std
    B = cube.shape[2]
    if pca and pca < B:
        _, sv, vt = np.linalg.svd(Z, full_matrices=False)
        # directions the training pixels span: with fewer pixels than components the last ones are
        # rounding noise, and other pixels became inputs of a million there (BUG-095)
        k = max(1, min(pca, int((sv > 1e-6 * sv[0]).sum())))
        V = vt[:k].T
        info["pca_energy_kept"] = float(np.sum(sv[:k] ** 2) / (np.sum(sv**2) or 1.0))
    else:
        k, V = B, np.eye(B)
        info["pca_energy_kept"] = 1.0
    scale = core.spread(Z @ V)
    cube_t = (((cube - mean) / std) @ V / scale).astype(np.float32)

    p = patch // 2
    pad = torch.from_numpy(np.pad(cube_t, ((p, p), (p, p), (0, 0)), mode="reflect"))
    K = len(info["classes"])
    d = {
        "task": "classification",
        "classes": info["classes"],
        "in_dim": int(k),
        "out_dim": K,
        "seed": seed,
        "primary": "accuracy",
        "patch": patch,
        "split_mode": split,
        "units": {},
        "y_raw": {},
        "Xnp": {},
        "preprocess": {
            "type": "hsi",
            "mean": mean,
            "std": std,
            "components": V,
            "scale": scale,
            "patch": patch,
        },
    }
    unit = _units(gt, r, c, block if split == "block" else max(16, 2 * patch), split != "block")
    for name, sp in (("tr", 0), ("va", 1), ("te", 2)):
        m = s == sp
        if sp:
            d["units"][name] = unit[m]
        d["X" + name] = PatchStore(pad, r[m], c[m], patch)
        d["y" + name] = torch.from_numpy(y[m].astype(np.int64))
        d["y_raw"][name] = y[m].astype(np.int64)
        d["Xnp"][name] = cube_t[r[m], c[m]]
    info.update(
        cube_shape=list(cube.shape),
        bands=int(B),
        pca_components=int(k),
        n_train=int(tr.sum()),
        n_val=int((s == 1).sum()),
        n_test=int((s == 2).sum()),
        classes_missing_train=sorted(set(range(K)) - set(y[tr].tolist())),
        classes_missing_test=sorted(set(range(K)) - set(y[s == 2].tolist())),
        frac=list(frac),
        block=block,
        overlap={
            name: float(_close(r[s == i], c[s == i], r[tr], c[tr], patch).mean())
            for name, i in (("val", 1), ("test", 2))
        },
        class_pixels=_class_pixels(gt, info["classes"], y, s),
    )
    d["info"] = info
    flat = r * cube.shape[1] + c  # row * width + column of every kept pixel, in the cube
    d["split"] = {"unit": "pixel", "train": flat[s == 0], "val": flat[s == 1], "test": flat[s == 2]}
    return d


def rebuild(cube, gt, cfg: dict) -> dict:
    """The data of an exported package: `build` with the settings of its config.yaml. A config of an
    older version has fewer settings and gives the split it always gave."""
    dc = cfg["data"]
    new = {k: dc[k] for k in ("per_class", "small") if k in dc}
    if "parts" in dc:
        new["masks"] = _unpack_parts(dc["parts"], gt)
    d = build(
        cube, gt, split=dc["split"], seed=cfg["split_seed"], patch=dc["patch"], pca=dc["pca"],
        frac=dc["frac"], block=dc["block"], **new,
    )  # fmt: skip
    d["class_names"] = dc.get("class_names")
    return d
