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

DEFAULT_FRAC = {"pixel": (0.1, 0.1, 0.8), "block": (0.25, 0.1, 0.65)}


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


def make_split(gt, mode, seed, frac, patch, block):
    """Split labeled pixels into train/val/test (ids 0/1/2).

    pixel: stratified few-shot split per class (common in the literature, but the patches of
           train and test pixels overlap, so accuracy can be inflated).
    block: the image is cut into square blocks; whole blocks go to one split, and pixels whose
           patch window touches another split are dropped, so no patch crosses a split boundary.
    Returns rows, cols, labels (0-based dense), split_id, keep mask, info.
    """
    rows, cols = np.nonzero(gt > 0)
    raw = gt[rows, cols]
    classes = np.unique(raw)
    labels = np.searchsorted(classes, raw)
    K = len(classes)
    info = {"n_labeled": len(rows), "classes": classes.tolist()}
    if mode == "pixel":
        rng = np.random.default_rng(seed)
        sid = np.empty(len(rows), dtype=np.int64)
        for c in range(K):
            idx = rng.permutation(np.nonzero(labels == c)[0])
            n = len(idx)
            ntr = min(max(round(frac[0] * n), min(3, max(n - 2, 1))), n)
            nva = min(max(round(frac[1] * n), 1 if n >= 3 else 0), n - ntr)
            sid[idx[:ntr]] = 0
            sid[idx[ntr : ntr + nva]] = 1
            sid[idx[ntr + nva :]] = 2
        keep = np.ones(len(rows), dtype=bool)
    elif mode == "block":
        from scipy.ndimage import maximum_filter, minimum_filter

        H, W = gt.shape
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
        sid, keep = smap[rows, cols], same[rows, cols]
    else:
        raise ValueError(f"split must be 'pixel' or 'block', got {mode!r}")
    info["n_dropped_by_margin"] = int((~keep).sum())
    return rows, cols, labels, sid, keep, info


# ------------------------------------------------------------------------ tensor rank


def multilinear_rank(cube: np.ndarray, energy: float = 0.99, max_dim: int = 4000) -> list[int]:
    """Estimate the multilinear (Tucker/HOSVD) rank: singular-value energy of each mode unfolding.

    The means and the energies are float64 (a float32 running sum over a large scene is off by more
    than a small signal on a large offset); a constant cube has rank 1 in every mode."""
    dtype = np.result_type(cube.dtype, np.float32)
    X = cube - cube.mean(axis=(0, 1), keepdims=True, dtype=np.float64).astype(dtype)
    out = []
    for mode in range(3):
        M = np.moveaxis(X, mode, 0).reshape(X.shape[mode], -1)
        if M.shape[1] > max_dim:  # subsample columns for speed
            M = M[:, np.random.default_rng(0).choice(M.shape[1], max_dim, replace=False)]
        M = M.astype(np.float64)
        w = np.linalg.eigvalsh(M @ M.T)[::-1].clip(0)
        r = int(np.searchsorted(np.cumsum(w), energy * w.sum())) + 1
        out.append(min(r, len(w)))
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


def build(cube, gt, split="pixel", seed=0, patch=9, pca=30, frac=None, block=16) -> dict:
    """Split, fit the spectral stem on TRAIN pixels only, and return the data dict for Trainer."""
    frac = tuple(frac) if frac else DEFAULT_FRAC[split]
    best = None
    for b in _block_sizes(split, block, patch):
        cand = make_split(gt, split, seed, frac, patch, b)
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
    sizes = {n: int((s == i).sum()) for n, i in (("train", 0), ("val", 1), ("test", 2))}
    if min(sizes.values()) == 0:
        raise ValueError(
            f"a split is empty ({sizes}); use a smaller --block-size / --patch or larger --frac"
        )

    seen = np.unique(y[tr])
    if len(seen) < 2:  # no classifier (nor a reference) can be fitted on one class
        K = len(info["classes"])
        miss = [info["classes"][k] for k in range(K) if k not in set(seen.tolist())]
        raise ValueError(
            f"the {split} split leaves only {len(seen)} class in the training set "
            f"({int(tr.sum())} training pixels; classes missing from train: {miss}). "
            "Use a smaller --block-size or --patch (patches that touch another split are dropped), "
            "a larger --frac, or more labelled pixels"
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
    for name, sp in (("tr", 0), ("va", 1), ("te", 2)):
        m = s == sp
        d["X" + name] = PatchStore(pad, r[m], c[m], patch)
        d["y" + name] = torch.from_numpy(y[m].astype(np.int64))
        d["y_raw"][name] = y[m].astype(np.int64)
        d["Xnp"][name] = cube_t[r[m], c[m]]
    info.update(
        bands=int(B),
        pca_components=int(k),
        n_train=int(tr.sum()),
        n_val=int((s == 1).sum()),
        n_test=int((s == 2).sum()),
        classes_missing_train=sorted(set(range(K)) - set(y[tr].tolist())),
        classes_missing_test=sorted(set(range(K)) - set(y[s == 2].tolist())),
        frac=list(frac),
        block=block,
    )
    d["info"] = info
    flat = r * cube.shape[1] + c  # row * width + column of every kept pixel, in the cube
    d["split"] = {"unit": "pixel", "train": flat[s == 0], "val": flat[s == 1], "test": flat[s == 2]}
    return d
