"""Image restoration data: clean images or cubes -> (degraded, clean) pairs, their metrics and prediction.

Copied into every exported `image_restoration` package next to hsi_sr_data.py, which it uses (torch,
numpy; scipy for .mat files, Pillow for .png).

The given images are the truth. A known degradation makes the input of the network from them, so every
score compares with real pixels:

    denoising          y = x + n             n: `hsi_sr_data.corrupt` (white, per band, stripes, ...)
    deblurring         y = k * x + n         k: a kernel of `hsi_sr_data.blur_kernel`
    super_resolution   y = (k * x) down + n  as the plugin hsi_sr

A file with real pairs (`noisy` and `clean`) is used as it is: nothing is simulated.

Split: from 5 images on, whole images (60/20/20 with the seed; a group array keeps the frames of a video or
the images of a patient together), and validation and test images are scored whole. Fewer: fixed regions of
every scene, as in hsi_sr. The degradation acts on the whole image, patches are cut afterwards.
Noise: the validation and test noise depends only on the image number and the place of the regions, so it is
the same for every network, every seed and in an exported package. Training patches get new noise every time
they are read (`FreshNoise`).
Values: 8-bit images are divided by 255; other data by the largest training value (after shifting by the
smallest one if it is negative). PSNR and SSIM have peak 1 on that scale.
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch
from torch.nn import functional as F

try:
    from . import hsi_sr_data as D
except ImportError:  # pragma: no cover - an exported package (tested in a subprocess)
    import hsi_sr_data as D  # type: ignore[no-redef]

TASKS = ("denoising", "deblurring", "super_resolution")
PAIRS = "real_pairs"  # the task of a file with real pairs when none is named: nothing depends on it
FEW_BANDS = 4  # more: a cube, scored band by band, with SAM and ERGAS
SPLIT_BY_IMAGE = 5  # at least this many images: split whole images
MAX_TRAIN = 200_000_000  # numbers in the training patches (0.8 GB); more patches are thinned out
MAX_EVAL = (
    2**23
)  # pixels of a validation or test part (128 images of 256 x 256); more: their middle
LEVELS = "10,30,50,70"  # of QRNN3D, for every noise but white
TILE = 256  # a larger image is restored in overlapping tiles of this side


# -------------------------------------------------------------------------------------- files


def _images(a: np.ndarray, name: str) -> np.ndarray:
    """(N, H, W, C) from (N, H, W) or (N, H, W, C)."""
    if a.dtype.kind not in "buif":
        raise ValueError(f"{name} holds {a.dtype} values: save numbers")
    if a.ndim not in (3, 4):
        raise ValueError(f"{name} has the shape {a.shape}: images are (N, H, W) or (N, H, W, channels), one cube "
                         "(H, W, bands) needs --cube-key")  # fmt: skip
    a = a[..., None] if a.ndim == 3 else a
    if a.shape[1] <= FEW_BANDS < a.shape[3]:
        raise ValueError(
            f"{name} {a.shape} looks like channels first: save X.transpose(0, 2, 3, 1)"
        )
    return a


def pair_of(names) -> tuple[str, str] | None:
    """The names (degraded, clean) of the real pairs among the arrays of a file, or None."""
    for bad, good in (
        ("noisy", "clean"),
        ("input", "target"),
        ("noisy", "target"),
        ("input", "clean"),
    ):
        if bad in names and good in names:
            return bad, good
    return None


def read(path, keys: dict):
    """(clean, degraded or None, groups or None) of a training file. .mat and .npy, and any file with
    `cube_key`: cubes, as in hsi_sr. .npz: real pairs (`noisy` or `input`, with `clean` or `target`; or the
    arrays `x_key` and `y_key`), else the clean images `x_key`, `X` or `clean`. The array `photo`, which
    `dlnet import` writes when one photo gives several images, is the group unless `group_key` names another."""
    if keys.get("cube_key") or not str(path).lower().endswith(".npz"):
        if keys.get("group_key"):
            raise ValueError("--group-key names an array of an .npz file with X or with real pairs")
        return D.load(path, keys.get("cube_key"), nan_ok=True), None, None
    arrs = D._arrays(path)
    x, y, g = (keys.get(k) for k in ("x_key", "y_key", "group_key"))
    for k in filter(None, (x, y, g)):
        if k not in arrs:
            raise ValueError(f"{path}: array {k!r} not found (has {sorted(arrs)})")
    g = g or ("photo" if "photo" in arrs else None)
    pair = (x, y) if x and y else None if x else pair_of(arrs)
    groups = arrs[g] if g else None
    if pair:
        return _images(arrs[pair[1]], pair[1]), _images(arrs[pair[0]], pair[0]), groups
    if "noisy" in arrs and not x:
        raise ValueError(f"{path} has `noisy` without `clean`: real pairs need both")
    name = next((k for k in (x, "X", "clean") if k in arrs), None)
    if name is None:
        raise ValueError(f"{path}: need images `X` (or `clean`), or real pairs `noisy` and `clean`; the file has "
                         f"{sorted(arrs)}. Name your array with --x-key, or one cube (H, W, bands) with --cube-key")  # fmt: skip
    return _images(arrs[name], name), None, groups


# --------------------------------------------------------------------------------- degradation


def _case(noise, sigma, snr, bands: int, task: str) -> dict | None:
    """The noise options as a case of `hsi_sr_data.corrupt`, still without the standard deviation of an SNR."""
    if noise is None and sigma is None and snr is None and task != "denoising":
        return None
    kind = noise or "white"
    if kind not in D.NOISE_KINDS:
        raise ValueError(f"unknown noise {kind!r}: one of {D.NOISE_KINDS}")
    if sigma is not None and snr is not None:
        raise ValueError(
            "--noise-sigma and --noise-snr both set the level of the noise: give one of them"
        )
    try:
        levels = [float(v) for v in str(sigma or ("25" if kind == "white" else LEVELS)).split(",")]
    except ValueError:
        levels = []
    if not levels or not all(math.isfinite(v) and v >= 0 for v in levels):
        raise ValueError(
            f"--noise-sigma is a number like 25, or a list like {LEVELS} for noise per band; got {sigma!r}"
        )
    if kind != "white":
        if snr is not None:
            raise ValueError(
                f"--noise-snr is for white noise; the levels of {kind} are --noise-sigma {LEVELS}"
            )
        if bands < 3:
            raise ValueError(f"the noise {kind!r} is defined for cubes and needs at least 3 bands, got {bands}: use "
                             "--noise-sigma alone")  # fmt: skip
        return {"kind": kind, "levels": levels}
    if len(levels) > 1:
        raise ValueError(
            f"--noise-sigma {sigma}: white noise has one number; a list is for --noise per-band and the others"
        )
    return (
        {"kind": kind, "snr": float(snr)}
        if snr is not None
        else {"kind": kind, "std": levels[0] / 255}
    )


def _symmetric(mode: str | None, scale: int, kernel: dict) -> bool:
    """A mirrored or transposed image shows the same blur."""
    if mode in (None, "bicubic"):
        return True
    k = D.blur_kernel(mode, scale, **kernel, dtype=torch.float64)
    return all(torch.allclose(k, q, atol=1e-7) for q in (k.flip(0), k.flip(1), k.T))


class FreshNoise:
    """Training inputs without noise that get new noise every time they are read, like a tensor for
    `core.Trainer`. The draws follow torch's generator, so a run repeats with its seed and a resumed run
    goes on where it stopped. As an array: the inputs without noise."""

    def __init__(self, base: torch.Tensor, case: dict):
        self.base, self.noise = (
            base,
            json.dumps(case),
        )  # both enter the fingerprint of search.RunCache

    device = property(lambda self: self.base.device)
    nbytes = property(lambda self: self.base.nbytes)
    shape = property(lambda self: self.base.shape)

    def __len__(self):
        return len(self.base)

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.base, dtype=dtype)

    def to(self, device):
        return self  # noise is drawn on the CPU; the trainer moves the batches

    def __getitem__(self, idx):
        if not len(
            self.base[idx]
        ):  # the zero-cost proxies ask for batches a small set does not have
            return self.base[idx]
        rng, case = np.random.default_rng(int(torch.randint(2**62, (1,)))), json.loads(self.noise)
        return torch.from_numpy(np.stack([D.corrupt(x, rng, case) for x in self.base[idx].numpy()]))


# -------------------------------------------------------------------------------------- split


def _split_images(n: int, seed: int, groups) -> list[np.ndarray]:
    """The image numbers of the three parts."""
    if groups is None:
        parts = D._split(n, seed)
        if min(len(p) for p in parts) == 0:
            raise ValueError(f"a split of whole images needs at least 5 images, got {n}")
        return list(parts)
    if len(groups) != n or groups.ndim != 1:
        raise ValueError(
            f"--group-key must name one group per image ({n}), got the shape {groups.shape}"
        )
    ids, code = np.unique(groups, return_inverse=True)
    parts = D._split(len(ids), seed)
    if min(len(p) for p in parts) == 0:
        raise ValueError(f"a split by group needs at least 3 groups, got {len(ids)}")
    return [np.flatnonzero(np.isin(code, p)) for p in parts]


def _whole_layout(shape, order, patch, stride, scale, note):
    """The training patches and the whole validation and test images, and the size these are scored at."""
    _, h, w = shape
    at = {"tr": D._of_cubes(order[0], D._grid(h, w, patch, stride))}
    area = np.empty(shape, dtype=np.uint8)
    for code, o in enumerate(order):
        area[o] = code
    eh, ew = h, w
    if (count := max(len(order[1]), len(order[2])) * h * w) > MAX_EVAL:
        f, unit = math.sqrt(MAX_EVAL / count), 8 * scale
        eh, ew = (max(int(s * f) // unit * unit, unit) for s in (h, w))
        note.append(f"Validation and test images are scored on their middle {eh} x {ew} pixels, to keep the time of "
                    "one evaluation short.")  # fmt: skip
    r, c = (h - eh) // 2 // scale * scale, (w - ew) // 2 // scale * scale
    at.update(
        {p: D._of_cubes(o, np.array([[r, c]])) for p, o in (("va", order[1]), ("te", order[2]))}
    )
    return at, area, (eh, ew)


def _check(task, scale, degradation, blur, simulated, pairs):
    if task not in TASKS and not (pairs and task == PAIRS):
        raise ValueError(f"unknown task {task!r}: --task is one of {', '.join(TASKS)}")
    if pairs:
        if task == "super_resolution":
            raise ValueError("real pairs have the same size here, so there is nothing to upscale: give the clean "
                             "images alone (their small version is simulated), or use --task denoising or deblurring")  # fmt: skip
        if simulated or degradation or blur:
            raise ValueError("the file holds real pairs: nothing is simulated, so leave out --degrade, --blur-* and "
                             "--noise-*")  # fmt: skip
    if task == "super_resolution" and scale < 2:
        raise ValueError("--task super_resolution needs --scale 2 or more")
    if task != "super_resolution" and scale != 1:
        raise ValueError(f"--scale {scale} is for --task super_resolution, not {task}")
    if task == "denoising" and (degradation or blur):
        raise ValueError("denoising has no blur: for a blurred and noisy input use --task deblurring with --degrade "
                         "and --noise-sigma")  # fmt: skip
    if task == "deblurring" and not pairs and degradation in (None, "bicubic"):
        raise ValueError("--task deblurring needs the kind of blur: --degrade gauss (with --blur-sigma), --degrade "
                         "motion (with --blur-length and --blur-angle), or another kernel")  # fmt: skip


def build(
    clean: np.ndarray,
    degraded: np.ndarray | None = None,
    *,
    task: str,
    scale: int = 1,
    patch: int = 32,
    seed: int = 0,
    degradation: str | None = None,
    blur: dict | None = None,
    noise: str | None = None,
    noise_sigma: str | None = None,
    noise_snr: float | None = None,
    split: str = "auto",
    stride: int | None = None,
    place: int = 0,
    test_region=None,
    val_region=None,
    valid_max: float | None = None,
    keep_invalid: bool = False,
    groups: np.ndarray | None = None,
) -> dict:
    """The data dict of the trainer from clean images (N, H, W, C), and `degraded` ones when the pairs are
    real. X: degraded patches (training) and whole images or tiles (validation, test); y: the clean ones.

    noise, noise_sigma, noise_snr: `hsi_sr_data.NOISE_KINDS`, its level on the 0-255 scale (a list for the
        noise per band) or its SNR in dB. Denoising without them: white noise of level 25
    split, stride, place, test_region, val_region, valid_max, keep_invalid: as `hsi_sr_data.build`. There is
        no split "tile", and invalid values are looked for in cubes only
    groups: one label per image; images of one group stay in one part of the split"""
    blur = {k: v for k, v in (blur or {}).items() if v is not None}
    _check(task, scale, degradation, blur, any(v is not None for v in (noise, noise_sigma, noise_snr)),
           degraded is not None)  # fmt: skip
    count, height, width, bands = (int(v) for v in clean.shape)
    if degraded is not None and degraded.shape != clean.shape:
        raise ValueError(
            f"the degraded {degraded.shape} and the clean images {clean.shape} must have the same shape"
        )
    if split == "tile":
        raise ValueError(
            "--sr-split tile is not offered for image restoration: use region (one scene) or cube (whole images)"
        )
    if task == "super_resolution":
        degradation = degradation or "bicubic"
    case = None if degraded is not None else _case(noise, noise_sigma, noise_snr, bands, task)
    given = any(r is not None for r in (test_region, val_region))
    by_image = (
        split == "cube"
        or groups is not None
        or (split == "auto" and count >= SPLIT_BY_IMAGE and not given)
    )
    asked = patch
    if by_image and min(height, width) < patch:
        patch = min(height, width) // scale * scale
    D._check_options("cube" if by_image else "region", "super_resolution", scale, patch, stride, place,
                     (test_region, val_region), noise_snr, None, valid_max, keep_invalid, least=1)  # fmt: skip
    kernel = D.blur_params(degradation, scale, blur) if degradation else {}
    reach = D.blur_reach(degradation, scale, kernel) if degradation else 0
    margin = math.ceil(reach / scale) * scale
    eight_bit = clean.dtype == np.uint8
    height, width = height // scale * scale, width // scale * scale
    clean = clean[:, :height, :width]
    notes: list[str] = []
    if by_image:
        stride, margin, boxes = stride or patch, 0, None
        order = _split_images(count, seed, None if groups is None else np.asarray(groups))
        at, area, whole = _whole_layout((count, height, width), order, patch, stride, scale, notes)
    else:
        if not given and not D._has_room(height, width, patch, scale, margin, place):
            room = (p for p in (24, 16, 8) if p < patch and p % scale == 0
                    and D._has_room(height, width, p, scale, margin, place))  # fmt: skip
            less = next(room, None)
            hint = (
                f", or let `dlnet design` cut smaller patches with --sr-patch {less}"
                if less
                else ""
            )
            raise ValueError(f"{count} image(s) of {height} x {width} pixels: a split of whole images needs at least 5 "
                             "images, and one image has no room for a test region, a validation region and training "
                             f"patches of {patch} pixels. Give more images{hint}")  # fmt: skip
        stride, whole = stride or max(patch // 2 // scale, 1) * scale, (patch, patch)
        at, area, boxes, _ = D._layout((count, height, width), "region", seed, patch, stride, scale, margin, place,
                                       test_region, val_region)  # fmt: skip
    # ---- invalid values: searched in cubes, refused elsewhere
    rule: dict = {}
    bad, found = None, None
    if degraded is None and not keep_invalid and (bands > FEW_BANDS or valid_max is not None):
        rule, bad, found = D._find_invalid(clean.astype(np.float32), area, valid_max)
        if found:
            at, found["tiles_left_out"] = D._drop_invalid(at, bad, patch, reach, found, whole)
    elif not all(np.isfinite(a).all() for a in (clean, degraded) if a is not None):
        raise ValueError(
            "the images contain NaN or infinite values: repair them or leave those images out"
        )
    if (most := max(int(MAX_TRAIN // (bands * patch * patch)), 1)) < (n := len(at["tr"])):
        keep = np.sort(np.random.default_rng(0).choice(n, most, replace=False))
        at["tr"] = at["tr"][keep]
        notes.append(
            f"Training uses {most} of {n} patches, spread over all training images, to fit into memory."
        )
    # ---- values
    chw = clean.transpose(0, 3, 1, 2)
    sizes = {"tr": (patch, patch), "va": whole, "te": whole}
    y = {p: D._crop(chw, at[p], sizes[p]) for p in D.PARTS}
    lo = 0.0 if eight_bit else min(0.0, float(y["tr"].min()))
    hi = 255.0 if eight_bit else float(y["tr"].max()) - lo or 1.0
    y = {p: ((v - lo) / hi).astype(np.float32) for p, v in y.items()}
    # ---- the inputs: degrade whole images, then cut
    small = {p: at[p] // [1, scale, scale] for p in D.PARTS}
    cut = {p: (s[0] // scale, s[1] // scale) for p, s in sizes.items()}

    def scaled(a, i):
        img = np.ascontiguousarray((a[i].transpose(2, 0, 1) - lo) / hi, dtype=np.float32)
        if found:
            img[:, bad[i]] = 0.0  # seen by no tile that is left
        return img

    low: list | np.ndarray
    if degraded is not None:
        low = [scaled(degraded[:, :height, :width], i) for i in range(count)]
    elif degradation:
        low = [D.degrade(torch.from_numpy(scaled(clean, i))[None], scale, degradation, kernel)[0].numpy()
               for i in range(count)]  # fmt: skip
    else:
        low = [scaled(clean, i) for i in range(count)]
    x: dict = {"tr": torch.from_numpy(D._crop(low, small["tr"], cut["tr"]))}
    if case:
        if "snr" in case:  # one level per band, from the power of the training inputs
            shift = torch.full((bands,), lo, dtype=torch.float64)
            case = {"kind": "white", "std": D._noise_std(x["tr"], case["snr"], shift, hi).tolist()}
        for i in np.unique(np.concatenate([at["va"][:, 0], at["te"][:, 0]])):
            low[i] = D.corrupt(low[i], np.random.default_rng([place, 3, int(i)]), case)
        x["base"], x["tr"] = x["tr"], FreshNoise(x["tr"], case)
    for p in ("va", "te"):
        x[p] = torch.from_numpy(D._crop(low, small[p], cut[p]))
    del low
    info = {"task": task, "cubes": count, "cube_shape": [height, width, bands], "patch": patch, "scale": int(scale),
            "split_by": "cube" if by_image else "region", "degradation": degradation, "blur": kernel,
            "n_train": len(y["tr"]), "n_val": len(y["va"]), "n_test": len(y["te"]), "stride": stride,
            "margin": margin, "regions": boxes, "invalid": found, "pairs": degraded is not None, "place": place,
            "noise": {"kind": case and case["kind"], "sigma": noise_sigma, "snr": noise_snr},
            "eval_size": list(whole), "groups": groups is not None}  # fmt: skip
    d = {
        "task": "restoration", "kind": "restoration", "classes": None, "in_dim": bands, "out_dim": bands,
        "scale": int(scale), "primary": "psnr", "shape": [bands, *cut["tr"]], "seed": seed, "keys": {},
        "y_raw": {}, "Xnp": {}, "eval_batch": min(64, max(1, 2**20 // (whole[0] * whole[1]))),
        # the trainer may flip and transpose a pair when that shows the same degradation
        "flips": _symmetric(degradation, scale, kernel)
        and (case or {}).get("kind") not in ("stripes", "deadlines", "mixture"),
        "preprocess": {"type": "restoration", "lo": lo, "hi": hi, "scale": int(scale), "bands": bands,
                       "task": task, "degradation": degradation, "blur": kernel, "noise": case},
        "info": info, "tile_at": at,
    }  # fmt: skip
    if rule:
        d["preprocess"]["valid"] = rule
    if by_image:
        unit = np.arange(count) if groups is None else np.unique(groups, return_inverse=True)[1]
        d["units"] = {p: unit[at[p][:, 0]] for p in ("va", "te")}
        rows = [np.unique(at[p][:, 0]) for p in D.PARTS]
    else:
        d["units"] = {p: np.arange(len(at[p])) for p in ("va", "te")}
        rows = [at[p] @ [height * width, width, 1] for p in D.PARTS]
    d["split"] = {"unit": "image" if by_image else "region tile", **dict(zip(("train", "val", "test"), rows, strict=True))}  # fmt: skip
    for p in D.PARTS:
        d["X" + p], d["y" + p], d["y_raw"][p] = x[p], torch.from_numpy(y[p]), y[p]
        d["Xnp"][p] = (x.get("base", x[p]) if p == "tr" else x[p]).reshape(len(y[p]), -1).numpy()
    d["protocol"] = _describe(info, d["preprocess"], noise_sigma, eight_bit, asked) + notes
    options = {"split": "cube" if by_image else "region", "stride": stride, "place": place, "degradation": degradation,
               "test_region": test_region, "val_region": val_region, "blur": kernel or None, "noise": noise,
               "noise_sigma": noise_sigma, "noise_snr": noise_snr, "valid_max": valid_max,
               "keep_invalid": keep_invalid}  # fmt: skip
    d["options"] = {k: v for k, v in options.items() if v is not None}
    return d


def _noise_text(info: dict, case: dict | None) -> list[str]:
    if info["pairs"]:
        return ["Degradation: real pairs from the file, nothing is simulated."]
    if case is None:
        return ["Noise: none."]
    n = info["noise"]
    if n["snr"] is not None:
        level = f"white Gaussian noise of {n['snr']:g} dB SNR per band (signal power of the training inputs)"
    elif case["kind"] == "white":
        level = f"white Gaussian noise of level {case['std'] * 255:g} on the 0-255 scale (standard deviation {case['std']:.4g} of the value range)"
    else:
        more = {
            "per-band": "",
            "stripes": ", and stripes on 5 to 15 % of the columns in a third of the bands",
            "deadlines": ", and dead lines on 5 to 15 % of the columns in a third of the bands",
            "impulse": ", and salt and pepper on 10, 30, 50 or 70 % of the pixels in a third of the bands",
            "mixture": ", and a third of the bands each with stripes, dead lines, and salt and pepper",
        }[case["kind"]]
        level = (f"Gaussian noise with a level for every band drawn from {', '.join(f'{v:g}' for v in case['levels'])} "
                 f"(0-255 scale){more} (the cases of QRNN3D)")  # fmt: skip
    text = (f"Noise: {level}. Validation and test noise is fixed: the same for every network and seed. Training "
            "patches get new noise every time they are used. Values are not clipped.")  # fmt: skip
    return [text]


def _describe(info: dict, pre: dict, sigma, eight_bit: bool, asked: int) -> list[str]:
    """The conditions of the experiment in sentences, for the leaderboard, the profile and config.yaml."""
    p, (h, w) = info["patch"], info["eval_size"]
    box = lambda b: ",".join(map(str, b))
    if info["split_by"] == "cube":
        by = "groups of images" if info["groups"] else "images"
        text = (f"Split: whole {by}, 60/20/20 at random with the seed; training patches of {p} x {p} pixels with stride "
                f"{info['stride']}{'' if p == asked else f' (the images are smaller than {asked})'}, validation and test "
                f"images of {h} x {w} pixels scored whole.")  # fmt: skip
    else:
        r = info["regions"]
        text = (f"Split: fixed regions ({D._BOX}), place {info['place']}: test {box(r['test'])}, validation {box(r['val'])}"
                f"{' in each scene' if info['cubes'] > 1 else ''}, scored on tiles of {p} x {p} pixels without overlap; "
                f"training patches of {p} x {p} with stride {info['stride']} outside both regions and a margin of "
                f"{info['margin']} pixels. The seed does not move them.")  # fmt: skip
    out = [f"Task: {info['task'].replace('_', ' ')}.", text]
    if info["degradation"]:
        down = (
            f", one value per block of {info['scale']} x {info['scale']} pixels"
            if info["scale"] > 1
            else ""
        )
        out.append(f"Degradation: {info['degradation']}{D.kernel_text(info['blur'])}{down}, applied to the whole image "
                   "(mirrored border).")  # fmt: skip
    out += _noise_text(info, pre["noise"])
    if info["invalid"]:
        left = info["invalid"]["tiles_left_out"]
        out.append(f"Invalid values: {info['invalid']['text']}. Patches and images that would see one are left out: "
                   f"{left['tr']} training, {left['va']} validation, {left['te']} test.")  # fmt: skip
    out.append(f"Values: (x - {pre['lo']:g}) / {pre['hi']:g} ({'8-bit images' if eight_bit else 'from the training patches'}), "
               "so PSNR and SSIM have peak 1 and nothing is clipped.")  # fmt: skip
    one = "tile" if info["split_by"] == "region" else "image"
    if pre["bands"] > FEW_BANDS:
        how = f"the mean over the bands of the PSNR of each band, for every {one}, then the mean over the {one}s"
    else:
        how = f"from the squared error over all pixels and channels of one {one}, then the mean over the {one}s"
    text = f"Metrics: PSNR {how}. SSIM with the 11 x 11 Gaussian window (sigma 1.5) of Wang et al. 2004, mean over the channels."
    if pre["bands"] > FEW_BANDS:
        text += " SAM in degrees and ERGAS as for hyperspectral super-resolution."
    if pre["bands"] == 3 and pre["scale"] > 1:
        text += (f" psnr_y: PSNR of the luminance (ITU-R BT.601) without a border of {pre['scale']} pixels, as in the "
                 "tables of EDSR and RCAN.")  # fmt: skip
    return [*out, text]


def from_config(path, keys: dict, dc: dict, seed: int) -> dict:
    """The data of a package from the `data` part of its config.yaml."""
    clean, degraded, groups = read(path, keys)
    return build(clean, degraded, task=dc["task"], scale=dc["scale"], patch=dc["patch"], seed=seed, groups=groups,
                 **dc["protocol"])  # fmt: skip


# ------------------------------------------------------------------------------------ metrics


def _ssim(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of every image (N, C, H, W) with peak 1 (Wang, Bovik, Sheikh and Simoncelli, IEEE TIP 13(4),
    2004): 11 x 11 Gaussian window with sigma 1.5, K1 = 0.01, K2 = 0.03, windows inside the image only,
    the mean over the channels. A smaller image gets the middle of the window."""
    n, c, h, w = t.shape
    side = min(11, h, w)
    side -= 1 - side % 2
    g = torch.exp(-((torch.arange(side, dtype=t.dtype) - side // 2) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    f = lambda x: F.conv2d(
        F.conv2d(x.reshape(n * c, 1, h, w), g.view(1, 1, -1, 1)), g.view(1, 1, 1, -1)
    )
    mt, mp = f(t), f(p)
    vt, vp, cov = f(t * t) - mt**2, f(p * p) - mp**2, f(t * p) - mt * mp
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mt * mp + c1) * (2 * cov + c2)) / ((mt**2 + mp**2 + c1) * (vt + vp + c2))
    return s.reshape(n, -1).mean(1)


def _psnr(mse: np.ndarray) -> np.ndarray:
    return -10 * np.log10(np.maximum(mse, 1e-12))


def per_image(truth, pred, scale: int = 1) -> dict[str, np.ndarray]:
    """Every metric of every image (N, C, H, W) with peak 1; `metrics` is the mean of these numbers.

    psnr    up to 4 channels: -10 log10 of the squared error over all pixels and channels of the image;
            more bands: the mean over the bands of the PSNR of each band (MPSNR)
    psnr_y  RGB and `scale` > 1: on the luminance Y = (65.481 R + 128.553 G + 24.966 B + 16) / 255 (ITU-R
            BT.601) without a border of `scale` pixels (Lim et al., EDSR, CVPRW 2017)
    ssim    see `_ssim`
    sam     more than 4 bands: the mean angle between the true and the restored spectrum, in degrees
    ergas   more than 4 bands: 100 / scale sqrt(mean over the bands of MSE / mean^2) (Wald 2000)"""
    t, p = np.asarray(truth, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    err = (t - p) ** 2
    band = err.mean((2, 3))
    cube = t.shape[1] > FEW_BANDS
    out = {"psnr": _psnr(band).mean(1) if cube else _psnr(band.mean(1)),
           "ssim": _ssim(torch.from_numpy(t), torch.from_numpy(p)).numpy(), "rmse": np.sqrt(band.mean(1))}  # fmt: skip
    if cube:
        size = np.linalg.norm(t, axis=1) * np.linalg.norm(p, axis=1)
        ok = size > 0
        cos = np.clip((t * p).sum(1) / np.where(ok, size, 1), -1, 1)
        angle = np.where(ok, np.degrees(np.arccos(cos)), 0).sum((1, 2))
        out["sam"] = angle / np.maximum(ok.sum((1, 2)), 1)
        out["ergas"] = (
            100 / scale * np.sqrt((band / np.maximum(t.mean((2, 3)) ** 2, 1e-12)).mean(1))
        )
    if t.shape[1] == 3 and scale > 1:
        y = np.einsum("c,nchw->nhw", np.array([65.481, 128.553, 24.966]) / 255, t - p)
        out["psnr_y"] = _psnr((y[:, scale:-scale, scale:-scale] ** 2).mean((1, 2)))
    return out


def metrics(truth, pred, scale: int = 1) -> dict:
    """The mean over the images of `per_image`; the score is the PSNR."""
    m = {k: float(v.mean()) for k, v in per_image(truth, pred, scale).items()}
    return {**m, "score": m["psnr"]}


def text(m: dict) -> str:
    """The metrics in one line, for the leaderboard and predict.py."""
    more = [f"{name} {m[k]:.{n}f}{unit}" for k, name, n, unit in
            (("psnr_y", "PSNR of the luminance", 2, " dB"), ("ssim", "SSIM", 4, ""), ("sam", "SAM", 2, " deg"),
             ("ergas", "ERGAS", 3, "")) if k in m]  # fmt: skip
    return f"PSNR {m['psnr']:.2f} dB ({', '.join(more)})"


# --------------------------------------------------------------------------------- prediction


def _picture(path, pre: dict) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError:
        raise ValueError(
            f"{path}: pictures need the Python package Pillow (pip install pillow); .npy and .npz do not"
        ) from None
    if pre["bands"] not in (1, 3):
        raise ValueError(
            f"{path}: the network was trained on {pre['bands']} bands, a picture has 1 or 3"
        )
    im = Image.open(path)
    if im.mode.startswith("I"):  # 16-bit grey
        a, top = np.repeat(np.asarray(im)[..., None], pre["bands"], 2), 65535
        if pre["hi"] > 255:  # trained on such pictures: the values are in the same units
            return a[None].astype(np.float32)
    else:
        a, top = np.asarray(im.convert("L" if pre["bands"] == 1 else "RGB")), 255
    a = a.reshape(1, *a.shape[:2], pre["bands"]).astype(np.float32)
    return a / top * pre["hi"] + pre["lo"]


def is_picture(path) -> bool:
    return str(path).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"))


def _batch(a: np.ndarray, bands: int, path) -> np.ndarray:
    """(N, H, W, bands) from one image or several, with or without the axis of a single channel."""
    shapes = [a, a[None], a[..., None], a[None, ..., None]]
    fits = [b for b in shapes if b.ndim == 4 and b.shape[3] == bands]
    if not fits or a.dtype.kind not in "buif":
        raise ValueError(
            f"{path}: need images (N, H, W, C) or (H, W, C) with {bands} channel(s), got {a.shape} of {a.dtype}"
        )
    out = fits[0].astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"{path} contains NaN or infinite values: repair them first")
    return out


def read_input(path, keys: dict, pre: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """(degraded images (N, H, W, C) in the units of the training data, the truth or None). .npz: the array
    `noisy` or `input`, with its `clean` or `target` when they are there, else `X` or the arrays named in
    training; .npy and .mat: one array; .png and .jpg: one picture (its 0 to 255 is mapped to the value
    range of the training data)."""
    if is_picture(path):
        return _picture(path, pre), None
    arrs, truth = D._arrays(path), None
    if str(path).lower().endswith(".npz"):
        named = [
            k for k in (keys.get("x_key"), "noisy", "input", keys.get("cube_key"), "X") if k in arrs
        ]
        if not named:
            raise ValueError(
                f"{path}: need the degraded image as the array `noisy`, `input` or `X`; the file has {sorted(arrs)}"
            )
        found = arrs[named[0]]
        if named[0] != "X":
            truth = next(
                (arrs[k] for k in (keys.get("y_key"), "clean", "target") if k in arrs), None
            )
    else:
        found = (
            D.load(path, keys.get("cube_key"), nan_ok=True)
            if str(path).lower().endswith(".mat")
            else arrs["array"]
        )
    return tuple(None if a is None else _batch(a, pre["bands"], path) for a in (found, truth))  # type: ignore[return-value]


def read_truth(path, keys: dict, pre: dict) -> np.ndarray:
    """The clean images of a file: `clean`, `target` or `X` of an .npz, else as `read_input`."""
    if str(path).lower().endswith(".npz"):
        arrs = D._arrays(path)
        found = next(
            (arrs[k] for k in (keys.get("y_key"), "clean", "target", "X") if k in arrs), None
        )
        if found is None:
            raise ValueError(
                f"{path}: need the clean images as the array `clean`, `target` or `X`; the file has {sorted(arrs)}"
            )
        return _batch(found, pre["bands"], path)
    return read_input(path, keys, pre)[0]


def write(path, images: np.ndarray, pre: dict) -> None:
    """Restored images (N, H, W, C) as .npy, .npz (array `restored`) or, one image, as a picture."""
    if is_picture(path):
        from PIL import Image

        if len(images) != 1:
            raise ValueError(f"{path} holds one image, there are {len(images)}: write .npy or .npz")
        a = ((images[0] - pre["lo"]) / pre["hi"] * 255).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(a[..., 0] if a.shape[2] == 1 else a).save(path)
    elif str(path).lower().endswith(".npz"):
        np.savez(path, restored=images)
    else:
        np.save(path, images)


def score(truth: np.ndarray, restored: np.ndarray, pre: dict) -> dict:
    """The metrics of restored images (N, H, W, C) in the units of the data."""
    t, p = (((a - pre["lo"]) / pre["hi"]).transpose(0, 3, 1, 2) for a in (truth, restored))
    if t.shape != p.shape:
        raise ValueError(
            f"the truth {truth.shape} and the restored images {restored.shape} differ in shape"
        )
    return metrics(t, p, pre["scale"])


class Images:
    """Images (N, H, W, C) of any size as model input. Up to 256 x 256 pixels an image goes through the
    network whole; a larger one is cut into tiles of that side with half a tile of overlap, and `stitch`
    averages the outputs."""

    def __init__(self, images: np.ndarray, pre: dict):
        if images.ndim != 4 or images.shape[3] != pre["bands"]:
            raise ValueError(
                f"the network was trained on {pre['bands']} channel(s), got images {images.shape}"
            )
        self.pre = pre
        self.x = torch.from_numpy(((images - pre["lo"]) / pre["hi"]).astype(np.float32)).permute(
            0, 3, 1, 2
        )
        n, _, h, w = self.x.shape
        self.size = min(h, TILE), min(w, TILE)
        self.at = [
            (i, r, c)
            for i in range(n)
            for r in D.starts(h, self.size[0])
            for c in D.starts(w, self.size[1])
        ]
        self.batch = max(1, 2**18 // (self.size[0] * self.size[1]))

    def __len__(self):
        return len(self.at)

    def __getitem__(self, k: slice) -> torch.Tensor:
        th, tw = self.size
        return torch.stack([self.x[i, :, r : r + th, c : c + tw] for i, r, c in self.at[k]])

    def stitch(self, out: torch.Tensor) -> np.ndarray:
        """(N, H * scale, W * scale, C) in the units of the data."""
        s = self.pre["scale"]
        n, _, h, w = self.x.shape
        th, tw = self.size[0] * s, self.size[1] * s
        acc, cnt = torch.zeros(n, out.shape[1], h * s, w * s), torch.zeros(1, 1, h * s, w * s)
        for (i, r, c), o in zip(self.at, out, strict=True):
            part = np.s_[r * s : r * s + th, c * s : c * s + tw]
            acc[i][:, part[0], part[1]] += o
            if i == 0:
                cnt[0, 0][part] += 1
        return ((acc / cnt).permute(0, 2, 3, 1).numpy() * self.pre["hi"] + self.pre["lo"]).astype(
            np.float32
        )
