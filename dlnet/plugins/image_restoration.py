"""Image restoration plugin: denoising, deblurring and super-resolution of photos, grey images and cubes.

Data, split, degradation, metrics and prediction: dlnet/restoration_data.py, which shares the kernels, the
noise and the regions with hyperspectral super-resolution (dlnet/hsi_sr_data.py). Networks: the
`restoration` recipes of dlnet/zoo/families.py and zoo architectures that take images of any size, closed by
the `srN` head, which adds the network's correction to the input (`head_of`: or not). Classical references: dlnet/restoration_ref.py.
"""

from __future__ import annotations

import functools
import hashlib
import json
import zipfile
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from .. import hsi_sr_data, importers, restoration_data, sr_start, zoo
from ..cli_util import EXIT_DATA, CliError
from ..zoo import families, space
from ..zoo.core import OPS
from . import DomainPlugin
from .hsi_sr import TRAIN, _protocol
from .hsi_sr import WARNINGS as SCENE_WARNINGS

HERE = Path(__file__).parent.parent

TRAIN_PY = '''"""Full training recipe for this image restoration baseline. Usage:
    python train.py --data images.npz [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 0] [--batch 16]
The file holds the clean images (their degraded input is simulated as in the search: same split, same blur, same
validation and test noise) or real pairs of degraded and clean images, which are used as they are.
Requires: torch, numpy (scipy for .mat).
"""
import argparse
import json
from pathlib import Path

import torch
import core
import restoration_data
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
for key in ("cube", "x", "y", "group"):
    ap.add_argument(f"--{key}-key", default=cfg["data"][f"{key}_key"], help="array name (default: as in the search)")
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

try:
    data = restoration_data.from_config(a.data, vars(a), cfg["data"], seed=cfg["split_seed"])
except (ValueError, OSError) as e:
    raise SystemExit(str(e)) from None
print("data:", *data["protocol"], sep="\\n  ")
i = data["info"]
print(f"train {i['n_train']} patches / val {i['n_val']} / test {i['n_test']} of {i['eval_size']} pixels")
if i["scale"] == 1:
    for part, name in (("va", "val"), ("te", "test")):
        print(f"{name} without a network:", restoration_data.text(restoration_data.metrics(data["y_raw"][part], data["X" + part])))
torch.manual_seed(a.seed)  # BEFORE the weights are made, as the search does: --seed repeats
model = build_model(cfg["arch"], data["in_dim"], data["out_dim"])
print(f"params={count_params(model):,} epochs={a.epochs}")
tr, best_val = core.train_full(
    model, data, a.lr, a.wd, a.batch, a.epochs, seed=a.seed,
    device=a.device, amp=a.amp, recipe=cfg["recipe"].get("name"),
)
core.report_final(tr)
core.save_artifacts(model, data, HERE)
print(f"saved {HERE / 'model.pt'} and preprocess.json; restore new images with: "
      "python predict.py --data <degraded images> --out restored.npy")
'''

TEST_PY = """import json
from pathlib import Path

import torch

import restoration_data
from model import build_model

CFG = json.load(open(Path(__file__).parent.parent / "config.yaml"))


def test_images_of_other_sizes_keep_their_size():
    m = build_model(CFG["arch"], CFG["in_dim"], CFG["out_dim"]).eval()
    b, h, w = CFG["arch"]["input"]["dims"]
    s = CFG["data"]["scale"]
    for side in ((h, w), (h + 5, w + 14)):
        with torch.no_grad():
            assert m(torch.rand(2, b, *side)).shape == (2, CFG["out_dim"], side[0] * s, side[1] * s)


def test_a_perfect_restoration_has_the_best_score():
    t = torch.rand(2, CFG["out_dim"], 16, 16).numpy()
    good, bad = restoration_data.metrics(t, t), restoration_data.metrics(t, t * 0.9)
    assert good["psnr"] > bad["psnr"] and abs(good["ssim"] - 1) < 1e-9
"""

PREDICT_PY = '''"""Restore images with this baseline after `python train.py` (which writes model.pt, preprocess.json).

    python predict.py --data noisy.npy|noisy.npz|noisy.png [--truth clean.npy|clean.png] [--out restored.npy|.npz|.png]
                      [--device cuda] [--export model.pt2|model.onnx]

--data: DEGRADED images of any size, (N, H, W, channels), (H, W, channels) or (H, W), in the units of the training
data; .npz: the array `noisy`, `input` or `X`. Pictures (.png, .jpg) need Pillow. Nothing is degraded here: give a clean
image and the network still tries to restore it. With --truth, or an .npz that also holds `clean` or `target`, the
scores are printed for the input and for the output. Requires: torch, numpy.
"""
import argparse
from pathlib import Path

import inference
import restoration_data

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--truth", help="the clean images, to print PSNR and SSIM")
ap.add_argument("--out", default="restored.npy", help=".npy, .npz (array `restored`) or, for one image, .png")
ap.add_argument("--device", default="cpu")
ap.add_argument("--export", help="also save a deployable graph: model.pt2 (torch.export) or model.onnx")
a = ap.parse_args()

model, meta, cfg = inference.load(HERE, a.device)
pre, keys = meta["preprocess"], cfg["data"]
try:
    images, truth = restoration_data.read_input(a.data, keys, pre)
    if a.truth:
        truth = restoration_data.read_truth(a.truth, keys, pre)
    X = restoration_data.Images(images, pre)
    out = inference.predict(model, meta, X, device=a.device)
    a.out += "" if a.out.lower().endswith((".npy", ".npz")) or restoration_data.is_picture(a.out) else ".npy"
    restoration_data.write(a.out, out, pre)
    print(f"restored {out.shape} -> {a.out}")
    if truth is not None:
        if pre["scale"] == 1:
            print("input:   ", restoration_data.text(restoration_data.score(truth, images, pre)))
        print("restored:", restoration_data.text(restoration_data.score(truth, out, pre)))
except (ValueError, OSError) as e:
    raise SystemExit(str(e)) from None
if a.export:
    print("exported", inference.export(model, X[:2].to(a.device), a.export))
'''

SPACE = {
    "dncnn": {"width": [32, 64], "depth": [1, 2, 3]},  # 4, 6 or 8 convolutions; DnCNN has 17 to 20
    "drunet": {"width": [16, 32], "depth": [1, 2]},  # DRUNet: width 64, 4 blocks
    "nafnet": {"width": [16, 32], "depth": [1, 2]},
    "edsr": {"width": [32, 64], "depth": [2, 4, 8]},
    "rcan": {"width": [32, 64], "depth": [2, 4]},
    "swinir": {"width": [32, 64], "depth": [1, 2]},
    "sspsr": {"width": [32, 64], "depth": [2, 4]},
    "mst": {"width": [32, 64], "depth": [1, 2]},
    "lowrank": {"width": [32, 64], "depth": [2, 4]},
}
MANY_BANDS = 16  # the smallest width of SPACE
NO_TASK = (
    "image restoration needs --task: denoising (noise is added to your clean images), deblurring (they are blurred) or "
    "super_resolution (they are made smaller). The task decides what is simulated, so it is not guessed. Example: "
    "dlnet design --plugin image_restoration --task denoising --noise-sigma 25 --data photos.npz"
)
USE = """`python predict.py --data degraded.npy --out restored.npy` restores new images of any size, degraded as below, and with `--truth clean.npy` prints their PSNR and SSIM.

What it was trained and scored on:

{protocol}

Options"""  # the sentence of report.md on predict.py
COPIES = (
    "{n} validation or test image(s) are exact copies of training images: the scores are optimistic. Remove the copies, "
    "or name the array that says which images belong together with --group-key."
)
GREY = (
    "`X` has the shape {shape}: read as {n} grey images. If it is one cube (rows, columns, bands), name it with "
    "--cube-key, for example --cube-key X."
)


@functools.lru_cache(maxsize=4096)
def _fits(cfg: str) -> bool:
    cfg_ = json.loads(cfg)
    bands, h, w = cfg_["input"]["dims"]
    scale = 1 if cfg_["head"] == "dense" else int(cfg_["head"][2:])
    try:
        with torch.no_grad():
            out = zoo.build_model(cfg_, bands, cfg_["out_dim"]).eval()(
                torch.zeros(1, bands, h + 5, w + 14)
            )
    except (RuntimeError, ValueError, AssertionError, IndexError):
        return False
    return tuple(out.shape) == (1, cfg_["out_dim"], (h + 5) * scale, (w + 14) * scale)


def any_size(cfg: dict) -> bool:
    """Whether the network of `cfg` also restores an image that is larger than its training patches."""
    with torch.random.fork_rng(devices=[]):  # building it must not move the seed of the search
        return _fits(
            json.dumps({k: cfg[k] for k in ("spec", "input", "head", "out_dim")}, sort_keys=True)
        )


def head_of(info: dict) -> str:
    """`srN`: the network adds a correction to its input. `dense` for a noisy cube with many bands: the
    network gives the clean image itself. White noise of B bands has rank B, so a correction that comes
    out of fewer than B channels can only take a part of it away, while the clean spectra of a scene lie in
    few directions (PaviaU, 103 bands, level 25, 6 epochs of NAFNet: 21.6 dB with sr1, 32.0 dB with dense)."""
    noisy = info["pairs"] or info["noise"]["kind"]
    many = info["cube_shape"][2] > MANY_BANDS
    return "dense" if noisy and many and info["scale"] == 1 else f"sr{info['scale']}"


def copies(clean: np.ndarray, split: dict) -> int:
    """Validation and test images that are also in the training part. The noise hides them from the
    general check of the inputs."""
    of = lambda part: [hashlib.sha256(clean[i].tobytes()).digest() for i in split[part]]
    seen = set(of("train"))
    return sum(h in seen for h in of("val") + of("test"))


def _pair_shapes(path) -> list[tuple]:
    """The shapes of the two arrays of a file with real pairs, from the headers alone."""
    with zipfile.ZipFile(path) as z:
        names = {n.removesuffix(".npy") for n in z.namelist()}
        out = []
        for name in restoration_data.pair_of(names) or ():
            with z.open(f"{name}.npy") as f:
                version = np.lib.format.read_magic(f)
                head = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                out.append(head(f)[0])
    return out


class ImageRestorationPlugin(DomainPlugin):
    name = "image_restoration"
    model_file = HERE / "zoo_model.py"
    extra_files: ClassVar[dict[str, Path]] = {
        "restoration_data.py": HERE / "restoration_data.py",
        "hsi_sr_data.py": HERE
        / "hsi_sr_data.py",  # the kernels, the noise and the readers of cubes
    }
    extra_dirs: ClassVar[dict[str, Path]] = {"zoo": HERE / "zoo"}
    train_template = TRAIN_PY
    test_template = TEST_PY
    predict_template = PREDICT_PY
    metric_keys = ("psnr", "ssim", "psnr_y", "sam", "ergas")
    formats = (".npz", ".mat", ".npy")
    tasks = restoration_data.TASKS
    split_unit = "image or group (fixed regions of each image when fewer than 5 images)"
    splits_groups = True
    zoo_train: ClassVar[dict] = TRAIN

    def add_arguments(self, parser):
        parser.add_argument("--noise", choices=restoration_data.D.NOISE_KINDS,
                            help="[image_restoration] the noise that is added: white (default); for cubes also per-band (Gaussian "
                                 "with a level for every band), stripes, deadlines, impulse (salt and pepper) and mixture: "
                                 "per-band noise plus that damage on a third of the bands")  # fmt: skip
        parser.add_argument("--noise-sigma", metavar="LEVEL",
                            help="[image_restoration] standard deviation of the Gaussian noise on the 0-255 scale (default for "
                                 "denoising: 25); for noise per band a list of levels to draw from (default: "
                                 f"{restoration_data.LEVELS})")  # fmt: skip
        parser.add_argument("--blur-length", type=float,
                            help="[--degrade motion] length of the motion in pixels (default: 9); its direction is --blur-angle")  # fmt: skip

    def detect(self, path):
        """Only a file with real pairs: clean images `X` say nothing about the task (they are also data
        for `image_reconstruction`), so they need `--plugin image_restoration`."""
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            shapes = _pair_shapes(path)
        except (OSError, ValueError, zipfile.BadZipFile):
            return 0.0
        return 0.97 if shapes and shapes[0] == shapes[1] and len(shapes[0]) in (3, 4) else 0.0

    def prepare(self, args):
        keys = {k: getattr(args, k, None) for k in ("cube_key", "x_key", "y_key", "group_key")}
        task = getattr(args, "task", "auto") or "auto"
        start = getattr(args, "sr_base", None) or sr_start.BICUBIC
        if start != sr_start.BICUBIC and task not in ("auto", "super_resolution"):
            raise sr_start.refused(self.name, start, f"needs --task super_resolution: with {task} the network starts from "
                                   "the degraded image itself")  # fmt: skip
        try:
            clean, degraded, groups = restoration_data.read(args.data, keys)
            if groups is not None:
                keys["group_key"] = keys["group_key"] or "photo"
            if task == "auto":
                if degraded is None:
                    raise CliError(NO_TASK, error_id="E-OPTION-VALUE")
                task = restoration_data.PAIRS
            options = _protocol(args)
            options.pop("msi_noise_snr")
            up = task == "super_resolution"
            kernel = getattr(args, "degrade", "bicubic")
            scale = int(getattr(args, "scale", 2))
            d = restoration_data.build(
                clean, degraded, task=task, scale=1 if scale == 2 and not up else scale, patch=args.sr_patch, seed=args.seed,
                degradation=None if kernel == "bicubic" and not up else kernel, groups=groups,
                noise=getattr(args, "noise", None), noise_sigma=getattr(args, "noise_sigma", None), **options)  # fmt: skip
            said = []
            if start != sr_start.BICUBIC:
                if d["info"]["pairs"]:
                    raise sr_start.refused(self.name, start, "needs a known degradation: the inputs of real pairs were "
                                           "not simulated, so their blur is not known")  # fmt: skip
                n = self.back_projection_steps(d)
                said = sr_start.attach(d, start, n, bool(d["info"]["noise"]["kind"]))
        except ValueError as e:
            msg = f"image_restoration: {e}"
            if "--" in msg:
                raise CliError(msg, error_id="E-OPTION-VALUE") from None
            raise CliError(msg, EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        d["keys"] = keys
        d["wavelengths"] = hsi_sr_data.known_wavelengths(args.data, d["out_dim"])
        i = d["info"]
        print(f"[image_restoration] {i['cubes']} image(s) {i['cube_shape']}: train {i['n_train']} patches of {i['patch']} "
              f"px / val {i['n_val']} / test {i['n_test']} of {i['eval_size'][0]} x {i['eval_size'][1]} px")  # fmt: skip
        for line in (*d["protocol"], *said):
            print(f"[image_restoration] {line}")
        d["warnings"] = importers.import_notes(args.data) + self._warnings(d, clean) + said
        d["use"] = USE.format(protocol="\n".join(f"- {line}" for line in d["protocol"]))
        return d

    @staticmethod
    def _back_projection(data) -> dict:
        from .. import restoration_ref

        return sr_start.row(data, lambda: restoration_ref.back_projection(data))

    def back_projection_steps(self, data) -> int:
        return self._back_projection(data)["parameter"]

    def with_start(self, cands, prof, seed):
        return sr_start.with_start(cands, prof, seed)

    @staticmethod
    def _warnings(d: dict, clean) -> list[str]:
        i, out = d["info"], []
        if i["split_by"] == "region":
            out.append(
                SCENE_WARNINGS["region"].replace("cubes (.npz with hr (N, H, W, bands))", "images")
            )
            out[0] = out[0].replace("cubes", "images")
        elif n := copies(clean, d["split"]):
            out.append(COPIES.format(n=n))
        if (
            clean.shape[3] == 1
            and clean.shape[0] > 16 * restoration_data.SPLIT_BY_IMAGE
            and not d["keys"]["cube_key"]
        ):
            out.append(GREY.format(shape=clean.shape[:3], n=len(clean)))
        if i["invalid"]:
            out.append(f"{i['invalid']['text']}. They do not set the value scale, and patches and images that would see "
                       "one are left out.")  # fmt: skip
        return out

    def profile(self, data):
        i = data["info"]
        more = ", SAM, ERGAS" if data["in_dim"] > restoration_data.FEW_BANDS else ""
        share = (
            min(1, i["stride"] / i["patch"]) ** 2
        )  # overlapping patches count by the pixels they add
        # Heuristic parameter budget (NOT from a paper), as for hsi_sr: ~1000 parameters per training patch,
        # and room for the head (3 x 3 x width x bands x scale^2) of many-band cubes.
        head = 9 * 64 * data["out_dim"] * i["scale"] ** 2
        start = {"sr_base": data["sr_base"]} if data.get("sr_base") else {}
        return {
            **start, "task": i["task"], "primary_metric": f"psnr (mean over the images, dB); also SSIM{more}",
            "image_shape": i["cube_shape"], "images": i["cubes"], "bands": data["in_dim"], "scale": i["scale"],
            "degradation": i["degradation"], "blur": i["blur"], "noise": i["noise"], "real_pairs": i["pairs"],
            "patch": i["patch"], "stride": i["stride"], "margin": i["margin"], "regions": i["regions"],
            "split_by": i["split_by"], "n_train": i["n_train"], "n_val": i["n_val"], "n_test": i["n_test"],
            "n_classes": data["out_dim"],
            "head": head_of(i), "shape": data["shape"], "invalid": i["invalid"], "protocol": data["protocol"],
            "max_params": int(np.clip(1000 * i["n_train"] * share, 2e5, 4e6) + head),
        }  # fmt: skip

    def generate(self, prof, n_per_family, seed):
        rng = np.random.default_rng(seed)
        cands, seen = [], set()
        cube = prof["bands"] > restoration_data.FEW_BANDS
        for fam in families.RESTORATION_CUBE if cube else families.RESTORATION:
            for _ in range(n_per_family * 6):
                if sum(c["family"] == fam for c in cands) >= n_per_family:
                    break
                cfg = {"family": fam, "dropout": 0.0, "scale": prof["scale"]}
                for k, v in {**SPACE[fam], **TRAIN}.items():
                    cfg[k] = v[int(rng.integers(len(v)))]
                base = sr_start.draw(prof, rng)
                key = (*sorted(cfg.items()), base is None)
                if key in seen:
                    continue
                seen.add(key)
                families.complete(cfg, "restoration", prof["shape"], prof["n_classes"])
                cfg["head"] = prof["head"]
                cfg["params"] = families.count_params(cfg)
                if prof.get("sr_base"):
                    cfg["base"] = base
                if cfg["params"] <= prof["max_params"]:
                    cands.append(cfg)
        return cands

    def zoo_input(self, data):
        return "map", tuple(data["shape"]), head_of(data["info"])

    def generate_zoo(self, data, prof, n, seed, presets=True, width=16):
        """`n` blocks of the module zoo, drawn at random, each twice in the trunk of EDSR (convolution, blocks
        and a convolution inside one skip). The free grammar shrinks the image, which no restoration
        network may do; blocks that only take images of the training size are left out."""
        rng, out = np.random.default_rng(seed), []
        kind, dims, head = self.zoo_input(data)
        S, R = families.S, families.R
        wide = lambda: families.cba(2 * width, 3, 1, "identity", "none")
        for name in rng.permutation(
            sorted(k for k, o in OPS.items() if "map" in o.kin and "block" in o.tags)
        ):
            if len(out) >= n:
                break
            block = lambda name=str(name): space.rand_params(name, rng)
            c = space._candidate(S(wide(), R(S(block(), block(), wide()))), kind, dims, data["out_dim"], head, TRAIN, rng,
                                 prof["max_params"], f"zoo:{name}")  # fmt: skip
            if c and any_size(c):
                out.append({**c, "scale": data["scale"]})
        return self.with_start(out, prof, seed)

    def build_model(self, cfg, in_dim, out_dim):
        if not any_size(cfg):  # a network the search mutated
            raise ValueError("this network only takes images of the size of the training patches")
        return zoo.build_model(cfg, in_dim, out_dim)

    def reference(self, data):
        """Classical methods that know the degradation, their parameter chosen on validation."""
        from .. import restoration_ref

        known = data["info"]["task"] == "super_resolution"
        return restoration_ref.references(data, self._back_projection if known else None)

    def data_config(self, data):
        i = data["info"]
        return {"task": i["task"], "scale": i["scale"], "patch": i["patch"], **data["keys"],
                "protocol": data["options"], "conditions": data.get("conditions", data["protocol"])}  # fmt: skip
