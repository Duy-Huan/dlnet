"""Hyperspectral super-resolution plugin: a high-resolution cube -> networks that upsample its bands.

Data protocol, split and metrics: dlnet/hsi_sr_data.py and core.sr_metrics. Models: the `hsi_sr`
recipes of dlnet/zoo/families.py (SRCNN, VDSR, EDSR, RCAN, SSPSR, 3D-FCNN) and zoo architectures
that keep the spatial size, all closed by the `srN` head (pixel shuffle + bicubic residual).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from .. import diffusion, hsi_fusion_ref, hsi_sr_data, hsi_sr_ref, sr_start, zoo
from ..cli_util import EXIT_DATA, CliError
from ..core import samples_from, sr_metrics
from ..zoo import families
from . import DomainPlugin

HERE = Path(__file__).parent.parent

TRAIN_PY = '''"""Full training recipe for this hyperspectral super-resolution baseline. Usage:
    python train.py --data cube.mat [--cube-key K] [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
The cube is the high-resolution ground truth; its low-resolution input (and, for fusion, the MSI) is simulated as in the search.
A diffusion package (config arch.diffusion) trains the noise-prediction loss with an EMA of the weights and reports the
validation and test scores of DDIM samples; --seed repeats the training and, with predict.py --seed, the sampling.
Requires: torch, numpy (scipy for .mat).
"""
import argparse
import json
from pathlib import Path

import torch
import core
import hsi_sr_data
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--cube-key", default=cfg["data"]["cube_key"])
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

dc = cfg["data"]
data = hsi_sr_data.from_config(a.data, a.cube_key, dc, seed=cfg["split_seed"])  # split, blur, noise as in the search
print("data:", *data["protocol"], sep="\\n  ")
print(f"tiles: train {data['info']['n_train']} / val {data['info']['n_val']} / test {data['info']['n_test']}")
torch.manual_seed(a.seed)  # BEFORE the weights are made, as the search does: --seed repeats
model = build_model(cfg["arch"], data["in_dim"], data["out_dim"])
print(f"params={count_params(model):,} epochs={a.epochs}")
diffusion = cfg["arch"].get("diffusion")  # a conditional diffusion model: SR3 loss, EMA, DDIM-sampled scores
tr, best_val = core.train_full(
    model, data, a.lr, a.wd, a.batch, a.epochs, seed=a.seed,
    device=a.device, amp=a.amp, recipe=cfg["recipe"].get("name"), diffusion=diffusion,
)
core.report_final(tr)
core.save_artifacts(model, data, HERE, diffusion=diffusion)
print(f"saved {HERE / 'model.pt'} and preprocess.json; upscale a low-resolution cube with: "
      "python predict.py --data <low-resolution cube> --out sr.npy" + (" [--seed S] [--steps N]" if diffusion else ""))
'''

TEST_PY = """import json
from pathlib import Path

import torch

from model import build_model


def test_forward_shape():
    cfg = json.load(open(Path(__file__).parent.parent / "config.yaml"))
    m = build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"]).eval()
    b, h, w = cfg["arch"]["input"]["dims"]
    # fusion and diffusion networks see the high-resolution grid (diffusion: [y_t | cube | gamma])
    same = cfg["data"].get("task") == "fusion" or cfg["arch"].get("diffusion")
    s = 1 if same else cfg["data"]["scale"]
    assert m(torch.randn(2, b, h, w)).shape == (2, cfg["out_dim"], h * s, w * s)


if json.load(open(Path(__file__).parent.parent / "config.yaml"))["arch"].get("diffusion"):

    def test_ddim_sampling_repeats_with_the_seed():
        import diffusion

        cfg = json.load(open(Path(__file__).parent.parent / "config.yaml"))
        m = build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"]).eval()
        bands, h, w = (cfg["out_dim"], *cfg["arch"]["input"]["dims"][1:])
        s = diffusion.settings(cfg["arch"]["diffusion"])
        sched = diffusion.Schedule.from_config(s)
        cond = torch.rand(2, bands, h, w) * 2 - 1

        def draw(seed):
            g = torch.Generator().manual_seed(seed)
            return diffusion.ddim_sample(m, cond, sched, 2, g, **diffusion.sampler_args(s))

        assert draw(1).shape == (2, bands, h, w)
        assert torch.equal(draw(1), draw(1))
        assert not torch.equal(draw(1), draw(2))
"""

SPACE = {
    "srcnn": {"width": [32, 64], "depth": [2]},
    "vdsr": {"width": [32, 64], "depth": [4, 6, 8]},
    "edsr": {"width": [32, 64], "depth": [2, 4, 8]},
    "rcan": {"width": [32, 64], "depth": [2, 4]},
    "sspsr": {"width": [32, 64], "depth": [2, 4]},
    "fcnn3d": {"width": [8, 16], "depth": [2, 3]},
    "swinir": {"width": [32, 64], "depth": [1, 2]},  # SwinIR RSTB blocks (v2.6.0 transformer line)
    "mst": {"width": [32, 64], "depth": [1, 2]},  # MST++ spectral attention blocks
    "unfold": {"width": [16, 32], "depth": [2, 4]},  # unrolled proximal gradient (hybrid line)
    "lowrank": {
        "width": [32, 64],
        "depth": [2, 4],
    },  # CP convolution + spectral subspace (tensor line)
}
# Conditional diffusion (v2.13.0): widths divisible by 8 (GroupNorm) and by 4 (the sine-cosine embedding).
DIFFUSION_SPACE = {
    "sr3_unet": {"width": [16, 32], "depth": [1, 2], "levels": [2]},
    "ddpm_resnet": {"width": [16, 32, 64], "depth": [1, 2]},
    "dit_sr": {"width": [32, 64], "depth": [1, 2], "patch": [2, 4], "heads": [2, 4]},
    "adaln_net": {"width": [16, 32, 64], "depth": [1, 2]},
}
# SR3 trains with lr 1e-4 and a large batch for 1M steps; the search budget is orders of magnitude shorter.
DIFFUSION_TRAIN = {"lr": [3e-4, 1e-3], "wd": [0.0], "batch": [8, 16]}
FUSION_SPACE = {f: {"width": [16, 32], "depth": [1, 2, 3]} for f in families.HSI_FUSION}
# Adam-type learning rates of the SR literature are 1e-4..2e-4 for 300+ epochs; a short search budget
# needs larger steps. Small batches: one tile already holds every band.
TRAIN = {"lr": [3e-4, 1e-3], "wd": [0.0, 1e-4], "batch": [8, 16, 32]}
REFERENCES = ("nearest", "bilinear", "bicubic")


WARNINGS = {
    "region": (
        "Fewer than 5 cubes: test and validation are fixed regions of the SAME scene as the training patches. Scores on "
        "a new scene can be lower; repeat the run with another --region-place, or give several cubes (.npz with hr "
        "(N, H, W, bands)) to test on unseen scenes."
    ),
    "tile": (
        "The tiles of one scene were split at random, so validation and test tiles are unseen pixels of the SAME scene, "
        "next to training tiles, and the scores change with --seed. For numbers in a paper use fixed regions (--sr-split region), which "
        "need a scene of about five tiles along one side: a smaller --sr-patch helps."
    ),
}


def _protocol(args) -> dict:
    """The command-line options as arguments of `hsi_sr_data.build`."""
    get = lambda name, default=None: getattr(args, name, default)
    return {
        "split": get("sr_split", "auto"), "stride": get("sr_stride"), "place": get("region_place", 0),
        "test_region": hsi_sr_data.parse_region(get("test_region")),
        "val_region": hsi_sr_data.parse_region(get("val_region")),
        "blur": {k: get(f"blur_{k}") for k in ("sigma", "size", "sigma2", "angle", "length")},
        "noise_snr": get("noise_snr"), "msi_noise_snr": get("msi_noise_snr"),
        "valid_max": get("valid_max"), "keep_invalid": bool(get("keep_invalid", False)),
    }  # fmt: skip


class HSISuperResolutionPlugin(DomainPlugin):
    name = "hsi_sr"
    model_file = HERE / "zoo_model.py"
    extra_files: ClassVar[dict[str, Path]] = {
        "hsi_sr_data.py": HERE / "hsi_sr_data.py",
        "diffusion.py": HERE / "diffusion.py",  # the SR3 trainer and the DDIM sampler (torch only)
    }
    extra_dirs: ClassVar[dict[str, Path]] = {"zoo": HERE / "zoo"}
    train_template = TRAIN_PY
    test_template = TEST_PY
    metric_keys = ("psnr", "ssim", "sam", "ergas")
    formats = (".npz", ".mat", ".npy")
    tasks = ("super_resolution", "fusion")
    split_unit = "cube (fixed regions of each scene when fewer than 5 cubes)"
    zoo_train: ClassVar[dict] = TRAIN

    def add_arguments(self, parser):
        parser.add_argument(
            "--scale",
            type=int,
            default=2,
            help="[hsi_sr, image_restoration] upsampling factor (2, 3, 4, ...)",
        )
        parser.add_argument("--sr-patch", type=int, default=32,
                            help="[hsi_sr, image_restoration] side of a high-resolution tile (a multiple of --scale)")  # fmt: skip
        parser.add_argument("--sr-split", default="auto", choices=hsi_sr_data.SPLITS,
                            help="[hsi_sr, image_restoration] region: one fixed test region and one fixed validation region in each scene, "
                                 "the same for every --seed; cube: whole cubes, drawn with the seed; tile: tiles of one "
                                 "scene drawn with the seed, as before 2.20.0; auto: cube from 5 cubes, else region "
                                 "(tile when the scene is too small for regions)")  # fmt: skip
        parser.add_argument("--region-place", type=int, default=0, choices=range(hsi_sr_data.PLACES),
                            help="[hsi_sr, image_restoration] where the default regions lie: 0 test at the start and validation at the end of "
                                 "the longer side, 1 swapped, 2 and 3 the same along the shorter side. Repeat a run with "
                                 "another place to see whether the result depends on it")  # fmt: skip
        parser.add_argument("--test-region", metavar="ROW,COL,HEIGHT,WIDTH",
                            help="[hsi_sr, image_restoration] the test region in pixels, for example 0,0,128,320 (instead of the default place)")  # fmt: skip
        parser.add_argument("--val-region", metavar="ROW,COL,HEIGHT,WIDTH",
                            help="[hsi_sr, image_restoration] the validation region in pixels")  # fmt: skip
        parser.add_argument("--sr-stride", type=int,
                            help="[hsi_sr, image_restoration] distance between training patches, a multiple of --scale; smaller than --sr-patch: "
                                 "they overlap (default: half a patch with regions, a whole patch with cubes)")  # fmt: skip
        parser.add_argument("--degrade", default="bicubic", choices=hsi_sr_data.DEGRADATIONS,
                            help="[hsi_sr, image_restoration] how the input is simulated: bicubic downscaling, or a blur with this kernel "
                                 "(and, for super-resolution, one value per block of scale x scale pixels); deblurring "
                                 "needs a kernel")  # fmt: skip
        parser.add_argument("--blur-sigma", type=float,
                            help="[hsi_sr, image_restoration] width of the blur kernel in high-resolution pixels, as the sigma of the Gaussian "
                                 "with the same width at half maximum (default: scale / 2)")  # fmt: skip
        parser.add_argument("--blur-size", type=int,
                            help="[hsi_sr, image_restoration] side of the kernel window in pixels: even for an even --scale, odd for an odd one "
                                 "(default: 4 sigma to each side, 2 sigma for gauss)")  # fmt: skip
        parser.add_argument("--blur-sigma2", type=float,
                            help="[hsi_sr --degrade aniso-gauss] sigma across the main direction (default: half of --blur-sigma)")  # fmt: skip
        parser.add_argument("--blur-angle", type=float,
                            help="[hsi_sr --degrade aniso-gauss, motion] main direction in degrees, from the columns to the rows (default: 45)")  # fmt: skip
        parser.add_argument("--noise-snr", type=float, metavar="DB",
                            help="[hsi_sr, image_restoration] add white Gaussian noise to the low-resolution cube: signal-to-noise ratio in dB "
                                 "per band, 10 log10(mean(x^2) / sigma^2) (default: no noise)")  # fmt: skip
        parser.add_argument("--valid-max", type=float,
                            help="[hsi_sr, image_restoration] values above this one are not measurements: they do not set the value scale, and "
                                 "tiles that contain them are left out. Fill values, NaN and values far from all others are "
                                 "found without this option")  # fmt: skip
        parser.add_argument("--keep-invalid", action="store_true",
                            help="[hsi_sr, image_restoration] take every number of the file as a measurement, as before 2.20.0")  # fmt: skip
        parser.add_argument(
            "--sr-base", default="bicubic", choices=sr_start.CHOICES, help=sr_start.HELP
        )
        parser.add_argument("--diffusion-steps", type=int, default=0,
                            help="[hsi_sr] add conditional diffusion candidates (SR3 conditioning and noise schedule, "
                                 "x0-residual prediction) scored on DDIM samples "
                                 "of this many steps (0 = none). Sampling the validation split costs steps x a "
                                 "forward pass per tile, every time a candidate is scored")  # fmt: skip
        parser.add_argument("--msi-bands", type=int, default=4,
                            help="[hsi_sr --task fusion] channels of the simulated multispectral image")  # fmt: skip
        parser.add_argument("--msi-response",
                            help="[hsi_sr --task fusion] spectral response: a file (msi channels x bands) as .npy/.npz/.mat, or "
                                 "ikonos3, ikonos4, worldview2 (8 channels), worldview3 (16 channels): smooth curves from "
                                 "the published band edges, which need the wavelengths of the bands; default: orthonormal "
                                 "contiguous band groups")  # fmt: skip
        parser.add_argument("--wavelengths",
                            help="[hsi_sr] wavelength of every band in nm, for --msi-response and for the spectra on the run page: a text, CSV, .npy, .npz or .mat file "
                                 "(default: the array `wavelengths` of the data file)")  # fmt: skip
        parser.add_argument("--msi-noise-snr", type=float, metavar="DB",
                            help="[hsi_sr --task fusion] add white Gaussian noise of this SNR to the multispectral image")  # fmt: skip

    def detect(self, path):
        """Only a .npz with an `hr` array: a .mat / .npy cube is classification data unless
        `--plugin hsi_sr` is given."""
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            with np.load(path) as z:
                return 0.97 if {"hr", "HR"} & set(z.files) else 0.0
        except (OSError, ValueError):
            return 0.0

    def prepare(self, args):
        key = getattr(args, "cube_key", None)
        fusion = getattr(args, "task", "auto") == "fusion"
        steps = int(getattr(args, "diffusion_steps", 0) or 0)
        start = getattr(args, "sr_base", None) or sr_start.BICUBIC
        if start != sr_start.BICUBIC and fusion:
            raise sr_start.refused(self.name, start, "needs --task super_resolution: a fusion network starts from the "
                                   "upsampled cube next to the multispectral image")  # fmt: skip
        if start != sr_start.BICUBIC and steps:
            raise sr_start.refused(self.name, start, "does not go with --diffusion-steps: a diffusion network makes the "
                                   "image from noise and starts from nothing else")  # fmt: skip
        try:
            cubes = hsi_sr_data.load(args.data, key, nan_ok=True)
            extra = self._response(args, cubes.shape[-1]) if fusion else {}
            d = hsi_sr_data.build(cubes, scale=args.scale, patch=args.sr_patch, seed=args.seed,
                                  degradation=args.degrade, **extra, **_protocol(args))  # fmt: skip
        except ValueError as e:
            raise CliError(f"hsi_sr: {e}", EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        if steps and fusion:
            raise CliError("hsi_sr: --diffusion-steps supports --task super_resolution only",
                           EXIT_DATA, error_id="E-DATA-UNUSABLE")  # fmt: skip
        if steps < 0 or steps > diffusion.DEFAULTS["timesteps"]:
            raise CliError(f"hsi_sr: --diffusion-steps must be between 0 and {diffusion.DEFAULTS['timesteps']}, got {steps}",
                           EXIT_DATA, error_id="E-DATA-UNUSABLE")  # fmt: skip
        d["diffusion_steps"] = steps
        d["keys"] = {"cube_key": key}
        d["wavelengths"] = hsi_sr_data.known_wavelengths(
            args.data, d["out_dim"], getattr(args, "wavelengths", None)
        )
        i, said = d["info"], []
        warnings = [WARNINGS[i["split_by"]]] if i["split_by"] in WARNINGS else []
        d["warnings"] = warnings
        if start != sr_start.BICUBIC:
            try:
                n = self.back_projection_steps(d)
            except ValueError as e:  # a kernel that is wider than a tile
                raise CliError(f"hsi_sr: {e}", EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
            said = sr_start.attach(d, start, n, i["noise"]["lr_snr"] is not None)
        print(f"[hsi_sr] {'fusion with a ' + str(i['msi_bands']) + '-channel MSI, ' if fusion else ''}"
              f"{i['cubes']} cube(s) {i['cube_shape']}, x{i['scale']} ({i['degradation']}), tiles "
              f"{i['patch']} px, split by {i['split_by']}: train {i['n_train']} / val {i['n_val']} / test {i['n_test']}")  # fmt: skip
        for line in (*d["protocol"], *said):
            print(f"[hsi_sr] {line}")
        if i["invalid"]:
            warnings.append(f"{i['invalid']['text']}. They do not set the value scale, and tiles that would see one "
                                 "are left out.")  # fmt: skip
            left = i["invalid"]["tiles_left_out"]
            if left["te"] > i["n_test"] or left["tr"] > i["n_train"]:
                warnings.append(f"Most tiles of the test region or of training were left out (kept: {i['n_train']} training "
                                     f"patches, {i['n_test']} test tiles): the scores say little about this scene. Repair the "
                                     "invalid values or remove the bands that hold them, then run again.")  # fmt: skip
        if not warnings:
            del d["warnings"]
        return d

    def _back_projection(self, data) -> dict:
        """The row of iterative back-projection, computed once per data set."""
        record = lambda sp, estimate: samples_from(data, sp, estimate)
        return sr_start.row(
            data, lambda: hsi_sr_ref.iterative_back_projection(data, sr_metrics, record)
        )

    def back_projection_steps(self, data) -> int:
        return self._back_projection(data)["iterations"]

    def with_start(self, cands, prof, seed):
        return sr_start.with_start(cands, prof, seed)

    def generate_zoo(self, data, prof, n, seed, presets=True, width=16):
        return self.with_start(
            super().generate_zoo(data, prof, n, seed, presets, width), prof, seed
        )

    @staticmethod
    def _response(args, bands: int) -> dict:
        """The multispectral part of the arguments of `hsi_sr_data.build`."""
        m, resp = int(getattr(args, "msi_bands", 4)), getattr(args, "msi_response", None)
        wl_file = getattr(args, "wavelengths", None)
        if resp not in hsi_sr_data.SENSORS:
            if wl_file:
                raise ValueError("--wavelengths is for the responses with a name: --msi-response "
                                 + ", ".join(hsi_sr_data.SENSORS))  # fmt: skip
            own = (
                {
                    "response": hsi_sr_data.spectral_response(m, bands, resp),
                    "response_name": "from a file",
                }
                if resp
                else {}
            )
            return {"task": "fusion", "msi_bands": m, **own}
        n = len(hsi_sr_data.SENSORS[resp])
        if m not in (4, n):  # 4 is the default of --msi-bands
            raise ValueError(
                f"--msi-bands {m} does not fit --msi-response {resp}, which has {n} channels"
            )
        wl = (hsi_sr_data.load_wavelengths(wl_file, bands) if wl_file
              else hsi_sr_data.data_wavelengths(args.data, bands))  # fmt: skip
        return {"task": "fusion", "msi_bands": n, "response": hsi_sr_data.sensor_response(resp, wl),
                "response_name": f"{resp} (approximated from the published band edges)"}  # fmt: skip

    def profile(self, data):
        i = data["info"]
        p = {
            "task": "super_resolution", "primary_metric": "psnr (mean over bands, dB); also SSIM, SAM, ERGAS",
            "cube_shape": i["cube_shape"], "cubes": i["cubes"], "bands": data["in_dim"], "scale": i["scale"],
            "degradation": i["degradation"], "patch": i["patch"], "split_by": i["split_by"],
            "n_train": i["n_train"], "n_val": i["n_val"], "n_test": i["n_test"], "n_classes": data["out_dim"],
            "shape": data["shape"], "regions": i["regions"], "margin": i["margin"], "stride": i["stride"], "blur": i["blur"],
            "noise": i["noise"], "invalid": i["invalid"], "protocol": data["protocol"],
        }  # fmt: skip
        if i["task"] == "fusion":
            p["task"] = "fusion"
            p["primary_metric"] = (
                "psnr (mean over bands, dB; fusion of the low-resolution cube with a high-resolution MSI); also SSIM, SAM, ERGAS"
            )
            p["msi_bands"] = i["msi_bands"]
        # Heuristic parameter budget (NOT from a paper): ~1000 parameters per training tile (overlapping
        # patches count by the pixels they add), and room for
        # the upsampling head (3 x 3 x width x bands x scale^2) of many-band cubes. A fusion network has no
        # width: each layer maps bands + MSI channels to bands. Six 3 x 3 layers are two stages of any family.
        head = 9 * 64 * data["out_dim"] * i["scale"] ** 2
        if i["task"] == "fusion":
            head = 6 * 9 * (data["out_dim"] + i["msi_bands"]) * data["out_dim"]
        p["max_params"] = int(
            np.clip(1000 * i["n_train"] * min(1, i["stride"] / i["patch"]) ** 2, 2e5, 4e6) + head
        )
        if data.get("diffusion_steps"):
            p["diffusion_steps"] = data["diffusion_steps"]
        if data.get("sr_base"):
            p["sr_base"] = data["sr_base"]
        return p

    def generate(self, prof, n_per_family, seed):
        rng = np.random.default_rng(seed)
        cands, seen = [], set()
        fusion = prof.get("task") == "fusion"
        space, domain = (FUSION_SPACE, "hsi_fusion") if fusion else (SPACE, "hsi_sr")
        for fam in families.HSI_FUSION if fusion else families.HSI_SR:
            for _ in range(n_per_family * 6):
                if sum(c["family"] == fam for c in cands) >= n_per_family:
                    break
                cfg = {"family": fam, "dropout": 0.0, "scale": prof["scale"]}
                if fusion:
                    cfg["msi"] = prof["msi_bands"]
                for k, v in {**space[fam], **TRAIN}.items():
                    cfg[k] = v[int(rng.integers(len(v)))]
                base = sr_start.draw(prof, rng)
                key = (*sorted(cfg.items()), base is None)
                if key in seen:
                    continue
                seen.add(key)
                families.complete(cfg, domain, prof["shape"], prof["n_classes"])
                cfg["params"] = families.count_params(cfg)
                if prof.get("sr_base"):
                    cfg["base"] = base
                if cfg["params"] <= prof["max_params"]:
                    cands.append(cfg)
        if prof.get("diffusion_steps"):
            cands += self._generate_diffusion(prof, n_per_family, rng, seen)
        return cands

    @staticmethod
    def _generate_diffusion(prof, n_per_family, rng, seen):
        """Conditional diffusion candidates (SR3): the network predicts the noise of the packed
        input [y_t | bicubic-upsampled cube | gamma] at the high-resolution size; the score of a
        candidate is the quality of its DDIM samples (dlnet/diffusion.py)."""
        bands, h, w = prof["shape"]
        dims = (2 * bands + 1, h * prof["scale"], w * prof["scale"])
        out = []
        for fam in families.HSI_DIFFUSION:
            for _ in range(n_per_family * 6):
                if sum(c["family"] == fam for c in out) >= n_per_family:
                    break
                cfg = {"family": fam, "dropout": 0.0, "scale": prof["scale"],
                       "diffusion": {"steps": prof["diffusion_steps"]}}  # fmt: skip
                for k, v in {**DIFFUSION_SPACE[fam], **DIFFUSION_TRAIN}.items():
                    cfg[k] = v[int(rng.integers(len(v)))]
                key = tuple(sorted((k, str(v)) for k, v in cfg.items()))
                if key in seen:
                    continue
                seen.add(key)
                try:
                    families.complete(cfg, "hsi_diffusion", dims, prof["n_classes"])
                    cfg["params"] = families.count_params(cfg)
                except (RuntimeError, ValueError):  # a grid this family cannot take
                    continue
                if cfg["params"] <= prof["max_params"]:
                    out.append(cfg)
        return out

    def zoo_input(self, data):
        if data["info"]["task"] == "fusion":
            return None  # the free zoo grammar does not know the packed [hsi | msi] state
        return "map", tuple(data["shape"]), f"sr{data['scale']}"

    def build_model(self, cfg, in_dim, out_dim):
        return zoo.build_model(cfg, in_dim, out_dim)

    def reference(self, data):
        """Classical interpolation of the same low-resolution images (nearest, bilinear, bicubic); a
        single image adds iterative back-projection, which knows the blur; fusion adds the low-rank
        subspace fusion of the low-resolution cube and the MSI."""
        fusion = data["info"]["task"] == "fusion"
        out = []
        for mode in REFERENCES:
            t0, res = time.time(), {"name": f"{mode}_interpolation", "samples": {}}
            for sp in ("va", "te"):
                with torch.no_grad():
                    up = hsi_sr_data.upsample(hsi_sr_data.inputs(data, sp), data["scale"], mode)
                up = hsi_sr_data.blocks(data, sp, up)
                res[sp] = sr_metrics(data["y_raw"][sp], up, data["scale"])
                res["samples"][sp] = samples_from(data, sp, up)
            res["pred"] = up  # of the test part (dlnet/view.py)
            res["seconds"] = round(time.time() - t0, 2)
            out.append(res)
        if fusion:
            low = self._lowrank_fusion(data)
            basis, resp, bands = (hsi_fusion_ref.fit_subspace(data["Xlr"]["tr"], low["rank"]),
                                  torch.tensor(data["preprocess"]["response"], dtype=torch.float32),
                                  data["out_dim"])  # fmt: skip
            low["samples"] = {}
            for sp in ("va", "te"):  # the chosen setting once more: what it did on every tile
                x = self._packed(data, sp)
                pred = hsi_fusion_ref.fuse(basis, resp, x[:, :bands], x[:, bands:], low["prior"])
                found = hsi_sr_data.blocks(data, sp, pred)
                low["samples"][sp] = samples_from(data, sp, found)
            low["pred"] = found
            out.append(low)
        else:
            out.append(self._back_projection(data))
        out.sort(key=lambda r: -r["va"]["score"])
        return out

    @staticmethod
    def _packed(data, sp):
        """The input [upsampled cube | MSI] of a fusion method: the images in one piece, or the tiles."""
        return data["whole"][sp].images if "whole" in data else data["X" + sp]

    @classmethod
    def _lowrank_fusion(cls, data):
        """Low-rank subspace fusion (dlnet/hsi_fusion_ref.py): the subspace comes from the TRAINING
        low-resolution pixels; rank and prior weight are picked on validation, test is only reported."""
        t0, bands = time.time(), data["out_dim"]
        resp = torch.tensor(data["preprocess"]["response"], dtype=torch.float32)
        lr_tr = data["Xlr"]["tr"]

        def run(basis, prior, sp):
            x = cls._packed(data, sp)
            out = hsi_fusion_ref.fuse(basis, resp, x[:, :bands], x[:, bands:], prior)
            return sr_metrics(data["y_raw"][sp], hsi_sr_data.blocks(data, sp, out), data["scale"])

        best = None
        for rank in sorted({min(r, bands) for r in (2, 3, 4, 6, 8, 12, 16)}):
            basis = hsi_fusion_ref.fit_subspace(lr_tr, rank)
            for prior in (1e-3, 1e-2, 1e-1, 1.0):
                va = run(basis, prior, "va")
                if best is None or va["score"] > best[0]["score"]:
                    best = (va, rank, prior, basis)
        va, rank, prior, basis = best
        return {"name": "lowrank_subspace_fusion", "rank": rank, "prior": prior, "va": va,
                "te": run(basis, prior, "te"), "seconds": round(time.time() - t0, 2)}  # fmt: skip

    def data_config(self, data):
        i = data["info"]
        cfg = {
            "scale": i["scale"],
            "patch": i["patch"],
            "degradation": i["degradation"],
            **data["keys"],
            "protocol": data["options"],
            "conditions": data.get("conditions", data["protocol"]),
        }
        if i["task"] == "fusion":
            cfg.update(
                task="fusion", msi_bands=i["msi_bands"], response=data["preprocess"]["response"]
            )
        return cfg
