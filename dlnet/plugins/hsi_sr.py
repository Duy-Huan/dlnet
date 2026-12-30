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

from .. import diffusion, hsi_fusion_ref, hsi_sr_data, zoo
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
data = hsi_sr_data.build(hsi_sr_data.load(a.data, a.cube_key), scale=dc["scale"], patch=dc["patch"],
                         seed=cfg["split_seed"], degradation=dc["degradation"],
                         **{k: dc[k] for k in ("task", "msi_bands", "response") if k in dc})
print("data:", data["info"])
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
    split_unit = "cube (tile when fewer than 5 cubes)"
    zoo_train: ClassVar[dict] = TRAIN

    def add_arguments(self, parser):
        parser.add_argument(
            "--scale", type=int, default=2, help="[hsi_sr] upsampling factor (2, 3, 4, ...)"
        )
        parser.add_argument("--sr-patch", type=int, default=32,
                            help="[hsi_sr] side of a high-resolution tile (a multiple of --scale)")  # fmt: skip
        parser.add_argument("--degrade", default="bicubic", choices=hsi_sr_data.DEGRADATIONS,
                            help="[hsi_sr] how the low-resolution input is simulated")  # fmt: skip
        parser.add_argument("--diffusion-steps", type=int, default=0,
                            help="[hsi_sr] add conditional diffusion candidates (SR3 conditioning and noise schedule, "
                                 "x0-residual prediction) scored on DDIM samples "
                                 "of this many steps (0 = none). Sampling the validation split costs steps x a "
                                 "forward pass per tile, every time a candidate is scored")  # fmt: skip
        parser.add_argument("--msi-bands", type=int, default=4,
                            help="[hsi_sr --task fusion] channels of the simulated multispectral image")  # fmt: skip
        parser.add_argument("--msi-response",
                            help="[hsi_sr --task fusion] spectral response (msi channels x bands) as .npy/.npz/.mat; "
                                 "default: orthonormal contiguous band groups")  # fmt: skip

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
        extra = {}
        try:
            cubes = hsi_sr_data.load(args.data, key)
            if fusion:
                m = int(getattr(args, "msi_bands", 4))
                extra = {"task": "fusion", "msi_bands": m}
                if getattr(args, "msi_response", None):
                    extra["response"] = hsi_sr_data.spectral_response(
                        m, cubes.shape[-1], args.msi_response
                    )
            d = hsi_sr_data.build(cubes, scale=args.scale, patch=args.sr_patch, seed=args.seed,
                                  degradation=args.degrade, **extra)  # fmt: skip
        except ValueError as e:
            raise CliError(f"hsi_sr: {e}", EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        steps = int(getattr(args, "diffusion_steps", 0) or 0)
        if steps and fusion:
            raise CliError("hsi_sr: --diffusion-steps supports --task super_resolution only",
                           EXIT_DATA, error_id="E-DATA-UNUSABLE")  # fmt: skip
        if steps < 0 or steps > diffusion.DEFAULTS["timesteps"]:
            raise CliError(f"hsi_sr: --diffusion-steps must be between 0 and {diffusion.DEFAULTS['timesteps']}, got {steps}",
                           EXIT_DATA, error_id="E-DATA-UNUSABLE")  # fmt: skip
        d["diffusion_steps"] = steps
        d["keys"] = {"cube_key": key}
        i = d["info"]
        print(f"[hsi_sr] {'fusion with a ' + str(i['msi_bands']) + '-channel MSI, ' if fusion else ''}"
              f"{i['cubes']} cube(s) {i['cube_shape']}, x{i['scale']} ({i['degradation']}), tiles "
              f"{i['patch']} px split by {i['split_by']}: train {i['n_train']} / val {i['n_val']} / test {i['n_test']}")  # fmt: skip
        if i["split_by"] == "tile":
            d["warnings"] = [(
                "Fewer than 5 cubes: the tiles of one scene were split, so validation and test tiles are "
                "unseen pixels of the SAME scene. Scores on a new scene can be lower; give several cubes "
                "(.npz with hr (N, H, W, bands)) to test on unseen scenes."
            )]  # fmt: skip
        return d

    def profile(self, data):
        i = data["info"]
        p = {
            "task": "super_resolution", "primary_metric": "psnr (mean over bands, dB); also SSIM, SAM, ERGAS",
            "cube_shape": i["cube_shape"], "cubes": i["cubes"], "bands": data["in_dim"], "scale": i["scale"],
            "degradation": i["degradation"], "patch": i["patch"], "split_by": i["split_by"],
            "n_train": i["n_train"], "n_val": i["n_val"], "n_test": i["n_test"], "n_classes": data["out_dim"],
            "shape": data["shape"],
        }  # fmt: skip
        if i["task"] == "fusion":
            p["task"] = "fusion"
            p["primary_metric"] = (
                "psnr (mean over bands, dB; fusion of the low-resolution cube with a high-resolution MSI); also SSIM, SAM, ERGAS"
            )
            p["msi_bands"] = i["msi_bands"]
        # Heuristic parameter budget (NOT from a paper): ~1000 parameters per training tile, and room for
        # the upsampling head (3 x 3 x width x bands x scale^2) of many-band cubes.
        head = 9 * 64 * data["out_dim"] * (1 if i["task"] == "fusion" else i["scale"] ** 2)
        p["max_params"] = int(np.clip(1000 * i["n_train"], 2e5, 4e6) + head)
        if data.get("diffusion_steps"):
            p["diffusion_steps"] = data["diffusion_steps"]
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
                key = tuple(sorted(cfg.items()))
                if key in seen:
                    continue
                seen.add(key)
                families.complete(cfg, domain, prof["shape"], prof["n_classes"])
                cfg["params"] = families.count_params(cfg)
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
        """Classical interpolation of the same low-resolution tiles (nearest, bilinear, bicubic);
        fusion adds the low-rank subspace fusion of the low-resolution cube and the MSI."""
        fusion = data["info"]["task"] == "fusion"
        lr = data["Xlr"] if fusion else {sp: data["X" + sp] for sp in ("va", "te")}
        out = []
        for mode in REFERENCES:
            t0, res = time.time(), {"name": f"{mode}_interpolation", "samples": {}}
            for sp in ("va", "te"):
                with torch.no_grad():
                    up = hsi_sr_data.upsample(lr[sp], data["scale"], mode)
                res[sp] = sr_metrics(data["y_raw"][sp], up.numpy(), data["scale"])
                res["samples"][sp] = samples_from(data, sp, up.numpy())
            res["seconds"] = round(time.time() - t0, 2)
            out.append(res)
        if fusion:
            low = self._lowrank_fusion(data)
            basis, resp, bands = (hsi_fusion_ref.fit_subspace(data["Xlr"]["tr"], low["rank"]),
                                  torch.tensor(data["preprocess"]["response"], dtype=torch.float32),
                                  data["out_dim"])  # fmt: skip
            low["samples"] = {}
            for sp in ("va", "te"):  # the chosen setting once more: what it did on every tile
                x = data["X" + sp]
                pred = hsi_fusion_ref.fuse(basis, resp, x[:, :bands], x[:, bands:], low["prior"])
                low["samples"][sp] = samples_from(data, sp, pred.numpy())
            out.append(low)
        out.sort(key=lambda r: -r["va"]["score"])
        return out

    @staticmethod
    def _lowrank_fusion(data):
        """Low-rank subspace fusion (dlnet/hsi_fusion_ref.py): the subspace comes from the TRAINING
        low-resolution pixels; rank and prior weight are picked on validation, test is only reported."""
        t0, bands = time.time(), data["out_dim"]
        resp = torch.tensor(data["preprocess"]["response"], dtype=torch.float32)
        lr_tr = data["Xlr"]["tr"]

        def run(basis, prior, sp):
            x = data["X" + sp]
            out = hsi_fusion_ref.fuse(basis, resp, x[:, :bands], x[:, bands:], prior)
            return sr_metrics(data["y_raw"][sp], out.numpy(), data["scale"])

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
        }
        if i["task"] == "fusion":
            cfg.update(
                task="fusion", msi_bands=i["msi_bands"], response=data["preprocess"]["response"]
            )
        return cfg
