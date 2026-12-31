"""Hyperspectral image plugin: cube + ground-truth map -> pixel classification."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import ClassVar

import numpy as np

from .. import core, hsi_data, threads, zoo
from ..cli_util import EXIT_DATA, CliError, log
from ..core import compute_metrics, samples_from
from ..profile import capacity_hint, intrinsic_dim_report, rounded, twonn_intrinsic_dim
from ..zoo import families
from . import DomainPlugin

HERE = Path(__file__).parent.parent

TRAIN_PY = '''"""Full training recipe for this HSI baseline. Usage:
    python train.py --data cube.mat --gt gt.mat [--cube-key K] [--gt-key K] [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
Requires: torch, numpy, scipy.
"""
import argparse
import json
from pathlib import Path

import torch
import core
import hsi_data
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--gt")
ap.add_argument("--cube-key", default=cfg["data"].get("cube_key"))
ap.add_argument("--gt-key", default=cfg["data"].get("gt_key"))
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

cube, gt = hsi_data.load(a.data, a.gt, a.cube_key, a.gt_key)
data = hsi_data.rebuild(cube, gt, cfg)  # the split of the search
print("data:", {k: v for k, v in data["info"].items() if k not in ("classes", "class_pixels")})
torch.manual_seed(a.seed)  # BEFORE the weights are made, as the search does: --seed repeats
model = build_model(cfg["arch"], data["in_dim"], data["out_dim"])
print(f"params={count_params(model):,} epochs={a.epochs}")
tr, best_val = core.train_full(
    model, data, a.lr, a.wd, a.batch, a.epochs, seed=a.seed,
    device=a.device, amp=a.amp, recipe=cfg["recipe"].get("name"),
)
core.report_final(tr)
core.save_artifacts(model, data, HERE)
print(f"saved {HERE / 'model.pt'} and preprocess.json; predict with: python predict.py --data <new file>")
'''

TEST_PY = """import json
from pathlib import Path

import torch

from model import build_model


def test_forward_shape():
    cfg = json.load(open(Path(__file__).parent.parent / "config.yaml"))
    p = cfg["data"]["patch"]
    m = build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"]).eval()
    out = m(torch.randn(2, cfg["in_dim"], p, p))
    assert out.shape == (2, cfg["out_dim"])
"""

SPACE = {
    "cnn1d": {"width": [16, 32, 64], "depth": [2, 3], "dropout": [0.0, 0.2, 0.4]},
    "cnn2d": {"width": [32, 64, 128], "depth": [2, 3], "dropout": [0.0, 0.2, 0.4]},
    "tucker_cnn2d": {
        "width": [64, 128, 256],
        "depth": [2, 3, 4],
        "dropout": [0.0, 0.2, 0.4],
        "rank_ratio": [0.25, 0.5],
    },
    "cnn3d": {"width": [8, 16], "depth": [2, 3], "dropout": [0.0, 0.2, 0.4]},
    "hybridsn": {"width": [4, 8], "dropout": [0.2, 0.4]},
    "resnet2d": {"width": [32, 64, 128], "depth": [1, 2, 3], "dropout": [0.0, 0.2, 0.4]},
    "dwsep2d": {"width": [32, 64, 128], "depth": [2, 3, 4], "dropout": [0.0, 0.2, 0.4]},
    "convnext2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    "spec_transformer": {"width": [32, 64], "depth": [1, 2], "dropout": [0.0, 0.1]},
    "ssrn": {"width": [8, 16, 24], "depth": [1, 2], "dropout": [0.0, 0.2, 0.4]},
    # frequency domain (FFT -> learned op on the spectrum -> iFFT), dlnet/zoo/ops_freq.py
    "gfnet2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    "fno2d": {"width": [32, 64], "depth": [2, 3, 4], "dropout": [0.0, 0.2]},
    "afno2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    "ffc2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    "fcanet2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2, 0.4]},
    "spec_fft2d": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2, 0.4]},
    "fourier_ss": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    # v1.0: Mamba / transformer HSI networks from their official code (dlnet/zoo/ops_hsi.py)
    "mambahsi": {"width": [32, 64], "depth": [2, 3], "dropout": [0.0, 0.2]},
    "mambahsi_plus": {"width": [32, 64], "depth": [2, 3], "dropout": [0.0, 0.2]},
    "ssftt": {"width": [64], "depth": [1], "dropout": [0.0, 0.1]},
    "fahm": {"width": [64], "depth": [1], "dropout": [0.0, 0.1], "size": ["small", "tiny", "base"]},
    # v2.12.0: HSI classification blocks (dlnet/zoo/ops_hsicls.py)
    "vmamba": {"width": [32, 64], "depth": [2, 3], "dropout": [0.0, 0.2]},
    "vim_hsi": {"width": [32, 64], "depth": [1, 2, 3], "dropout": [0.0, 0.2]},
    "spectralformer": {"width": [64, 32], "depth": [3, 5], "dropout": [0.1, 0.0]},
    "spectral_moe": {"width": [32, 64], "depth": [1, 2], "dropout": [0.0, 0.1]},
    # block choice comes from the grammar (hsi_lib.sample_composed), sizes from here
    "composed": {"width": [32, 64], "depth": [1, 2], "dropout": [0.0, 0.2, 0.4]},
}
TRAIN = {"lr": [1e-3, 3e-3], "wd": [1e-4, 1e-3], "batch": [32, 64]}
# Sequential-scan families train 30-60x slower per step than a convolutional one on CPU
# (doc/algorithms.md section 8, and they lost to resnet2d there): a search samples at most this many
# configurations of each, so probing and training them cannot take a large share of a short budget.
SLOW_FAMILIES = {"vmamba": 2, "vim_hsi": 2}


def _fractions(text: str) -> tuple[float, ...]:
    """`--frac train,val[,test]`; the test part is what the first two leave."""
    try:
        frac = tuple(float(x) for x in text.split(","))
    except ValueError:
        frac = ()
    if len(frac) not in (2, 3) or not (frac[0] > 0 and frac[1] >= 0 and frac[0] + frac[1] < 1):
        raise CliError(
            f"--frac {text}: give the shares of train,val,test, for example 0.1,0.1,0.8",
            error_id="E-OPTION-VALUE",
        )
    return frac


def _load(args, split_file):
    """Cube and ground truth; with a split file and no ground truth, how to make one from the maps."""
    try:
        return hsi_data.load(args.data, args.gt, args.cube_key, args.gt_key)
    except ValueError as e:
        if split_file and not args.gt and "pick the ground truth" in str(e):
            raise ValueError(
                f"{e}. --split-file needs the ground truth too; when you have only the two maps, make "
                "it from them: numpy.save('gt.npy', numpy.maximum(train, test)), then --gt gt.npy"
            ) from None
        raise


def _wrapped_warnings(cube: np.ndarray) -> list[str]:
    """Small negative numbers read as 65535, 65534...: said with the words of `--plugin hsi_sr`. The cube is
    not changed: only its owner knows that the numbers are signed."""
    from ..hsi_sr_data import _find_invalid

    if not 64000 < cube.max() <= 65535:
        return []
    found = _find_invalid(cube[None], np.zeros((1, *cube.shape[:2]), np.int8), None)[2]
    text = found["text"] if found else ""
    return [text] if "astype('int16')" in text else []


def _split_warnings(d: dict, patch: int) -> list[str]:
    """What the user must know about the split of `d`, measured on it."""
    info, mode, out = d["info"], d["split_mode"], []
    if d["leaky_split"]:  # audit R1: 99.6 % overlap on Indian Pines
        val, test = (info["overlap"][k] for k in ("val", "test"))
        out.append(
            f"{test:.1%} of the test patches and {val:.1%} of the validation patches share input pixels "
            f"with training patches (--split {mode}, --patch {patch}), so scores are optimistic (spatial "
            "leakage) and no win is declared. Use --split disjoint for an honest estimate on new ground."
        )
    if small := info.get("small_classes"):
        does = (
            "only trained on, so the scores say nothing about it"
            if d["keys"]["small"] == "keep-train"
            else "left out"
        )
        out += [
            f"class {c['class']} cannot be in training, validation and test without shared pixels: "
            f"{c['why']}. It is {does} (--small-classes keep-train|drop; a smaller --patch needs less room)"
            for c in small
        ]
    if note := info.get("val_note"):
        out.append(f"--split-file: {note}. A map `val` in the file fixes them.")
    if mode in ("block", "disjoint"):  # by the kind of split only, not by a measured correlation
        out.append(
            f"A {mode} split (--split {mode}) puts validation and test in different places of the scene, so the "
            "validation ranking may not transfer to test (places differ in class mix and "
            "spectra). Check it: repeat the design with another --seed (other places) and trust "
            "the test margin only if the top-1 stays the same."
        )
    if mode == "block":
        out.append(
            "--split block draws new test blocks for every extra split, so with several splits (the "
            "default is 3) test pixels take part in the selection and no win can be declared. Use "
            "--cv-splits 1, or --split disjoint, whose splits share the test pixels."
        )
    return out


def _split_table(d: dict) -> list[str]:
    """The pixels per class and part for leaderboard.md."""
    info = d["info"]
    rows = [
        f"| {c['class']} | {c['train']} | {c['val']} | {c['test']} | {c['left_out']} |"
        for c in info["class_pixels"]
    ]
    return [
        f"\n## Pixels per class (--split {d['split_mode']})\n",
        "| class | train | validation | test | left out |\n|---|---|---|---|---|",
        *rows,
        f"\nTest patches that share an input pixel with a training patch: {info['overlap']['test']:.1%} (measured).",
    ]


class HSIPlugin(DomainPlugin):
    name = "hsi"
    model_file = HERE / "zoo_model.py"
    extra_files: ClassVar[dict[str, Path]] = {"hsi_data.py": HERE / "hsi_data.py"}
    train_template = TRAIN_PY
    test_template = TEST_PY
    metric_keys = ("accuracy", "balanced_accuracy", "kappa")  # OA, AA, Kappa
    formats = (".mat", ".npy", ".npz")
    tasks = ("classification",)
    split_unit = (
        "group of neighbouring pixels of one class (--split disjoint), labelled pixel (--split pixel) "
        "or spatial block (--split block)"
    )

    def add_arguments(self, parser):
        parser.add_argument("--gt", help="[hsi] ground-truth file (omit if inside --data)")
        parser.add_argument("--cube-key", help="[hsi] array name of the cube")
        parser.add_argument("--gt-key", help="[hsi] array name of the ground truth")
        parser.add_argument(
            "--split",
            default="auto",
            choices=["auto", "disjoint", "pixel", "block"],
            help="[hsi] how labelled pixels are divided. disjoint: every class in training, validation "
            "and test, and no two parts share an input pixel (honest on new ground); pixel: at random, "
            "as many papers do (optimistic when --patch > 1); block: whole square blocks (auto: "
            "disjoint when --patch > 1, else pixel)",
        )
        parser.add_argument(
            "--frac",
            help="[hsi] train,val,test fractions, e.g. 0.1,0.1,0.8 (default: disjoint 0.25,0.15,0.6; "
            "pixel 0.1,0.1,0.8; block 0.25,0.1,0.65)",
        )
        parser.add_argument(
            "--train-per-class",
            type=int,
            metavar="N",
            help="[hsi] N training pixels of every class instead of --frac, as most papers report; the "
            "rest is test (disjoint, pixel). A small class gives at most half of its pixels",
        )
        parser.add_argument(
            "--val-per-class",
            type=int,
            metavar="M",
            help="[hsi] M validation pixels of every class, to pick the network (default: as many as "
            "--train-per-class; with --split-file: a fifth of the training pixels)",
        )
        parser.add_argument(
            "--small-classes",
            default="keep-train",
            choices=["keep-train", "drop"],
            help="[hsi] --split disjoint: a class that is too small to be in all three parts without "
            "shared pixels is only trained on (keep-train), or left out of the problem (drop)",
        )
        parser.add_argument(
            "--split-file",
            metavar="FILE",
            help="[hsi] use fixed training and test pixels: a .mat or .npz with the maps `train` and "
            "`test` (and `val`), or two files train.mat,test.mat; class number per pixel, 0 = not used",
        )
        parser.add_argument(
            "--save-split",
            metavar="FILE",
            help="[hsi] write the pixels of every part to a .npz or .mat that --split-file reads",
        )
        parser.add_argument("--patch", type=int, default=9, help="[hsi] odd patch size")
        parser.add_argument(
            "--pca", type=int, default=30, help="[hsi] spectral components (0 = keep all bands)"
        )
        parser.add_argument(
            "--block-size", type=int, default=16, help="[hsi] block size for --split block"
        )

    @staticmethod
    def split_mode(args) -> str:
        """The split actually used. A patch model on a pixel split reads validation / test pixels
        inside the patches of training pixels (UX-003), so `auto` means disjoint whenever patch > 1."""
        if getattr(args, "split_file", None):
            return "file"
        if args.split != "auto":
            return args.split
        return "disjoint" if args.patch > 1 else "pixel"

    def default_cv_splits(self, args):
        # Validation is a few places of the scene: one split ranks noisily (agent.md 9.7).
        return 3 if self.split_mode(args) in ("disjoint", "block") else 1

    def _checked_counts(self, args) -> tuple[int, int] | None:
        """(training, validation) pixels per class, or None; refuses options that contradict."""
        n, m = getattr(args, "train_per_class", None), getattr(args, "val_per_class", None)
        file, mode = getattr(args, "split_file", None), self.split_mode(args)
        why = None
        if file and (args.split != "auto" or n is not None or args.frac):
            why = "--split-file fixes the training and test pixels: leave out --split, --frac and --train-per-class"
        elif n is not None and args.frac:
            why = "--train-per-class and --frac both set the size of the parts: give one of them"
        elif (n is not None or m is not None) and mode == "block":
            why = "--train-per-class and --val-per-class need --split disjoint or --split pixel"
        elif m is not None and n is None and not file:
            why = "--val-per-class needs --train-per-class too (or --split-file)"
        elif min(1 if v is None else v for v in (n, m)) < 1:
            why = "--train-per-class and --val-per-class must be at least 1"
        save = getattr(args, "save_split", None)
        for flag in ("data", "gt"):
            other = getattr(args, flag, None)
            if save and other and Path(save).resolve() == Path(other).resolve():
                why = f"--save-split {save} is the file of --{flag}: it would be overwritten, give another name"
        if why:
            raise CliError(why, error_id="E-OPTION-VALUE")
        if n is None:
            return None if m is None else (0, m)
        return n, n if m is None else m

    def detect(self, path):
        p = str(path).lower()
        if p.endswith((".mat", ".npy")):
            return 0.9
        if not p.endswith(".npz"):
            return 0.0
        try:  # a scene: a cube (H, W, B), and no per-sample label vector next to it
            with np.load(path) as z:
                shapes = {k: z[k].shape for k in z.files}
        except (OSError, ValueError):
            return 0.0
        n_first = {sh[0] for sh in shapes.values() if len(sh) >= 2}
        per_sample = any(len(sh) == 1 and sh[0] in n_first for sh in shapes.values())
        return 0.05 if per_sample or not any(len(sh) == 3 for sh in shapes.values()) else 0.9

    def prepare(self, args):
        if args.patch < 1 or args.patch % 2 == 0:
            raise CliError("--patch must be odd and at least 1", error_id="E-OPTION-VALUE")
        for flag, value, low in (("--pca", args.pca, 0), ("--block-size", args.block_size, 1)):
            if value < low:
                raise CliError(
                    f"{flag} must be at least {low}, got {value}", error_id="E-OPTION-VALUE"
                )
        frac = _fractions(args.frac) if args.frac else None
        per_class = self._checked_counts(args)
        split_file, save_split = (getattr(args, k, None) for k in ("split_file", "save_split"))
        cube, gt = _load(args, split_file)
        try:
            masks = hsi_data.load_split(split_file, gt) if split_file else None
            d = hsi_data.build(
                cube,
                gt,
                split=self.split_mode(args),
                seed=args.seed,
                patch=args.patch,
                pca=args.pca,
                frac=frac,
                block=args.block_size,
                per_class=per_class,
                small=getattr(args, "small_classes", "keep-train"),
                masks=masks,
            )
        except ValueError as e:  # a split that cannot be used: a message, not a traceback
            raise CliError(f"hsi: {e}", EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        if (
            save_split and core._FIXED_TEST is None
        ):  # the first split of a design, not the extra ones
            try:
                hsi_data.save_split(save_split, d, gt)
            except (OSError, ValueError) as e:
                raise CliError(
                    e if isinstance(e, ValueError) else f"--save-split {save_split}: {e}",
                    error_id="E-OPTION-VALUE",
                ) from None
            print(f"[load] split written to {save_split} (use it again with --split-file)")
        levels = (0.9, 0.95, 0.99)
        ranks = hsi_data.multilinear_ranks(cube, levels)
        d["info"]["multilinear_rank_99"] = ranks[-1]
        d["info"]["multilinear_rank_levels"] = {str(e): r for e, r in zip(levels, ranks)}
        d["info"]["cube_shape"] = list(cube.shape)
        d["keys"] = {"cube_key": args.cube_key, "gt_key": args.gt_key}
        d["keys"].update(per_class=per_class, small=getattr(args, "small_classes", "keep-train"))
        d["class_names"] = hsi_data.class_names(d["classes"], args.data, args.gt)
        if d["class_names"]:  # train.py reads only the arrays
            d["keys"]["class_names"] = d["class_names"]
        if split_file:
            d["keys"]["parts"] = hsi_data.pack_parts(d, gt.shape)
        d["leaky_split"] = max(d["info"]["overlap"].values()) > 0
        d["warnings"] = [*_split_warnings(d, args.patch), *_wrapped_warnings(cube)]
        d["split_md"] = _split_table(d)
        for w in d["warnings"]:
            print(f"[warning] {w}")
        return d

    def profile(self, data):
        i = data["info"]
        spectra = data["Xnp"]["tr"]
        d_int = twonn_intrinsic_dim(spectra)
        rep = intrinsic_dim_report(spectra)
        n = i["n_train"]
        p = {
            "task": "classification",
            "primary_metric": "accuracy (OA); also AA, Kappa",
            "cube_shape": i["cube_shape"],
            "n_classes": data["out_dim"],
            "n_train": n,
            "n_val": i["n_val"],
            "n_test": i["n_test"],
            "n_features": data["in_dim"],  # spectral components after the stem
            "patch": data["patch"],
            "split": data["split_mode"],
            "frac": i["frac"],
            "class_pixels": i["class_pixels"],
            "small_classes": i.get("small_classes", []),
            "validation": i.get("val_note"),
            "test_patches_sharing_training_pixels": round(i["overlap"]["test"], 4),
            "val_patches_sharing_training_pixels": round(i["overlap"]["val"], 4),
            "dropped_by_margin": i["n_dropped_by_margin"],
            "pca_energy_kept": round(i["pca_energy_kept"], 4),
            "multilinear_rank_99": i["multilinear_rank_99"],  # (rows, cols, bands), Tucker/HOSVD
            "multilinear_rank_levels": i.get("multilinear_rank_levels"),  # energy -> rank
            "intrinsic_dim": round(d_int, 2),
            "scaling_exponent_hat": round(4.0 / max(d_int, 1e-6), 3),
            "intrinsic_dim_estimators": rounded(rep),
            "capacity_hint": capacity_hint(rep["value"], n, data["in_dim"]),
            "classes_missing_train": i["classes_missing_train"],
            "classes_missing_test": i["classes_missing_test"],
        }
        # Heuristic parameter budget (NOT derived from the paper): ~500 params per training pixel.
        p["max_params"] = int(np.clip(500 * n, 1e5, 4e6))
        return p

    def generate(self, prof, n_per_family, seed):
        rng = np.random.default_rng(seed)
        cands, seen = [], set()
        for fam in families.HSI:
            limit = min(n_per_family, SLOW_FAMILIES.get(fam, n_per_family))
            for _ in range(n_per_family * 6):
                if sum(c["family"] == fam for c in cands) >= limit:
                    break
                cfg = {"family": fam, "patch": prof["patch"]}
                for k, v in {**SPACE[fam], **TRAIN}.items():
                    cfg[k] = v[int(rng.integers(len(v)))]
                if fam == "composed":
                    cfg.update(families.sample_composed(rng))
                key = tuple(sorted(cfg.items()))
                if key in seen:
                    continue
                seen.add(key)
                try:  # static check, then cost model (v0): the parameter count of the whole model
                    families.complete(
                        cfg,
                        "hsi",
                        (prof["n_features"], prof["patch"], prof["patch"]),
                        prof["n_classes"],
                    )
                    cfg["params"] = families.count_params(cfg)
                except (RuntimeError, ValueError):
                    continue
                if cfg["params"] <= prof["max_params"]:
                    cands.append(cfg)
        return cands

    extra_dirs: ClassVar[dict[str, Path]] = {"zoo": HERE / "zoo"}

    def zoo_input(self, data):
        return "map", (data["in_dim"], data["patch"], data["patch"]), "cls"

    def build_model(self, cfg, in_dim, out_dim):
        return zoo.build_model(cfg, in_dim, out_dim)

    def reference(self, data):
        """Classical baselines on the same split: spectral-only AND spectral+spatial (patch-mean).

        A spectral-only reference would be unfair against patch-based CNNs. SVM's C is picked on
        validation from {1, 10, 100}.
        """
        import torch
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC

        def spatial(split):
            st, out = data["X" + split], []
            for i in range(0, len(st), 2048):
                out.append(st[torch.arange(i, min(i + 2048, len(st)))].mean(dim=(2, 3)).numpy())
            return np.hstack([data["Xnp"][split], np.vstack(out)])

        feats = {
            "spectral": {sp: data["Xnp"][sp] for sp in ("tr", "va", "te")},
            "spectral_spatial": {sp: spatial(sp) for sp in ("tr", "va", "te")},
        }
        y = data["y_raw"]

        def fit(model, F):
            """One fitted model: its score on validation and what it took. Test comes later, once."""
            t0 = time.time()
            model.fit(F["tr"], y["tr"])
            pred = np.asarray(model.predict(F["va"]))
            score = compute_metrics(y["va"], pred, "classification", "accuracy")
            return {"model": model, "pred": pred, "va": score, "seconds": time.time() - t0}

        # libsvm uses one thread and releases the GIL: the C values and feature sets run side by side.
        # The forests come after them, because each one already uses all the threads.
        jobs = threads.current()
        with ThreadPoolExecutor(jobs if jobs > 0 else None) as pool:
            svms = {
                fname: [pool.submit(fit, SVC(C=c, gamma="scale"), F) for c in (1, 10, 100)]
                for fname, F in feats.items()
            }
        out = []
        for fname, F in feats.items():
            forest = RandomForestClassifier(300, n_jobs=jobs, random_state=0)
            tries = {
                f"svm_rbf_{fname}": [f.result for f in svms[fname]],
                f"random_forest_{fname}": [partial(fit, forest, F)],
            }
            for name, runs in tries.items():
                try:
                    fitted = [run() for run in runs]
                except ValueError as e:  # e.g. one class in train: skip, say why
                    log(f"[reference] {name} skipped: {e}")
                    continue
                best = max(fitted, key=lambda r: r["va"]["score"])  # the first one of equals
                test = np.asarray(best["model"].predict(F["te"]))
                out.append(
                    {
                        "name": name,
                        "seconds": round(sum(r["seconds"] for r in fitted), 1),
                        "va": best["va"],
                        "te": compute_metrics(y["te"], test, "classification", "accuracy"),
                        "samples": {
                            "va": samples_from(data, "va", best["pred"]),
                            "te": samples_from(data, "te", test),
                        },
                        "pred": test,  # dlnet/view.py
                    }
                )
        if not out:
            raise CliError(
                "hsi: no reference baseline could be fitted on the training split (it has "
                f"{len(set(data['y_raw']['tr'].tolist()))} class); use a smaller --block-size or "
                "--patch, a larger --frac, or more labelled pixels",
                EXIT_DATA,
                error_id="E-DATA-UNUSABLE",
            )
        out.sort(key=lambda r: -r["va"]["score"])
        return out

    def data_config(self, data):
        i = data["info"]
        return {
            "split": data["split_mode"],
            "frac": i["frac"],
            "patch": data["patch"],
            "pca": i["pca_components"] if i["pca_components"] < i["bands"] else 0,
            "block": i["block"],
            **data.get("keys", {}),
        }
