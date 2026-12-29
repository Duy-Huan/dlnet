"""`dlnet gan`: DCGAN-style generative adversarial networks built from the zoo, ranked by MMD^2.

For images X (N, H, W[, C]) scaled to [-1, 1]:
  generator      latent vector -> feature map -> transposed convolutions -> tanh image (zoo ops)
  discriminator  strided convolutions with LeakyReLU -> one logit (zoo ops)
  training       Adam(2e-4, betas 0.5 / 0.999), non-saturating generator loss (Goodfellow et al., 2014;
                 Radford et al., arXiv:1511.06434), the best checkpoint by MMD^2 on the validation images
  metric         unbiased squared maximum mean discrepancy (Gretton et al. 2012) between generated and real
                 images in pixel space, Gaussian kernels with the median-heuristic bandwidth x {0.5, 1, 2}.
                 Lower is better; 0 up to noise means the two samples cannot be told apart by this test.
  baselines      a Gaussian fitted to the training images (full covariance), and the training images
                 themselves (the best a model that only memorises could do), against the same real images.
There is no Inception network here, so no FID: pixel-space MMD is a coarse measure that favours blurry samples.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import cli_util, jsonsafe, manifest
from .array_data import layout_note
from .cli_util import (
    BUDGET_HELP,
    EXIT_DATA,
    CliError,
    add_device_options,
    budget_arg,
    positive_int,
)
from .export import TESTS_CONFTEST
from .gan_data import load, mmd2, train_gan
from .plugins import readable

HERE = Path(__file__).parent

TRAIN_PY = '''"""Re-train this GAN. Usage: python train.py --data images.npz [--epochs 60] [--seed 0]
The default seed is the one of generator.pt. Writes generator.pt (the best epoch). Requires: torch, numpy."""
import argparse
import json
from pathlib import Path

import torch

import gan_data
from model import build_model

HERE = Path(__file__).resolve().parent
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=cfg["recipe"]["seed"])
a = ap.parse_args()
X = gan_data.load(a.data, cfg["data"]["x_key"], cfg["split_seed"])
torch.manual_seed(a.seed)
G, D = build_model(cfg["generator"]), build_model(cfg["discriminator"])
res = gan_data.train_gan(G, D, X["train"], X["val"], cfg["arch"]["zdim"], a.epochs, batch=cfg["arch"]["batch"], seed=a.seed)
print("val MMD^2:", res["best_mmd"])
torch.save(G.state_dict(), HERE / "generator.pt")
'''

SAMPLE_PY = '''"""Draw images from generator.pt. Usage: python sample.py [--n 16] -> samples.npy (N, C, H, W) in [-1, 1]."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import build_model

HERE = Path(__file__).resolve().parent
cfg = json.load(open(HERE / "config.yaml"))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=16)
a = ap.parse_args()
G = build_model(cfg["generator"])
G.load_state_dict(torch.load(HERE / "generator.pt", weights_only=True))
G.eval()
with torch.no_grad():
    np.save("samples.npy", G(torch.randn(a.n, cfg["arch"]["zdim"])).numpy())
'''


def generator_spec(c, s, levels, channels, width):
    layers = [{"op": "vec_to_map", "c": c, "s": s}]
    ch = c
    for _ in range(levels):
        ch = max(ch // 2, 8)
        layers.append({"op": "up_deconv", "out": ch})
    layers.append(
        {"op": "conv_bn_act", "out": channels, "k": 3, "s": 1, "act": "tanh", "norm": "none"}
    )
    return {"op": "seq", "body": layers}


def discriminator_spec(width, levels):
    layers = []
    for i in range(levels):
        layers.append(
            {
                "op": "conv_bn_act",
                "out": width * 2**i,
                "k": 3,
                "s": 2,
                "act": "leaky",
                "norm": "none" if i == 0 else "batch",
            }
        )
    return {"op": "seq", "body": [*layers, {"op": "gap", "mode": "avg"}]}


def make_pair(cfg, channels, size):
    """Generator and discriminator configs for an image size; ValueError if the size does not fit."""
    lv = cfg["levels"]
    if size % 2**lv or size // 2**lv < 1:
        raise ValueError(f"{lv} upsampling levels do not reach size {size}")
    g = {
        "spec": generator_spec(cfg["gen_c"], size // 2**lv, lv, channels, cfg["width"]),
        "input": {"kind": "vec", "dims": [cfg["zdim"]]},
        "head": "none",
        "out_dim": 1,
    }
    d = {
        "spec": discriminator_spec(cfg["width"], lv),
        "input": {"kind": "map", "dims": [channels, size, size]},
        "head": "cls",
        "out_dim": 1,
    }
    return g, d


def build_pair(cfg, channels, size):
    """(generator, discriminator) modules; ValueError if the generator does not produce a (channels, size, size) image."""
    from . import zoo
    from .zoo.core import check

    g, d = make_pair(cfg, channels, size)
    info = check(g["spec"], "vec", tuple(g["input"]["dims"]))
    if (info["kind"], info["dims"]) != ("map", (channels, size, size)):
        raise ValueError(
            f"generator output {info['kind']} {info['dims']}, expected a ({channels}, {size}, {size}) image"
        )
    return zoo.build_model(g), zoo.build_model(d)


def _data(path, key, seed):
    with readable(path):
        try:
            return load(path, key, seed)
        except ValueError as e:
            raise CliError(f"{path}: {e}", EXIT_DATA, error_id="E-DATA-UNUSABLE") from None


def run(args) -> int:
    with cli_util.apply_device(args, cpu_only="gan"):
        return _run(args)


def _run(args) -> int:
    from . import export

    t0 = time.time()
    export.check_out_dir(args.out)
    data = _data(args.data, args.x_key, args.seed)
    n_tr, c, size, width = data["train"].shape
    if size != width:
        fix = (
            layout_note({"kind": "image", "shape": (c, size, width)}) or "crop, pad or resize them"
        )
        raise CliError(f"{args.data}: images of {size} x {width}; `dlnet gan` needs square images "
                       f"({fix})", EXIT_DATA, error_id="E-GAN-SIZE")  # fmt: skip
    print(
        f"[gan] images {tuple(data['train'].shape[1:])}  train/val/test = {n_tr}/{len(data['val'])}/{len(data['test'])}"
    )
    rng = np.random.default_rng(args.seed)
    grid = {
        "width": [16, 32],
        "gen_c": [32, 64],
        "zdim": [16, 64],
        "levels": [1, 2, 3],
        "batch": [32, 64],
    }
    cfgs, seen = [], set()
    for _ in range(40 * args.candidates):
        if len(cfgs) >= args.candidates:
            break
        cfg = {k: v[int(rng.integers(len(v)))] for k, v in grid.items()}
        cfg["batch"] = min(cfg["batch"], n_tr)
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        try:
            build_pair(cfg, c, size)
            cfgs.append(cfg)
        except ValueError:
            continue
    if not cfgs:
        raise CliError(f"no valid generator for image size {size}", error_id="E-GAN-SIZE")
    total, mode = (
        (args.budget_s, "time")
        if getattr(args, "budget_s", None)
        else cli_util.parse_budget_mode(args.budget)
    )
    epochs, per_run = args.epochs, None
    if mode == "work":  # epochs over all runs: no clock, so the run repeats exactly
        epochs = max(1, min(epochs, int(total / (len(cfgs) * args.seeds))))
    else:
        per_run = (total - (time.time() - t0)) / len(cfgs) / args.seeds
    rows = []
    for cfg in cfgs:
        vals, tests, ran, best_state, best_val, best_seed = [], [], [], None, float("inf"), 0
        for s in range(args.seeds):
            torch.manual_seed(args.seed + s)  # the first weights too, as in train.py of the package
            G, D = build_pair(cfg, c, size)
            res = train_gan(
                G,
                D,
                data["train"],
                data["val"],
                cfg["zdim"],
                epochs,
                cfg["batch"],
                seed=args.seed + s,
                deadline=None if per_run is None else time.time() + per_run,
            )
            G.eval()
            with torch.no_grad():
                tests.append(
                    mmd2(
                        G(torch.randn(min(400, len(data["test"])), cfg["zdim"])), data["test"][:400]
                    )
                )
            vals.append(res["best_mmd"])
            ran.append(len(res["curve"]))
            if best_state is None or res["best_mmd"] < best_val:
                best_val, best_state, best_seed = res["best_mmd"], res["state"], args.seed + s
        rows.append({"cfg": cfg, "val_mmd": float(np.mean(vals)), "val_std": float(np.std(vals)), "test_mmd": float(np.mean(tests)), "test_std": float(np.std(tests)),
                     "params": sum(p.numel() for p in G.parameters()) + sum(p.numel() for p in D.parameters()), "_state": best_state, "epochs": max(ran), "seed": best_seed})  # fmt: skip
        print(
            f"[gan] {cfg}  val MMD^2 {rows[-1]['val_mmd']:.4f} ± {rows[-1]['val_std']:.4f}  test {rows[-1]['test_mmd']:.4f}"
        )

    flat = lambda x: x.flatten(1)
    Xtr, Xte = flat(data["train"]).double(), data["test"][:400]
    mu, cov = Xtr.mean(0), torch.cov(Xtr.T) if Xtr.shape[1] <= 1024 else torch.diag(Xtr.var(0))
    torch.manual_seed(args.seed)
    mvn = torch.distributions.MultivariateNormal(
        mu, cov + 1e-4 * torch.eye(len(mu), dtype=torch.double)
    )
    n = len(Xte)
    base = {
        "gaussian_fit": mmd2(mvn.sample((n,)).float().view(n, *Xte.shape[1:]), Xte),
        "training_images": mmd2(
            data["train"][torch.randperm(n_tr, generator=torch.Generator().manual_seed(0))[:n]], Xte
        ),
    }
    rows.sort(key=lambda r: r["val_mmd"])
    best = rows[0]
    beats = best["test_mmd"] + best["test_std"] < base["gaussian_fit"]
    wins = beats and args.seeds > 1  # the spread of one run is unknown, not 0 (BUG-289)
    with export.staged(args.out) as out:
        for i, r in enumerate(rows[: args.topk], 1):
            d = out / f"top{i}_dcgan"
            (d / "tests").mkdir(parents=True)
            shutil.copy(HERE / "zoo_model.py", d / "model.py")
            shutil.copy(HERE / "gan_data.py", d / "gan_data.py")
            shutil.copytree(HERE / "zoo", d / "zoo", ignore=shutil.ignore_patterns("__pycache__"))
            g, dd = make_pair(r["cfg"], c, size)
            torch.save(r["_state"], d / "generator.pt")
            cfg = {"plugin": "gan", "split_seed": args.seed, "arch": r["cfg"], "generator": g, "discriminator": dd, "data": {"x_key": args.x_key, "size": size, "channels": c},
                   "recipe": {"epochs": r["epochs"], "seed": r["seed"]}, "search_result": {k: r[k] for k in ("val_mmd", "val_std", "test_mmd", "test_std")}}  # fmt: skip
            (d / "config.yaml").write_text(jsonsafe.dumps(cfg, indent=2), encoding="utf-8")
            (d / "train.py").write_text(TRAIN_PY, encoding="utf-8")
            (d / "sample.py").write_text(SAMPLE_PY, encoding="utf-8")
            (d / "tests" / "test_model.py").write_text(
                "import json\nfrom pathlib import Path\n\nimport torch\n\nfrom model import build_model\n\n\ndef test_generator_shape():\n"
                "    cfg = json.load(open(Path(__file__).parent.parent / 'config.yaml'))\n    g = build_model(cfg['generator']).eval()\n"
                "    z = cfg['arch']['zdim']\n    assert g(torch.randn(2, z)).shape == (2, cfg['data']['channels'], cfg['data']['size'], cfg['data']['size'])\n", encoding="utf-8")  # fmt: skip
            (d / "tests" / "conftest.py").write_text(TESTS_CONFTEST, encoding="utf-8")
            manifest.seal(d)
        for r in rows:
            del r["_state"]
        board = {
            "task": "gan",
            "metric": "MMD^2 in pixel space (lower is better)",
            "top_k": rows,
            "baselines_test_mmd": base,
            "verdict": {
                "beats_gaussian_fit": bool(wins),
                "single_seed": args.seeds < 2,
                "indicative_win": bool(beats and not wins),
            },
        }
        (out / "leaderboard.json").write_text(jsonsafe.dumps(board, indent=2), encoding="utf-8")
        md = [
            "# Leaderboard (GAN, MMD^2 in pixel space, lower is better)\n",
            "| rank | config | params | val MMD^2 | test MMD^2 |",
            "|---|---|---|---|---|",
        ]
        md += [
            f"| {i} | {r['cfg']} | {r['params']:,} | {r['val_mmd']:.4f} ± {r['val_std']:.4f} | {r['test_mmd']:.4f} ± {r['test_std']:.4f} |"
            for i, r in enumerate(rows, 1)
        ]
        md += [
            "\n## Baselines (test MMD^2 against the same real images)\n",
            "| baseline | MMD^2 |",
            "|---|---|",
            *[f"| {k} | {v:.4f} |" for k, v in base.items()],
        ]
        md.append(
            "\nPixel-space MMD^2 only; no FID. 'training_images' is what memorising the training set would score."
        )
        if args.seeds < 2:
            md.append("\nOne training run per network: indicative, single seed. No win over the Gaussian fit is "
                      "declared; use --seeds 2 or more.")  # fmt: skip
        (out / "leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"[done] {time.time() - t0:.0f}s  -> {args.out}/leaderboard.md   beats gaussian_fit: {wins}"
    )
    return 0


def add_parser(sub) -> None:
    g = sub.add_parser(
        "gan", help="train and rank DCGAN-style generators on an image set (MMD^2 in pixel space)"
    )
    g.add_argument("--data", required=True, help=".npz with X (N, H, W[, C])")
    g.add_argument("--x-key", default=None, help="name of the image array in the .npz (default: X)")
    g.add_argument(
        "--candidates", type=positive_int, default=4, help="generator configurations to try"
    )
    g.add_argument("--epochs", type=positive_int, default=40, help="training epochs per candidate")
    g.add_argument(
        "--seeds", type=positive_int, default=2, help="training runs per finalist (seeds)"
    )
    g.add_argument("-b", "--budget", type=budget_arg, default="5m",
                   help="total time for all candidates: " + BUDGET_HELP)  # fmt: skip
    g.add_argument(
        "--budget-s", type=float, default=None, help=argparse.SUPPRESS
    )  # deprecated alias
    add_device_options(g)
    g.add_argument("--topk", type=positive_int, default=2, help="number of exported generators")
    g.add_argument("--seed", type=int, default=0, help="random seed (split, initialisation)")
    g.add_argument("--out", default="dlnet_out", help="output folder (leaderboard + packages)")
