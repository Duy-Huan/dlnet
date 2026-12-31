"""Train and evaluate one experiment; `scripts/train.py` and `scripts/eval.py` call these.

One seed of one experiment is one folder `runs/<ID>/seed-<N>/`. With several scenes a network of its
own is trained on each (scenes differ in their bands), and the numbers of the log are the mean over
the scenes. `scores.json` and `<scene>/samples.npz` hold the numbers per scene and per tile.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .data import Scene, load_scenes
from .lib import mlflow_log, runinfo
from .losses import build_loss
from .metrics import NAMES, per_tile, save_samples, scores
from .models import build_model

REFERENCES = ("bicubic", "back_projection")  # models without training: the opponents
DIRECTED = ("aniso-gauss", "motion")  # blurs with a direction
BATCH = 64  # tiles at a time when nothing is learned


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _device(name: str) -> torch.device:
    """`auto` is the GPU when torch can use one, else the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, device: torch.device | str = "cpu") -> np.ndarray:
    """The estimates of all tiles, on the CPU."""
    model.eval()
    return torch.cat([model(b.to(device)).cpu() for b in x.split(BATCH)]).numpy()


@torch.no_grad()
def restore(
    model: nn.Module, scene: Scene, part: str, device: torch.device | str = "cpu"
) -> np.ndarray:
    """The estimates of the tiles of a region that is restored in one piece. A network that only takes its
    training tile gets overlapping windows, of which the inner part counts (`lib/hsi_sr_data.py`)."""
    model.eval()
    run = lambda windows: torch.cat(
        [model(b.to(device)).cpu() for b in windows.x.split(windows.batch)]
    )
    return scene.whole[part].restore(run)[0].numpy()


def _score(scene: Scene, part: str, estimate: np.ndarray) -> dict[str, float]:
    return scores(scene.y[part].numpy(), estimate, scene.scale)


def _choose(model: nn.Module, scene: Scene) -> None:
    """A method that has something to choose on the validation region has a `fit`."""
    if hasattr(model, "fit"):
        region = scene.whole["va"]
        model.fit(region.images, lambda e: _score(scene, "va", region.cut(e).numpy())["psnr"])


def references(scene: Scene, parts: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Bicubic interpolation and back-projection on `parts` (`va` is always needed): `{name:
    {scores, estimates}}`."""
    out: dict[str, dict[str, Any]] = {}
    for name in REFERENCES:
        model = build_model({"model": {"name": name}}, scene.bands, scene.scale, scene.low)
        _choose(model, scene)
        found = {part: restore(model, scene, part) for part in parts}
        out[name] = {
            "scores": {part: _score(scene, part, e) for part, e in found.items()},
            "estimates": found,
        }
        if isinstance(getattr(model, "steps", None), torch.Tensor):
            out[name]["iterations"] = int(model.steps)
    return out


def _flip(gen: torch.Generator, *batch: torch.Tensor) -> list[torch.Tensor]:
    """The same flips and transpose for a batch of tiles and its targets (as EDSR trains)."""
    flips, turn = (
        torch.randint(0, 2, (2,), generator=gen).tolist(),
        torch.rand(1, generator=gen) < 0.5,
    )
    axes = [axis for axis, on in zip((-2, -1), flips, strict=True) if on]
    out = [t.flip(axes) for t in batch]
    return [t.transpose(-1, -2) for t in out] if turn else out


class Trainer:
    """The network of one scene. Its first weights and the order of its patches do not
    depend on the other scenes."""

    def __init__(self, scene: Scene, cfg: dict[str, Any], device: torch.device) -> None:
        t = cfg["train"]
        self.scene, self.device, self.batch = scene, device, int(t["batch_size"])
        _seed(cfg["seed"])  # directly before the network is built: it sets the first weights
        self.model = build_model(cfg, scene.bands, scene.scale, scene.low)
        _choose(self.model, scene)
        self.model.to(device)
        self.gen = torch.Generator().manual_seed(cfg["seed"])
        self.loss_fn = build_loss(t["loss"])
        # flipping a pair is wrong when the blur itself has a direction
        self.augment = bool(t.get("augment", True)) and scene.degradation not in DIRECTED
        weights = [p for p in self.model.parameters() if p.requires_grad]
        self.epochs = int(t["epochs"]) if weights else 0
        # an image that takes many blur steps is made once per tile, not in every epoch
        self.starts = None
        if self.epochs and getattr(self.model, "slow_start", False):
            self.starts = torch.from_numpy(predict(self.model.start, scene.x["tr"], device))  # type: ignore[arg-type]
        if self.epochs:
            self.opt = torch.optim.Adam(weights, lr=float(t["lr"]))
            steps = self.epochs * len(torch.arange(len(scene.x["tr"])).split(self.batch))
            self.plan = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, steps)

    def epoch(self) -> float:
        """One pass over the training patches; the mean loss."""
        x, y = self.scene.x["tr"], self.scene.y["tr"]
        self.model.train()
        total = torch.zeros((), device=self.device)
        for rows in torch.randperm(len(x), generator=self.gen).split(self.batch):
            tiles = [x, y] if self.starts is None else [x, y, self.starts]
            tiles = [t[rows].to(self.device) for t in tiles]
            if self.augment:
                tiles = _flip(self.gen, *tiles)
            a, b, *start = tiles
            self.opt.zero_grad()
            loss = self.loss_fn(self.model(a, *start), b)
            loss.backward()
            self.opt.step()
            self.plan.step()
            total += loss.detach() * len(rows)
        return float(total) / len(x)

    def estimate(self, part: str) -> np.ndarray:
        return restore(self.model, self.scene, part, self.device)


def _mean(rows: list[dict[str, float]], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{k}": statistics.fmean(r[k] for r in rows) for k in NAMES}


def _tiles(scene: Scene, part: str, estimate: np.ndarray) -> dict[str, Any]:
    truth = scene.y[part].numpy()
    return per_tile(truth, estimate, scene.scale, scene.units[part], scene.at[part])


def _save_scores(
    run_dir: Path, scenes: dict[str, Scene], found: dict[str, dict[str, np.ndarray]],
    refs: dict[str, dict[str, Any]],
) -> list[dict[str, dict[str, float]]]:  # fmt: skip
    """`scores.json` and, per scene, `samples.npz` (the model) and `<reference>.npz`; returns the
    scores of the model per scene."""
    out: dict[str, Any] = {}
    for name, scene in scenes.items():
        folder = run_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        save_samples(
            folder / "samples.npz", {p: _tiles(scene, p, e) for p, e in found[name].items()}
        )
        for ref, r in refs[name].items():
            save_samples(folder / f"{ref}.npz",
                         {p: _tiles(scene, p, e) for p, e in r["estimates"].items()})  # fmt: skip
        out[name] = {
            "model": {p: _score(scene, p, e) for p, e in found[name].items()},
            "references": {k: {x: v for x, v in r.items() if x != "estimates"}
                           for k, r in refs[name].items()},
            "protocol": scene.protocol,
        }  # fmt: skip
    (run_dir / "scores.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return [v["model"] for v in out.values()]


def train(
    root: Path | str,
    exp_id: str,
    *,
    seed: int | None = None,
    device: str | None = None,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Train `exp_id` with one seed (default: the first of `seeds`) and score the validation region
    after every epoch. The model of the last epoch counts: no epoch is picked by its score. Writes
    `runs/<ID>/seed-<N>/` and the log row (the mean over the seeds)."""
    root = Path(root)
    runinfo.check_code(root)
    cfg = runinfo.load_config(root, exp_id)
    cfg["seed"] = runinfo.seeds_of(cfg)[0] if seed is None else seed
    state = runinfo.git_state(root)
    if state["dirty"] and not allow_dirty:
        raise RuntimeError(
            "the working tree has uncommitted changes (or this is not a git repository): "
            "commit first, or pass --allow-dirty for a scratch run that the log marks +dirty"
        )
    dev = _device(device or cfg["train"].get("device", "auto"))
    scenes = load_scenes(root, cfg, ("tr", "va"))
    refs = {name: references(scene, ("va",)) for name, scene in scenes.items()}
    for name in scenes:
        told = ", ".join(f"{k} {r['scores']['va']['psnr']:.2f} dB" for k, r in refs[name].items())
        print(f"{name}: validation PSNR to beat: {told}", flush=True)
    trainers = [Trainer(scene, cfg, dev) for scene in scenes.values()]
    run_dir = runinfo.run_dir(root, exp_id, cfg["seed"])
    run_dir.mkdir(parents=True, exist_ok=True)
    runinfo.write_config(run_dir, cfg)
    runinfo.explog.update_row(root / runinfo.LOG, exp_id, status="running")
    began = time.perf_counter()
    metrics: dict[str, float] = {}
    # with MLFLOW_TRACKING_URI set the same rows go to that server; without it `track` does nothing
    with (
        mlflow_log.project_run(run_dir, **runinfo.mlflow_run(root, cfg, state)) as track,
        open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as log,
    ):
        for epoch in range(1, max(1, *(t.epochs for t in trainers)) + 1):
            row: dict[str, float] = {"epoch": epoch}
            if trainers[0].epochs:
                row["train_loss"] = statistics.fmean([t.epoch() for t in trainers])
            metrics = _mean([_score(t.scene, "va", t.estimate("va")) for t in trainers], "val")
            row.update(metrics)
            log.write(json.dumps(row) + "\n")
            log.flush()
            track.row(row)
    weights = {
        t.scene.name: {k: v.cpu() for k, v in t.model.state_dict().items()} for t in trainers
    }
    torch.save(weights, run_dir / "model.pt")
    track.model()  # uploads the weights only with DLNET_MLFLOW_MODEL=1
    _save_scores(run_dir, scenes, {t.scene.name: {"va": t.estimate("va")} for t in trainers}, refs)
    return runinfo.finish_run(
        root, exp_id, cfg=cfg, state=state, metrics=metrics, folder=run_dir, mlflow=track.url,
        env={"device": dev.type, "threads": torch.get_num_threads(), "torch": torch.__version__,
             "cuda": torch.version.cuda, "seconds": round(time.perf_counter() - began, 3)},
    )  # fmt: skip


def _example(scene: Scene, estimate: np.ndarray, refs: dict[str, Any], folder: Path) -> None:
    """`example.npz`: the test tile whose bicubic PSNR is the median, for the figures of the paper.
    The rule is fixed, so no tile is chosen because it looks good."""
    truth, bicubic = scene.y["te"].numpy(), refs["bicubic"]["estimates"]["te"]
    order = np.argsort([scores(t[None], b[None], scene.scale)["psnr"]
                        for t, b in zip(truth, bicubic, strict=True)], kind="stable")  # fmt: skip
    i = int(order[len(order) // 2])
    np.savez_compressed(
        folder / "example.npz", input=scene.x["te"][i].numpy(), truth=truth[i], model=estimate[i],
        at=scene.at["te"][i], **{k: r["estimates"]["te"][i] for k, r in refs.items()},
    )  # fmt: skip


def evaluate(
    root: Path | str, exp_id: str, *, seed: int | None = None, device: str | None = None
) -> dict[str, Any]:
    """Score the model of one seed, bicubic interpolation and back-projection on the test region
    (look at it once, at the end)."""
    root = Path(root)
    runinfo.check_code(root)
    cfg = runinfo.load_config(root, exp_id)
    cfg["seed"] = runinfo.seeds_of(cfg)[0] if seed is None else seed
    run_dir = runinfo.run_dir(root, exp_id, cfg["seed"])
    ckpt = run_dir / "model.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"{exp_id} has no trained model for seed {cfg['seed']}: run scripts/train.py {exp_id}"
        )
    trained = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    now = (runinfo.split_digest(root, cfg), runinfo.manifest.digest(root))
    if now != (trained["split_sha256"], trained["data"]):
        raise RuntimeError(
            f"{exp_id} seed {cfg['seed']} was trained with another split file or other data: its test "
            f"region may have been training data. Run scripts/train.py {exp_id} again"
        )
    dev = _device(device or cfg["train"].get("device", "auto"))
    weights = torch.load(ckpt, map_location=dev, weights_only=True)
    scenes = load_scenes(root, cfg, ("va", "te"))
    refs, found = {}, {}
    for name, scene in scenes.items():
        model = build_model(cfg, scene.bands, scene.scale, scene.low).to(dev)
        model.load_state_dict(weights[name])
        found[name] = {part: restore(model, scene, part, dev) for part in ("va", "te")}
        refs[name] = references(scene, ("va", "te"))
    result = _save_scores(run_dir, scenes, found, refs)
    for name, scene in scenes.items():
        _example(scene, found[name]["te"], refs[name], run_dir / name)
    metrics = _mean([r["te"] for r in result], "test")
    mlflow_log.add_scores(run_dir, metrics)
    return runinfo.add_metrics(root, exp_id, metrics, folder=run_dir)
