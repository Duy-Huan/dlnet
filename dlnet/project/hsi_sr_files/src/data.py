"""The scenes of the project as (low-resolution tile, high-resolution tile) pairs.

The protocol (test and validation regions, scale, degradation, noise, invalid values) is the
committed file `splits/splits.json`; `lib/hsi_sr_data.py` makes the pairs from it. Training asks for
the parts `tr` and `va` only and never holds a pixel of the test region; `scripts/eval.py` alone asks
for `te`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .lib import hsi_sr_data

SYNTHETIC = "synthetic"  # the stand-in scene of a new project: its numbers are no result


@dataclass
class Scene:
    """One scene. `x[part]`: low-resolution tiles (n, bands, h, w); `y[part]`: their targets
    (n, bands, h * scale, w * scale), both divided by the largest training value. `whole[part]`: the
    validation or test region in one piece; methods restore it and are scored on its tiles, which so have
    their real neighbours."""

    name: str
    bands: int
    scale: int
    x: dict[str, torch.Tensor]
    y: dict[str, torch.Tensor]
    whole: dict[str, hsi_sr_data.Region]
    units: dict[str, np.ndarray]  # the independent unit of every tile (here: the tile itself)
    at: dict[str, np.ndarray]  # cube, row and column of every tile
    lo: float
    hi: float
    degradation: str
    blur: dict[str, float]
    protocol: list[str]  # the conditions in sentences, for the paper

    def low(self, image: torch.Tensor) -> torch.Tensor:
        """The known degradation without noise: what the sensor makes of a sharp image."""
        return hsi_sr_data.degrade(image, self.scale, self.degradation, self.blur)


def synthetic_scene(rows: int, cols: int, bands: int, seed: int) -> np.ndarray:
    """Fields with sharp borders, smooth spectra and a little texture (rows, cols, bands): a stand-in
    that lets a fresh project train end to end."""
    rng = np.random.RandomState(seed)
    axis = np.linspace(0.0, 1.0, bands)
    peaks, widths = rng.uniform(0, 1, (6, 3, 1)), rng.uniform(0.1, 0.4, (6, 3, 1))
    spectra = 0.2 + np.exp(-(((axis - peaks) / widths) ** 2)).mean(axis=1)
    fields = rng.uniform(0, 1, (rows * cols // 200 + 1, 2)) * [rows, cols]
    grid = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), -1)
    nearest = ((grid[:, :, None] - fields) ** 2).sum(-1).argmin(-1)
    texture = 1 + 0.05 * rng.normal(size=(rows, cols, 1))
    return (3000 * spectra[nearest % len(spectra)] * texture).astype("float32")


def read_protocol(root: Path | str, cfg: dict[str, Any]) -> dict[str, Any]:
    """The split file named by `data.splits` (committed; never edited by an experiment)."""
    path = Path(root) / cfg["data"]["splits"]
    return dict(json.loads(path.read_text(encoding="utf-8")))


def read_cube(root: Path | str, folder: str, name: str, spec: dict[str, Any]) -> np.ndarray:
    """The cube of one scene as (1, rows, cols, bands); invalid values are still in it."""
    if spec["file"] is None:
        return synthetic_scene(*spec["shape"], seed=0)[None]
    path = Path(root) / folder / spec["file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"scene {name}: {path} is not there. The data is not in git: put the file back "
            f"({folder}/README.md says where it is from; `python scripts/make_split.py --scene "
            "FILE` adds a new one)"
        )
    return hsi_sr_data.load(str(path), spec["cube_key"], nan_ok=True)


def pairs(cube: np.ndarray, protocol: dict[str, Any], regions: dict[str, Any]) -> dict[str, Any]:
    """`hsi_sr_data.build` with the settings of a split file (`regions`: test_region, val_region)."""
    return hsi_sr_data.build(
        cube, scale=protocol["scale"], patch=protocol["patch"], seed=protocol["seed"],
        degradation=protocol["degradation"], split="region", stride=protocol["stride"],
        place=protocol["place"], blur=protocol["blur"], noise_snr=protocol["noise_snr"],
        valid_max=protocol["valid_max"], keep_invalid=protocol["keep_invalid"], **regions,
    )  # fmt: skip


def load_scenes(root: Path | str, cfg: dict[str, Any], parts: tuple[str, ...]) -> dict[str, Scene]:
    """The scenes of the config with the tiles of `parts` (`tr`, `va`, `te`) and nothing else."""
    protocol = read_protocol(root, cfg)
    wanted = list(cfg["data"]["scenes"])
    if set(wanted) != set(protocol["scenes"]):
        raise ValueError(
            f"data.scenes is {wanted}, but {cfg['data']['splits']} has {list(protocol['scenes'])}: "
            "a mean over other scenes is another protocol. List the same scenes, or make another "
            "split file with scripts/make_split.py"
        )
    out = {}
    for name in wanted:
        spec = protocol["scenes"][name]
        cube = read_cube(root, cfg["data"]["dir"], name, spec)
        if list(cube.shape[1:]) != spec["shape"]:
            have, want = (" x ".join(map(str, s)) for s in (cube.shape[1:], spec["shape"]))
            raise ValueError(
                f"scene {name}: data/{spec['file']} is {have}, but the regions were made for "
                f"{want}. Put the old file back, or add the new one as another scene"
            )
        d = pairs(cube, protocol, {k: spec[k] for k in ("test_region", "val_region")})
        pre = d["preprocess"]
        out[name] = Scene(
            name=name, bands=d["out_dim"], scale=d["scale"],
            x={p: d["X" + p] for p in parts}, y={p: d["y" + p] for p in parts},
            whole={p: d["whole"][p] for p in parts if p != "tr"},
            units={p: d["units"][p] for p in parts if p != "tr"},
            at={p: d["tile_at"][p] for p in parts}, lo=pre["lo"], hi=pre["hi"],
            degradation=pre["degradation"], blur=pre["blur"], protocol=d["protocol"],
        )  # fmt: skip
    return out
