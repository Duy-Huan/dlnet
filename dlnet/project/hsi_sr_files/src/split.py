"""`scripts/make_split.py`: add a scene, or change the protocol, and write the split file.

The regions, scale, degradation and noise are decided here once, before any training, and committed.
Every run records the hash of the file, and `dlnet exp validate` refuses to compare runs of two files.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from .data import SYNTHETIC, pairs, read_cube
from .lib import hsi_sr_data, manifest

BLUR = ("sigma", "size", "sigma2", "angle")


def _settings(old: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    """The protocol with the given changes. What follows from the scale or the kernel (tile, stride,
    blur) goes back to its default when that changes and it is not given too."""
    new = dict(old)
    blur = {k: changes.pop(f"blur_{k}", None) for k in BLUR}
    if (scale := changes.pop("scale", None)) is not None:
        if scale < 2:
            raise ValueError(f"--scale must be at least 2, got {scale}")
        if scale != old["scale"]:
            new.update(scale=scale, stride=None, blur=None)
            new["patch"] = max(4, math.ceil(32 / scale)) * scale
    kernel = changes.pop("degrade", None)
    if kernel is not None and kernel != old["degradation"]:
        new.update(degradation=kernel, blur=None)
    if (patch := changes.pop("patch", None)) is not None and patch != new["patch"]:
        new.update(patch=patch, stride=None)
    if given := {k: v for k, v in blur.items() if v is not None}:
        new["blur"] = {**(new["blur"] or {}), **given}
    for key, value in changes.items():
        if value is not None:
            new[key] = None if value == "none" else value
    return new


def _place(base: Path, source: Path) -> tuple[Path, bool]:
    """Where the scene lies under `data/`, and whether it still has to be copied there."""
    if base in source.resolve().parents:
        return source.resolve(), False
    target = base / source.name
    if target.exists():
        if manifest.sha256_file(target) != manifest.sha256_file(source):
            raise ValueError(f"{target} exists and is another file: rename yours first")
        return target, False
    return target, True


def _new_scene(source: Path, target: Path, base: Path, cube_key: str | None):  # type: ignore[no-untyped-def]
    """The cube of a new scene and its entry in the split file."""
    cube = hsi_sr_data.load(str(source), cube_key, nan_ok=True)
    if len(cube) != 1:
        raise ValueError(
            f"{source} holds {len(cube)} cubes: save each (rows, cols, bands) in a file"
        )
    entry = {"file": target.relative_to(base).as_posix(), "cube_key": cube_key,
             "shape": list(cube.shape[1:])}  # fmt: skip
    return cube, entry


def _fix_regions(cube, spec: dict[str, Any], protocol: dict[str, Any]) -> list[str]:  # type: ignore[no-untyped-def]
    """Write the regions into `spec`: yours stay (`own`), the others are the default strips. The tiles
    are made once, so that every problem of the scene shows here and not in a training."""
    own = {f"{k}_region": spec[f"{k}_region"] for k in spec.get("own", [])}
    data = pairs(cube, protocol, own)
    info = data["info"]
    spec.update({f"{k}_region": info["regions"][k] for k in ("test", "val")})
    protocol.update(stride=info["stride"], blur=info["blur"] or None)
    count = f"Tiles: {info['n_train']} training, {info['n_val']} validation, {info['n_test']} test."
    return [*data["protocol"], count]


def _in_our_words(error: ValueError) -> str:
    """A refusal of `lib/hsi_sr_data.py` with the option names of `scripts/make_split.py`."""
    text = str(error).split(", or the random split")[0]
    return text.replace("--region-place", "--place").replace("--sr-", "--")


def _list_scenes(root: Path, names: list[str]) -> str:
    """Write `data.scenes` into configs/base.yaml; what was done, as a sentence."""
    path, entry = root / "configs" / "base.yaml", f"scenes: [{', '.join(names)}]"
    text = path.read_text(encoding="utf-8")
    new, count = re.subn(r"(?m)^([ \t]+)scenes:[ \t]*\[[^\]]*\]", rf"\g<1>{entry}", text)
    if count != 1:
        return f"write `{entry}` under `data:` in configs/base.yaml: its line was not found"
    path.write_text(new, encoding="utf-8")
    return f"configs/base.yaml lists {entry}"


def make_split(
    root: Path | str, *, scene: Path | str | None = None, cube_key: str | None = None,
    name: str | None = None, out: str | None = None, test_region: Any = None,
    val_region: Any = None, **changes: Any,
) -> list[str]:  # fmt: skip
    """Change the split file named in configs/base.yaml, or write another one (`out`); returns what
    was done, a sentence per line. When anything is refused, nothing is written."""
    root = Path(root).resolve()
    data = yaml.safe_load((root / "configs" / "base.yaml").read_text(encoding="utf-8"))["data"]
    base, main = root / data["dir"], data["splits"]
    old = json.loads((root / main).read_text(encoding="utf-8"))
    new, cubes, copy = _settings(old, changes), {}, None
    scenes = {k: dict(v) for k, v in old["scenes"].items()}
    lines: list[str] = []
    try:
        if scene is not None:
            source = Path(scene).expanduser()
            if not source.is_file():
                raise ValueError(f"there is no file {source}")
            target, missing = _place(base, source)
            name = re.sub(r"[^a-z0-9]+", "_", (name or source.stem).lower()).strip("_") or "scene"
            if list(scenes) == [SYNTHETIC]:  # the first real scene replaces the stand-in
                scenes = {}
            cubes[name], scenes[name] = _new_scene(source, target, base, cube_key)
            copy = (source, target) if missing else None
        given = {"test": hsi_sr_data.parse_region(test_region),
                 "val": hsi_sr_data.parse_region(val_region)}  # fmt: skip
        if own := [k for k, box in given.items() if box is not None]:
            if name is None and len(scenes) > 1:
                raise ValueError(f"say whose region it is: --name {' or '.join(scenes)}")
            name = name or next(iter(scenes))
            if name not in scenes:
                raise ValueError(f"no scene {name}: there are {', '.join(scenes)}")
            scenes[name].update({f"{k}_region": given[k] for k in own})
            scenes[name]["own"] = sorted({*scenes[name].get("own", []), *own})
        for key, spec in scenes.items():
            if spec["file"] is None:  # the stand-in grows with the tile
                spec["shape"] = [6 * new["patch"], 3 * new["patch"], 16]
            cube = cubes.get(key)
            cube = read_cube(root, data["dir"], key, spec) if cube is None else cube
            lines += [f"{key}: {text}" for text in _fix_regions(cube, spec, new)]
    except ValueError as exc:
        raise ValueError(_in_our_words(exc)) from None
    if copy:
        base.mkdir(exist_ok=True)
        shutil.copy2(*copy)
        size = copy[1].stat().st_size / 1e6
        lines.insert(0, f"copied {copy[0]} to {copy[1]} ({size:.1f} MB; it stays out of git)")
    if scene is not None:
        lines.insert(
            1, f"{len(manifest.write(root))} data file(s) with their sha256 in {manifest.MANIFEST}"
        )
    new["scenes"] = scenes
    (root / (out or main)).write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
    lines.append(f"wrote {out or main}")
    if list(scenes) != data["scenes"]:
        lines.append(_list_scenes(root, list(scenes)))
    if out and out != main:
        lines.append(f"use it in an experiment with `data: {{splits: {out}}}` in its config")
    return lines


def _or_none(text: str) -> Any:
    return "none" if text == "none" else float(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="make_split.py",
        description="Add a scene or change the protocol of the project. Everything that is not "
        "given stays as it is. Commit the result, then train every experiment again.",
    )
    ap.add_argument("--root", default=".", help="project folder (default: .)")
    ap.add_argument(
        "--scene", help="a cube (rows, cols, bands) as .mat, .npz or .npy; copied into data/"
    )
    ap.add_argument("--cube-key", help="name of the array in the file (when it holds several)")
    ap.add_argument("--name", help="short name of the scene (default: the file name)")
    ap.add_argument("--out", help="write another file, for example splits/place-1.json")
    ap.add_argument("--scale", type=int, help="upsampling factor")
    ap.add_argument(
        "--patch", type=int, help="side of a high-resolution tile, a multiple of the scale"
    )
    ap.add_argument(
        "--stride", type=int, help="distance of the training patches (default: half a tile)"
    )
    ap.add_argument(
        "--degrade", choices=hsi_sr_data.DEGRADATIONS, help="how the input is made small"
    )
    ap.add_argument(
        "--blur-sigma", type=float, help="width of the blur in pixels (default: scale / 2)"
    )
    ap.add_argument("--blur-size", type=int, help="side of the kernel window")
    ap.add_argument(
        "--blur-sigma2", type=float, help="aniso-gauss: width across the main direction"
    )
    ap.add_argument("--blur-angle", type=float, help="aniso-gauss: main direction in degrees")
    ap.add_argument(
        "--noise-snr", type=_or_none, metavar="DB|none", help="noise on the input, in dB"
    )
    ap.add_argument("--valid-max", type=_or_none, metavar="VALUE|none",
                    help="values above this one are no measurements")  # fmt: skip
    ap.add_argument("--keep-invalid", action=argparse.BooleanOptionalAction, default=None,
                    help="take every number of the file as a measurement")  # fmt: skip
    ap.add_argument("--place", type=int, choices=range(hsi_sr_data.PLACES),
                    help="where the default regions lie: 0 or 1 (swapped) at the ends of the longer "
                    "side, 2 or 3 of the shorter side")  # fmt: skip
    ap.add_argument("--test-region", metavar="ROW,COL,HEIGHT,WIDTH", help="your own test region")
    ap.add_argument(
        "--val-region", metavar="ROW,COL,HEIGHT,WIDTH", help="your own validation region"
    )
    options = vars(ap.parse_args(argv))
    try:
        lines = make_split(options.pop("root"), **options)
    except (ValueError, FileNotFoundError) as exc:
        ap.exit(2, f"make_split.py: {exc}\n")
    print(
        *lines, "commit splits/, data/manifest.json and configs/base.yaml before training", sep="\n"
    )
    return 0
