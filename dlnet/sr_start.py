"""Which image a super-resolution network starts from (`dlnet design --sr-base`).

The network adds what it learned to an image made of its input: bicubic interpolation (the default), or
iterative back-projection with the known degradation of the data (`hsi_sr_ref.BackProjection`; Irani and
Peleg 1991). The number of iterations is the one that the classical reference chose on validation, once per
design. In the config of a network the choice is `base`: {"kind", "steps", "degradation", "blur"}, and no
such key for bicubic. The plugins `hsi_sr` and `image_restoration` share this file."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from .cli_util import CliError
from .service import ServiceError

BICUBIC, BACK, BOTH = CHOICES = ("bicubic", "back-projection", "both")
TAG = "-ibp"  # after the name of a network that starts from iterative back-projection
HELP = (
    "[hsi_sr, image_restoration --task super_resolution] the image a network starts from and adds its correction "
    "to: bicubic (interpolation), back-projection (iterative back-projection with the known blur; the number of "
    "iterations is chosen on validation) or both (the search draws one of them for every network and validation "
    "decides). Back-projection often helps without noise and can hurt with noise"
)


def refused(plugin: str, choice: str, why: str) -> CliError:
    return CliError(
        f"{plugin}: --sr-base {choice} {why}. Leave --sr-base out", error_id="E-OPTION-VALUE"
    )


def row(data: dict, make: Callable[[], dict]) -> dict:
    """The row of iterative back-projection in the reference table; `make` runs once per data set."""
    if "_back_projection" not in data:
        data["_back_projection"] = make()
    return dict(data["_back_projection"])


def base(data: dict, steps: int) -> dict[str, Any]:
    """The part `base` of a config: everything a package needs to make the image again."""
    pre = data["preprocess"]
    return {"kind": BACK, "steps": int(steps), "degradation": pre["degradation"], "blur": pre["blur"]}  # fmt: skip


def attach(data: dict, choice: str, steps: int, noisy: bool) -> list[str]:
    """Write the choice into the data of a design; returns what to print beyond the protocol. The line of
    the protocol is not part of the data recipe: networks with both starts are compared on one recipe."""
    data["conditions"] = list(data["protocol"])
    data["sr_base"] = {"choice": choice, "iterations": steps, "base": base(data, steps)}
    if not steps:
        data["protocol"].append(
            "Start of the networks: validation chose 0 iterations of back-projection, which is bicubic interpolation, "
            "so every network starts from bicubic interpolation."
        )
        return []
    who = "every network" if choice == BACK else "the networks with -ibp in their name"
    data["protocol"].append(
        f"Start of the networks: {who} add{'s' if choice == BACK else ''} a correction to {text(data['sr_base']['base'])}."
    )
    if choice == BOTH or not noisy:
        return []
    note = ("Back-projection amplifies the noise of the input, and every network here starts from it: --sr-base both "
            "lets validation decide between it and bicubic interpolation.")  # fmt: skip
    data.setdefault("warnings", []).append(note)
    return [note]


def draw(prof: dict, rng) -> dict | None:
    """The start of one network; None is bicubic. Without `--sr-base` no random number is used."""
    s = prof.get("sr_base")
    if not s or not s["iterations"] or (s["choice"] == BOTH and rng.integers(2) == 0):
        return None
    return dict(s["base"])


def with_start(cands: list[dict], prof: dict, seed: int) -> list[dict]:
    """`cands` with a start for the super-resolution networks that have none yet (`base` None: drawn)."""
    if not prof.get("sr_base"):
        return cands
    rng = np.random.default_rng([seed, 7])
    return [
        {**c, "base": draw(prof, rng)}
        if "base" not in c and str(c.get("head", "")).startswith("sr")
        else c
        for c in cands
    ]


# -------------------------------------------------------------------------------- benchmark


NO_SEARCH = (
    "sr_base both: a benchmark trains the networks it is given and does not search for a start. Take bicubic or "
    "back-projection; to see both, give one network two entries (in a suite: {family: edsr, base: back-projection})"
)


def enlarges(cfg: dict) -> bool:
    """Whether the package `cfg` makes a simulated low-resolution image larger (its degradation is known)."""
    dc = cfg.get("data") or {}
    return (
        cfg.get("plugin") in ("hsi_sr", "image_restoration")
        and dc.get("scale", 1) > 1
        and dc.get("task", "super_resolution") == "super_resolution"
    )


def of_benchmark(cfgs: list[dict], path, choice: str | None, hp: dict) -> dict | None:
    """The `base` that `dlnet benchmark --sr-base` gives every network: None leaves each as it is, {} is
    bicubic. The number of iterations is that of a package that has one, else it is chosen on the validation
    part of the data at `path`, as the reference does."""
    if choice is None:
        return None
    if choice == BOTH:
        raise ServiceError(NO_SEARCH, error_id="E-ARGS-INVALID")
    if not enlarges(cfgs[0]):
        raise ServiceError("--sr-base is for super-resolution networks with a simulated low-resolution input: these packages "
                           f"are of the plugin {cfgs[0].get('plugin')}. Leave --sr-base out", error_id="E-ARGS-INVALID")  # fmt: skip
    if choice == BICUBIC:
        return {}
    for cfg in cfgs:
        if found := (cfg.get("arch") or {}).get("base"):
            return dict(found)
    from . import hsi_sr_data, plugins, restoration_data

    cfg = cfgs[0]
    dc, seed = cfg["data"], cfg["split_seed"]
    if cfg["plugin"] == "hsi_sr":
        data = hsi_sr_data.from_config(str(path), hp.get("cube_key") or dc.get("cube_key"), dc, seed)  # fmt: skip
    else:
        data = restoration_data.from_config(str(path), {**dc, **hp}, dc, seed)
    return base(data, plugins.get_plugin(cfg["plugin"]).back_projection_steps(data))


def renamed(package: str, start: dict | None) -> str:
    """The name of a package whose start was set to `start` (None: left as it was)."""
    return package if start is None else package.removesuffix(TAG) + (TAG if start else "")


# ------------------------------------------------------------------------------------ words


def words(b: dict) -> str:
    n = b["steps"]
    return f"back-projection of the input ({n} iteration{'' if n == 1 else 's'})"


def text(b: dict) -> str:
    """The start in a sentence, with the kernel."""
    from .hsi_sr_data import kernel_text

    n = b["steps"]
    return (f"the iterative back-projection of the input (Irani and Peleg 1991; {n} iteration{'' if n == 1 else 's'}, "
            f"chosen on validation; degradation {b['degradation']}{kernel_text(b['blur'])})")  # fmt: skip


def name(cfg: dict) -> str:
    """The family of a network, with `-ibp` when it starts from back-projection."""
    return f"{cfg['family']}{TAG if cfg.get('base') else ''}"
