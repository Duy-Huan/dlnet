"""Classical reference for single-image super-resolution that knows the degradation: iterative
back-projection (Irani and Peleg, "Improving resolution by image registration", CVGIP: Graphical Models
and Image Processing 53(3), 1991, for one image).

    x_0     = bicubic upsampling of y
    x_(n+1) = x_n + p * up(y - A x_n)

A is the known degradation (blur and decimation, `hsi_sr_data.degrade`), y the low-resolution image and
the back-projection p * up is bicubic upsampling, a common choice. Interpolation does not use what is
known about the blur; this does, so it is the fairer opponent of a network that was trained on that
blur. With noise too many iterations amplify it, so the number is chosen on validation.

`BackProjection` is the same estimate as the image a network starts from (`dlnet design --sr-base`): the
network learns what is missing, the global residual of VDSR (Kim, Lee and Lee, CVPR 2016), which adds
its output to the bicubic interpolation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import torch
from torch import nn

from .hsi_sr_data import blocks, blur_kernel, degrade, filtered, inputs, upsample

STEPS = (
    0,
    1,
    2,
    3,
    5,
    8,
    12,
    20,
    30,
    50,
    100,
)  # numbers of iterations that validation chooses from


def back_project(lr: torch.Tensor, scale: int, low: Callable, steps: int) -> Iterator[torch.Tensor]:
    """x_0, x_1, ..., x_steps for low-resolution tiles (N, C, h, w); `low` is the operator A."""
    x = upsample(lr, scale, "bicubic")
    yield x
    for _ in range(steps):
        x = x + upsample(lr - low(x), scale, "bicubic")
        yield x


class BackProjection(nn.Module):
    """x_steps of `back_project` with the known degradation, as the image a network starts from (`steps` 0:
    bicubic interpolation). It learns nothing: no weights, nothing in the state_dict, no gradient, and
    float32 also under mixed precision, because small differences are added up many times.

    `kept`: (tiles, their images) made before; the trainer sets it for tiles that do not change."""

    is_start = True  # how the trainer finds it (core.Trainer)
    transient = True  # what the iterations compute is not held for a backward pass (zoo/cost.py)

    def __init__(self, scale, steps=0, degradation="bicubic", blur=None):
        super().__init__()
        self.scale, self.steps, self.degradation = scale, steps, degradation
        # the kernel belongs to the tile as it is: a mirrored tile has another one when it has a direction
        self.directed = degradation in ("aniso-gauss", "motion")
        kernel = (
            None if degradation == "bicubic" else blur_kernel(degradation, scale, **(blur or {}))
        )
        self.register_buffer("kernel", kernel, persistent=False)
        self.kept = None

    def low(self, x):
        if self.kernel is None:
            return degrade(x, self.scale)
        return filtered(x, self.scale, self.kernel)

    def image(self, x):
        for out in back_project(x.detach().float(), self.scale, self.low, self.steps):
            last = out
        return last

    def forward(self, x):
        if self.kept is not None and self.kept[0] is x:
            return self.kept[1]
        if x.device.type == "meta" or not torch.is_autocast_enabled(x.device.type):
            return self.image(x)
        with torch.autocast(x.device.type, enabled=False):
            return self.image(x)


@torch.no_grad()
def iterative_back_projection(
    data: dict, metrics: Callable, record: Callable | None = None
) -> dict:
    """A row of the reference table: `metrics(truth, estimate, scale)` of validation and test, with the
    number of iterations that is best on validation (0 is bicubic interpolation). The score rises with
    the iterations and falls once they fit the noise, so the search ends at the first number of `STEPS`
    that is not better. A region is restored in one piece. `record(part, estimate)` adds what the estimate did on every tile (`samples`)."""
    t0, scale, pre = time.time(), data["scale"], data["preprocess"]

    def low(x):
        return degrade(x, scale, pre["degradation"], pre["blur"])

    def run(part, steps):
        return back_project(inputs(data, part), scale, low, steps)

    best, n_best, chosen = None, 0, {}
    for n, x in enumerate(run("va", STEPS[-1])):
        if n in STEPS:
            found = blocks(data, "va", x)
            m = metrics(data["y_raw"]["va"], found, scale)
            if best is not None and m["score"] <= best["score"]:
                break
            best, n_best, chosen["va"] = m, n, found
    *_, x = run("te", n_best)
    chosen["te"] = blocks(data, "te", x)
    out = {"name": "iterative_back_projection", "iterations": n_best, "va": best,
           "te": metrics(data["y_raw"]["te"], chosen["te"], scale), "seconds": round(time.time() - t0, 2)}  # fmt: skip
    if record is not None:
        out["samples"] = {part: record(part, estimate) for part, estimate in chosen.items()}
        out["pred"] = chosen["te"]  # of the test part (dlnet/view.py)
    return out
