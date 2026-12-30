"""Classical reference for single-image super-resolution that knows the degradation: iterative
back-projection (Irani and Peleg, "Improving resolution by image registration", CVGIP: Graphical Models
and Image Processing 53(3), 1991, for one image).

    x_0     = bicubic upsampling of y
    x_(n+1) = x_n + p * up(y - A x_n)

A is the known degradation (blur and decimation, `hsi_sr_data.degrade`), y the low-resolution image and
the back-projection p * up is bicubic upsampling, a common choice. Interpolation does not use what is
known about the blur; this does, so it is the fairer opponent of a network that was trained on that
blur. With noise too many iterations amplify it, so the number is chosen on validation.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator

import torch

from . import hsi_sr_data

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
    x = hsi_sr_data.upsample(lr, scale, "bicubic")
    yield x
    for _ in range(steps):
        x = x + hsi_sr_data.upsample(lr - low(x), scale, "bicubic")
        yield x


@torch.no_grad()
def iterative_back_projection(
    data: dict, metrics: Callable, record: Callable | None = None
) -> dict:
    """A row of the reference table: `metrics(truth, estimate, scale)` of validation and test, with the
    number of iterations that is best on validation (0 is bicubic interpolation). The score rises with
    the iterations and falls once they fit the noise, so the search ends at the first number of `STEPS`
    that is not better. `record(part, estimate)` adds what the estimate did on every tile (`samples`)."""
    t0, scale, pre = time.time(), data["scale"], data["preprocess"]

    def low(x):
        return hsi_sr_data.degrade(x, scale, pre["degradation"], pre["blur"])

    def run(part, steps):
        return back_project(data["X" + part], scale, low, steps)

    best, n_best, chosen = None, 0, {}
    for n, x in enumerate(run("va", STEPS[-1])):
        if n in STEPS:
            m = metrics(data["y_raw"]["va"], x.numpy(), scale)
            if best is not None and m["score"] <= best["score"]:
                break
            best, n_best, chosen["va"] = m, n, x.numpy()
    *_, x = run("te", n_best)
    chosen["te"] = x.numpy()
    out = {"name": "iterative_back_projection", "iterations": n_best, "va": best,
           "te": metrics(data["y_raw"]["te"], chosen["te"], scale), "seconds": round(time.time() - t0, 2)}  # fmt: skip
    if record is not None:
        out["samples"] = {part: record(part, estimate) for part, estimate in chosen.items()}
    return out
