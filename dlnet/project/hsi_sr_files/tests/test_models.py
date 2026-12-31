"""Every registered model, yours too: the output has the size of the target, and it can learn."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from __PKG__ import metrics
from __PKG__.lib import hsi_sr_data
from __PKG__.losses import LOSSES, build_loss
from __PKG__.models import REGISTRY, build_model


def make(name, scale=2, bands=5, **options):
    low = lambda x: hsi_sr_data.degrade(x, scale, "gauss")
    return build_model({"model": {"name": name, name: options}}, bands, scale, low)


@pytest.mark.parametrize("scale", [2, 3, 4])
@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_the_output_has_the_size_of_the_target(name, scale):
    out = make(name, scale)(torch.rand(2, 5, 8, 8))
    assert out.shape == (2, 5, 8 * scale, 8 * scale)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_a_model_with_weights_learns(name):
    model, x, y = make(name), torch.rand(2, 5, 8, 8), torch.rand(2, 5, 16, 16)
    weights = [p for p in model.parameters() if p.requires_grad]
    if weights:
        opt = torch.optim.Adam(weights, lr=1e-3)
        losses = []
        for _ in range(5):
            opt.zero_grad()
            loss = build_loss("l1")(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]


def test_the_network_starts_as_bicubic_interpolation():
    x = torch.rand(2, 5, 8, 8)
    assert torch.equal(make("small_edsr")(x), make("bicubic")(x))


def test_the_network_can_start_as_back_projection():
    y = torch.nn.functional.interpolate(torch.rand(3, 5, 8, 8), scale_factor=4, mode="bicubic")
    ref, net = make("back_projection"), make("small_edsr", base="back_projection")
    x = ref.low(y)
    for model in (ref, net):
        model.fit(x, lambda e: -float(((e - y) ** 2).mean()))
    assert int(net.start.steps) == int(ref.steps) > 0
    assert torch.equal(net(x), ref(x))
    assert torch.equal(net(x, net.start(x)), net(x))  # an image made before
    with pytest.raises(ValueError, match=r"base.*nope.*bicubic, back_projection"):
        make("small_edsr", base="nope")


def test_back_projection_chooses_its_steps_and_beats_bicubic_on_a_known_blur():
    y = torch.nn.functional.interpolate(torch.rand(3, 5, 8, 8), scale_factor=4, mode="bicubic")
    model = make("back_projection")
    x = model.low(y)
    model.fit(x, lambda e: -float(((e - y) ** 2).mean()))
    assert int(model.steps) > 0
    assert float(((model(x) - y) ** 2).mean()) < float(((make("bicubic")(x) - y) ** 2).mean())


def test_unknown_names_are_refused():
    with pytest.raises(ValueError, match="nope"):
        make("nope")
    with pytest.raises(ValueError, match="nope"):
        build_loss("nope")
    assert set(LOSSES) >= {"l1", "mse"}


def test_the_tile_scores_belong_to_the_score_over_all_tiles():
    rng = np.random.default_rng(0)
    truth = rng.random((3, 4, 16, 16), dtype=np.float32)
    estimate = (truth + rng.normal(0, 0.1, truth.shape)).astype("float32")
    tiles = metrics.per_tile(truth, estimate, 2, np.arange(3), np.zeros((3, 3), int))
    pooled = float((10 * np.log10(1 / tiles["se"].astype("float64").mean(0))).mean())
    assert pooled == pytest.approx(metrics.scores(truth, estimate, 2)["psnr"], abs=1e-4)
    assert tiles["psnr"].shape == tiles["sam"].shape == (3,)
