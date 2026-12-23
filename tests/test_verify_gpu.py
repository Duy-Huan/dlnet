"""scripts/verify_gpu.py: the walk over plugins and families, on the CPU (CI has no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_gpu as v

from dlnet import core, search


@pytest.fixture(autouse=True)
def device_is_restored(monkeypatch):
    monkeypatch.setattr(core, "DEVICE", core.DEVICE)


def test_every_family_of_a_plugin_is_trained(capsys):
    assert (
        v.main(["--plugin", "tabular", "--per-family", "1", "--zoo", "2", "--device", "cpu"]) == 0
    )
    out = capsys.readouterr().out
    assert "FAIL" not in out and " mlp " in out and " zoo_" in out
    assert "tabular:multilabel" in out and "candidates trained on cpu" in out


def test_a_network_that_cannot_run_and_a_loss_that_is_not_finite_are_reported(monkeypatch, capsys):
    real, seen = search._new_trainer, []

    def trainer(cfg, *a):
        seen.append(cfg["family"])
        if len(seen) == 1:
            raise RuntimeError("required rank 4 tensor to use channels_last format\nmore")
        t = real(cfg, *a)
        if len(seen) == 2:
            monkeypatch.setattr(t, "fit", lambda n: setattr(t, "last_train_loss", float("nan")))
        return t

    monkeypatch.setattr(search, "_new_trainer", trainer)
    assert v.main(["--plugin", "timeseries", "--per-family", "1", "--device", "cpu"]) == 1
    out = capsys.readouterr().out
    assert "RuntimeError: required rank 4 tensor to use channels_last format" in out
    assert "the loss is not finite" in out and "more" not in out


def test_no_gpu_and_an_unknown_plugin_end_with_2(monkeypatch, capsys):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert v.main([]) == 2 and "no CUDA GPU" in capsys.readouterr().err
    assert v.main(["--device", "cpu", "--plugin", "nope"]) == 2
    assert "no such plugin: nope" in capsys.readouterr().err
