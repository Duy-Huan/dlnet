"""scripts/verify_gpu_repeat.py: the comparison of repeated trainings, on the CPU (CI has no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import verify_gpu_repeat as v


@pytest.fixture(autouse=True)
def threads_are_restored():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_one_cpu_thread_repeats_bit_for_bit(capsys):
    assert v.main(["--op", "linear", "conv", "--device", "cpu"]) == 0
    assert "pairs on cpu: 0 differ" in capsys.readouterr().out


def _runs(monkeypatch, *runs):
    left = list(runs)
    monkeypatch.setattr(v, "train", lambda *_: left.pop(0))


def test_weights_and_scores_that_differ_are_told_apart(monkeypatch):
    a, b, nan = (
        torch.tensor([1.0, 2.0]),
        torch.tensor([1.0, 2.0000002]),
        torch.tensor([float("nan")]),
    )
    _runs(monkeypatch, *[([a, nan], [a, a, a])] * 3)
    assert v.check_pair("x", "vec", "cpu") == ""
    _runs(monkeypatch, ([a], [a, a, a]), ([a], [a, a, a]), ([b], [b, b, b]))
    assert v.check_pair("x", "vec", "cpu") == "train"
    _runs(monkeypatch, *[([a], [a, a, b])] * 3)
    assert v.check_pair("x", "vec", "cpu") == "score"


def test_only_a_gpu_may_train_differently_and_no_device_may_score_differently(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for found, on_gpu, on_cpu in (("", 0, 0), ("train", 0, 1), ("train, score", 1, 1)):
        monkeypatch.setattr(v, "check_pair", lambda *_, found=found: found)
        assert v.main(["--op", "linear"]) == on_gpu
        assert v.main(["--op", "linear", "--device", "cpu"]) == on_cpu
    assert "linear                   vec    train, score" in capsys.readouterr().out


def test_no_gpu_and_an_unknown_op_are_said(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert v.main([]) == 1
    assert "no CUDA GPU here" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        v.main(["--op", "nothing", "--device", "cpu"])
    assert "no op of the zoo is called nothing" in capsys.readouterr().err
