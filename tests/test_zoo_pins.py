"""Pins the compiled structure of every preset: parameter count and state_dict keys and shapes.

A refactor of the zoo must not change what a given spec compiles to. Regenerate the golden file
only for a deliberate model change: `python -c "import json, tests.test_zoo_pins as t; print(json.dumps(t._all_pins(), indent=0, sort_keys=True))" > tests/data/zoo_preset_pins.json`.
"""

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from dlnet import zoo  # noqa: E402
from dlnet.zoo import presets  # noqa: E402

GOLDEN = Path(__file__).parent / "data" / "zoo_preset_pins.json"
INPUTS = [
    ("vec", (16,), "cls"), ("vec", (300,), "cls"), ("seq", (16, 32), "cls"), ("ser", (3, 64), "cls"),
    ("map", (1, 28, 28), "cls"), ("map", (3, 32, 32), "cls"), ("map", (30, 9, 9), "cls"),
    ("map", (3, 32, 32), "dense"), ("vol", (2, 8, 8, 8), "cls"),
]  # fmt: skip


def _structure(model: torch.nn.Module) -> dict:
    sd = model.state_dict()
    layout = ";".join(f"{k}:{tuple(v.shape)}" for k, v in sd.items())
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "layout": hashlib.sha1(layout.encode()).hexdigest()[:16],
    }


def _all_pins() -> dict:
    pins = {}
    for kind, dims, head in INPUTS:
        for name, spec in presets.presets(kind, dims, head, 16).items():
            cfg = {"spec": spec, "input": {"kind": kind, "dims": dims}, "head": head, "out_dim": 4}
            torch.manual_seed(0)
            pins[f"{kind}{list(dims)}/{head}/{name}"] = _structure(zoo.build_model(cfg))
    return pins


def test_presets_compile_to_the_pinned_parameter_counts_and_state_dict_layout():
    golden = json.loads(GOLDEN.read_text())
    assert _all_pins() == golden
