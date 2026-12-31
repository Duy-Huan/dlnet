"""The protocol: the test region stays away from training, whatever the scene is."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from __PKG__ import data, split
from __PKG__.lib import runinfo

ROOT = Path(__file__).resolve().parent.parent
PROTOCOL = {"seed": 0, "scale": 2, "patch": 16, "stride": None, "degradation": "gauss", "blur": None,
            "noise_snr": 30.0, "valid_max": None, "keep_invalid": False, "place": 0}  # fmt: skip


def boxes(cube):
    return data.pairs(cube, PROTOCOL, {})["info"]["regions"]


def test_the_test_region_changes_nothing_in_training():
    cube = data.synthetic_scene(96, 48, 4, seed=0)[None]
    r, c, h, w = boxes(cube)["test"]
    other = cube.copy()
    other[:, r : r + h, c : c + w] *= 3
    a, b = (data.pairs(x, PROTOCOL, {}) for x in (cube, other))
    for key in ("Xtr", "ytr", "Xva", "yva"):
        assert torch.equal(a[key], b[key]), key
    assert not torch.equal(a["yte"], b["yte"])


def test_regions_do_not_touch():
    found = boxes(data.synthetic_scene(96, 48, 4, seed=0)[None])
    (r1, _, h1, _), (r2, _, h2, _) = sorted(found.values())
    assert r1 + h1 < r2 and h1 > 0 and h2 > 0


def test_the_config_and_the_split_file_name_the_same_scenes():
    cfg = runinfo.load_config(ROOT, "E001")
    protocol = data.read_protocol(ROOT, cfg)
    assert list(protocol["scenes"]) == list(cfg["data"]["scenes"])
    for spec in protocol["scenes"].values():
        assert len(spec["test_region"]) == len(spec["val_region"]) == 4


def test_a_refused_split_writes_nothing(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "splits").mkdir()
    (tmp_path / "configs" / "base.yaml").write_text(
        "data:\n  dir: data\n  scenes: [synthetic]\n  splits: splits/splits.json\n",
        encoding="utf-8",
    )
    scenes = {"synthetic": {"file": None, "cube_key": None, "shape": [1, 1, 1]}}
    path = tmp_path / "splits" / "splits.json"
    path.write_text(json.dumps({"kind": "hsi_sr", **PROTOCOL, "scenes": scenes}), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        split.main(["--root", str(tmp_path), "--test-region", "0,0,1,1"])
    assert "--patch" in capsys.readouterr().err and path.read_text(encoding="utf-8") == before
    np.save(tmp_path / "new.npy", data.synthetic_scene(96, 48, 4, seed=1))
    assert split.main(["--root", str(tmp_path), "--scene", str(tmp_path / "new.npy")]) == 0
    assert "scenes: [new]" in (tmp_path / "configs" / "base.yaml").read_text(encoding="utf-8")
    assert (tmp_path / "data" / "new.npy").is_file()
