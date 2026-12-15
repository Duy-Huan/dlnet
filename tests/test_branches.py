"""One behavior test for each branch that the whole suite left half-covered (v2.9.0 item 1).

Each test names the module and the path it pins; the baseline list is in
qa/reports/2.5.0/branch-coverage-baseline.md. Plain behavior assertions, no mocks of the code under test.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")

from torch import nn

from dlnet import (
    clock,
    core,
    gan_data,
    latex,
    objectives,
    search,
    seeds,
    surrogate,
    tensor_lora,
    unfold,
)


# ----------------------------------------------------------------------------- core.py
def test_load_csv_without_a_warnings_list_still_prints_them(tmp_path, capsys):
    p = tmp_path / "d.csv"
    p.write_text("t,y\n" + "".join(f"{i},{i % 2}\n" for i in range(9)) + "x,1\n")  # one non-number
    core.load_csv(str(p), "y")  # warnings=None: the message is printed, nothing is appended
    assert "non-numeric" in capsys.readouterr().out


def test_few_distinct_text_values_do_not_warn_about_one_hot(tmp_path, capsys):
    p = tmp_path / "d.csv"
    p.write_text("color,y\n" + "".join(f"{'ab'[i % 2]},{i % 2}\n" for i in range(20)))
    _, _, cols = core.load_csv(str(p), "y")
    assert cols == ["color_a", "color_b"]
    assert "distinct text values" not in capsys.readouterr().out


def test_load_features_keeps_numeric_columns_as_they_are(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text("a,t\n1,2\n3,4\n")
    assert core.load_features(str(p), ["a", "t"]).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_a_class_with_one_member_cannot_be_split():
    y = np.array([0] * 9 + [1])
    tr, va = core._split_two(y, "classification", seed=0, w=0.75)
    assert 9 in va and 9 not in tr  # int(1 * 0.75) = 0 and a one-row group is left as it is


# ----------------------------------------------------------------------------- objectives.py
def test_crowding_with_a_constant_axis_adds_no_distance_on_it():
    pts = [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]
    d = objectives.crowding(pts, [0, 1, 2])
    assert d[0] == d[2] == float("inf") and d[1] == pytest.approx(
        1.0
    )  # only the first axis spreads


# ----------------------------------------------------------------------------- tensor_lora.py
def test_merging_a_lora_layer_without_bias_gives_a_linear_without_bias():
    layer = tensor_lora.TensorLoRALinear(nn.Linear(6, 4, bias=False), "lora", rank=2)
    merged = layer.merge()
    assert merged.bias is None
    x = torch.randn(3, 6)
    assert torch.allclose(merged(x), layer(x), atol=1e-5)


# ----------------------------------------------------------------------------- unfold.py
def test_tune_lambda_uses_the_grid_it_is_given():
    A = torch.eye(4)
    Y = torch.randn(5, 4)
    seen = []

    def solver(A_, Y_, lam, K):
        seen.append(lam)
        return Y_ * 0

    lam, _ = unfold.tune_lambda(solver, A, Y, Y, 3, grid=[0.5, 0.25])
    assert seen == [0.5, 0.25] and lam in (0.5, 0.25)


# ----------------------------------------------------------------------------- latex.py
def test_latex_rows_without_references_have_only_dlnet_rows():
    board = {"top_k": [{"name": "top1_mlp", "params": 10, "val_mean": 0.9, "test": {"score": 0.8}}]}
    r = latex.rows(board)
    assert [x["kind"] for x in r] == ["dlnet"] and r[0]["name"] == "mlp"


# ----------------------------------------------------------------------------- gan_data.py
def test_gan_data_adds_a_channel_to_3d_images_only(tmp_path):
    np.savez(tmp_path / "a.npz", X=np.random.rand(10, 4, 4, 1))  # already (N, H, W, C)
    out = gan_data.load(str(tmp_path / "a.npz"), None, 0)
    assert out["train"].shape[1:] == (1, 4, 4)


# ----------------------------------------------------------------------------- search.py
class _Trainer:
    def __init__(self, epochs_done=0, seconds=0.0, probe=None):
        self.epochs_done, self.seconds = epochs_done, seconds
        if probe is not None:
            self.probe_epoch_seconds = lambda: probe


def test_pace_ignores_a_candidate_that_trained_no_epoch():
    pace = search.Pace()
    pace.record(_Trainer(0, 0.0), {"flops": 10})
    assert pace.per_epoch == [] and pace.per_flop == []
    pace.record(_Trainer(2, 4.0), {"flops": 10})
    assert pace.per_epoch == [2.0] and pace.per_flop == [0.2]


def test_pace_probes_an_untrained_candidate_once(monkeypatch):
    monkeypatch.setattr(clock, "_mode", "time")
    tr = _Trainer(0, 0.0, probe=1.5)
    pace = search.Pace()
    assert pace.cost({}, 4, tr) == 6.0
    tr.probe_epoch_seconds = lambda: pytest.fail("probed twice")  # the first answer is kept
    assert pace.cost({}, 2, tr) == 3.0


# ----------------------------------------------------------------------------- surrogate.py
def test_meta_records_of_another_plugin_or_without_a_card_are_skipped():
    recs = [
        {"plugin": "other", "card": {"n": 1}, "candidates": [1, 2, 3]},
        {"plugin": "tabular", "card": None, "candidates": [1, 2, 3]},
        {"plugin": "tabular", "card": {"n": 1}, "candidates": [1, 2]},
    ]
    assert surrogate.datasets_from_records(recs, "tabular") == []


# ----------------------------------------------------------------------------- seeds.py
def test_select_without_prior_weight_has_no_anchor_and_still_fills_n():
    cands = [{"family": f"f{i}", "origin": "random", "params": 100} for i in range(5)]
    kept, _ = seeds.select(cands, {"n_train": 100}, n=3, weights=(0.0, 1.0, 0.0))
    assert len(kept) == 3 and len({c["family"] for c in kept}) == 3


def test_select_fills_by_rank_when_the_family_cap_leaves_room():
    cands = [{"family": "same", "origin": "random", "params": 100 + i} for i in range(5)]
    kept, _ = seeds.select(cands, {"n_train": 100}, n=4, max_per_family=1)
    assert len(kept) == 4 and len({id(c) for c in kept}) == 4
