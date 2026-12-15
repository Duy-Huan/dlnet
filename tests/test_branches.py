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

from dlnet import core, gan_data, latex, objectives, tensor_lora, unfold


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
