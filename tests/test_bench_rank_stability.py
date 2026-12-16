"""scripts/bench_rank_stability.py: does the rank of the candidates at the search's epochs predict
their rank after full training? The statistics and a tiny real run."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "bench_rs", ROOT / "scripts" / "bench_rank_stability.py"
)
rs = importlib.util.module_from_spec(spec)
sys.modules["bench_rs"] = rs
spec.loader.exec_module(rs)


def test_spearman_is_one_for_the_same_order_minus_one_for_the_reverse_and_none_for_a_constant():
    assert rs.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rs.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert rs.spearman([1, 1, 1], [1, 2, 3]) is None  # no ranking in a constant
    assert rs.spearman([1], [1]) is None


def test_ties_share_their_average_rank():
    assert rs.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)


def test_regret_is_what_picking_by_the_early_score_costs_on_the_final_score():
    early = [0.5, 0.9, 0.6]  # picks candidate 1
    final = [0.95, 0.80, 0.70]  # but candidate 0 is the best
    r = rs.regret(early, final)
    assert r["picked"] == 1 and r["best"] == 0 and r["regret"] == pytest.approx(0.15)
    assert rs.regret([0.1, 0.9], [0.2, 0.8])["regret"] == 0.0  # the same pick: no regret


def test_budget_table_shows_how_many_candidates_reach_each_rung():
    rows = rs.budget_table(n_cands=12, rungs=(4, 12, 30), budgets=(60, 480))
    small, large = rows
    assert small["budget"] == 60 and large["budget"] == 480
    assert small["reached"][-1] < large["reached"][-1]  # a bigger budget gets someone to rung 3
    assert small["reached"][0] < 12 <= large["reached"][0]  # at 60 even rung 1 is not complete


def test_a_tiny_run_writes_json_and_markdown(tmp_path):
    assert rs.main(["--quick", "--out-dir", str(tmp_path)]) == 0
    raw = json.loads((tmp_path / "rank-stability.json").read_text())
    (ds,) = raw["datasets"]
    assert ds["dataset"] == "wine" and ds["seeds"]
    s = ds["seeds"][0]
    assert s["n_candidates"] >= 3 and len(s["val_early"]) == s["n_candidates"]
    assert set(s["spearman"]) == {"val_search_vs_val_full", "val_search_vs_test_full"}
    assert s["regret"]["val"]["regret"] >= 0
    md = (tmp_path / "rank-stability.md").read_text()
    assert "Rank stability" in md and "Budget arithmetic" in md and "| wine |" in md
