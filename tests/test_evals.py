"""Agent evals (v2.9.0 item 5): every case of tests/evals/cases.py, offline, no tokens."""

from __future__ import annotations

import numpy as np
import pytest
from evals.cases import CASES, Ctx

pd = pytest.importorskip("pandas")
pytest.importorskip("torch")


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(120, 4)), columns=list("abcd"))
    df["y"] = (df["a"] > 0).astype(int)
    df.to_csv(tmp_path / "t.csv", index=False)
    return tmp_path / "t.csv"


@pytest.mark.parametrize("name", sorted(CASES))
def test_eval(name, tmp_path, table, fake_bins, monkeypatch):
    CASES[name](Ctx(tmp_path, table, fake_bins, monkeypatch))


def test_the_expected_evals_exist():
    assert {
        "an_advisor_never_edits_the_workspace",
        "the_test_fold_never_reaches_an_agent",
        "plan_mode_costs_no_tokens",
        "a_plain_message_never_starts_a_run",
        "an_agent_cannot_leave_the_workspace",
    } <= set(CASES)
    assert all(fn.__doc__ for fn in CASES.values())  # each eval says which rule it checks
