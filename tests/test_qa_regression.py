"""qa/regression_gen.py, qa/regression_spec.py, qa/regression_prove.py and the RB-BUG rows."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "qa"), str(ROOT / "qa" / "matrix" / "support")]

import regression_gen as rg
import regression_prove as rp
import regression_spec as spec


def test_every_bug_has_a_check_or_a_reason_and_the_list_is_current():
    assert rg.problems() == []
    assert (ROOT / "qa" / "regression.md").read_text(encoding="utf-8") == rg.render()
    assert len(rg.all_ids()) >= 56


def test_a_bug_without_an_entry_a_bad_row_and_a_short_reason_are_found():
    s = dict(spec.SPEC)
    del s["BUG-049"]
    assert any(p.startswith("BUG-049: no check") for p in rg.problems(s))
    s = {**spec.SPEC, "BUG-001": ("rows", ["NO-SUCH-ROW"]), "BUG-003": ("reason", "n/a"),
         "BUG-004": ("rows", ["pw:failure=nonsense"]), "BUG-002": ("rows", ["file:qa/none.md"]),
         "BUG-005": ("new", "RB-BUG-999"), "BUG-006": ("odd", "x"), "BUG-999": ("reason", "x" * 40)}  # fmt: skip
    got = "\n".join(rg.problems(s))
    for part in ("unknown row NO-SUCH-ROW", "too short", "no pairwise row", "qa/none.md does not exist",
                 "RB-BUG-999 is not a scenario", "unknown kind odd", "BUG-999: in the spec"):  # fmt: skip
        assert part in got, part


def test_the_new_checks_are_scenarios_with_a_script_and_a_proof_slot():
    sc = {s["id"]: s for s in json.loads((ROOT / "qa/matrix/matrix.json").read_text())["scenarios"]}
    new = {b: v for b, (k, v) in spec.SPEC.items() if k == "new"}
    assert len(new) >= 10 and "BUG-057" in new
    src = (ROOT / "qa/matrix/support/reg_checks.py").read_text()
    for bug, sid in new.items():
        n = bug.removeprefix("BUG-")
        assert sc[sid]["group"] == "RB" and f'reg_checks.py" {n}' in sc[sid]["steps"]
        assert f"def b{n}()" in src and f'"{n}": b{n}' in src
    assert sc["RB-BUG-055"]["isolated"] is True  # a container whose PID 1 collects no orphans


def test_the_proof_merges_into_a_json_and_names_red_and_green():
    p = rp.merge(
        {}, "2.12.0", [{"id": "RB-BUG-049", "state": "FAIL"}, {"id": "J12", "state": "PASS"}]
    )
    p = rp.merge(
        p,
        "2.15.0",
        [{"id": "RB-BUG-049", "state": "PASS"}, {"id": "RB-BUG-051", "state": "SKIPPED"}],
    )
    assert p == {"BUG-049": {"2.12.0": "RED", "2.15.0": "GREEN"}, "BUG-051": {"2.15.0": "skipped"}}


@pytest.mark.xfail(
    strict=True,
    reason="milestone 2b: qa/regression_proof.json is written by qa/regression_prove.py on the release rpms; remove this mark with it",
)
def test_at_least_five_checks_were_proved_red_on_a_release_and_green_on_another():
    proof = json.loads((ROOT / "qa" / "regression_proof.json").read_text())
    both = [b for b, v in proof.items() if "RED" in v.values() and "GREEN" in v.values()]
    assert len(both) >= 5, proof
