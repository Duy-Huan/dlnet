"""The audit record (THIRD_PARTY.md "Audit results", `scripts/verify_audit.py`) cannot drift or lie.

The table is generated from the numbers of a run (`qa/reports/2.12.0/lib-audit/verify_audit.json`)
and the rules of the script; the statuses the toolbox shows are read from it by
`dlnet/toolbox/crosscheck.py`. A row says `cross-checked` only with a number, and `read against the
paper` only with equation or section numbers: planted rows without them show the downgrade.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from dlnet.toolbox import crosscheck

TEXT = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")
RESULTS = ROOT / "qa" / "reports" / "2.12.0" / "lib-audit" / "verify_audit.json"


def _script():
    spec = importlib.util.spec_from_file_location("verify_audit", ROOT / "scripts/verify_audit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


audit = _script()
SUMMARY = json.loads(RESULTS.read_text(encoding="utf-8"))
BLOCK = TEXT.split(audit.BEGIN)[1].split(audit.END)[0].strip()


def test_the_table_in_third_party_is_the_one_the_script_writes_from_its_numbers():
    assert BLOCK == audit.table(SUMMARY)


def test_every_rule_has_a_result_a_recorded_repo_and_a_pinned_commit():
    assert set(SUMMARY) == set(audit.RULES)
    for op, (job, _pat, _orig, d, _what) in audit.RULES.items():
        assert d in audit.REPOS, op
        assert job in audit.JOBS or job in audit.EXTRAS, op
        assert re.fullmatch(r"[0-9a-f]{7}|\d+\.\d+\.\d+", audit.REPOS[d][1]), op


def test_a_cross_checked_op_passed_all_its_cases_and_has_a_number():
    for op, res in SUMMARY.items():
        assert res["passed"] and res["cases"] > 0 and res["max_diff"] is not None, op
        assert res["max_diff"] < 1e-4, (
            op
        )  # the scripts judge relative to the output; 1.5e-05 is the TCL case


def test_the_record_the_toolbox_reads_comes_from_the_table():
    rec = crosscheck.load()
    for op in audit.RULES:
        r = rec[op]
        assert r["status"] == "cross-checked", op
        assert (
            "largest difference" in r["evidence"]
            and audit.REPOS[audit.RULES[op][3]][1] in r["evidence"]
        )
    for op in audit.PAPER_ROWS:
        assert rec[op]["status"] == crosscheck.PAPER, op


def test_no_op_is_cross_checked_in_the_data_file_without_a_number():
    for op, r in crosscheck.load().items():
        if r["status"] == "cross-checked":
            assert crosscheck._NUMBER.search(r["evidence"]), (op, r["evidence"])


def test_a_legacy_comparison_without_a_number_is_listed_as_such_not_as_cross_checked():
    text = "## Verification\n\n| Block | Origin |\n|---|---|\n| `alpha` | timm |\n| `beta` | timm 1e-7 |\n"
    rec = crosscheck.parse(text, ["alpha", "beta"])
    assert rec["alpha"]["status"] == crosscheck.COMPARED
    assert "no largest difference" in rec["alpha"]["evidence"]


# ---------------------------------------------------------------- the parser's rules, planted

ROWS = """## Audit results (test)

| Op | Status | Original | Licence | Compared | Largest difference |
|---|---|---|---|---|---|
| `alpha` | cross-checked | repo `abc1234`, A | MIT | eval output | 1.2e-07 |
| `beta` | cross-checked | repo `abc1234`, B | MIT | eval output | - |
| `gamma` | read against the paper | paper | n/a | eq. 3-5 of the paper | - |
| `delta` | read against the paper | paper | n/a | the whole paper | - |
| `epsilon` | something else | paper | n/a | x | 1e-9 |
| `zeta` | cross-checked | short row |
"""


def test_a_row_is_cross_checked_only_with_a_number_and_read_only_with_equations():
    rec = crosscheck.parse(ROWS, ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])
    assert rec["alpha"]["status"] == "cross-checked" and "1.2e-07" in rec["alpha"]["evidence"]
    assert rec["beta"]["status"] == "not cross-checked" and "no number" in rec["beta"]["evidence"]
    assert rec["gamma"]["status"] == crosscheck.PAPER and "eq. 3-5" in rec["gamma"]["evidence"]
    assert (
        rec["delta"]["status"] == "not cross-checked" and "no equation" in rec["delta"]["evidence"]
    )
    assert rec["epsilon"]["status"] == "not cross-checked"
    assert rec["zeta"]["evidence"] == crosscheck.NONE_RECORDED  # a row too short is no evidence


def test_the_wrapper_section_gives_the_wraps_torch_status_to_the_ops_it_lists():
    text = "## Torch wrappers (test)\n\n| Op | Torch call |\n|---|---|\n| `alpha` | torch.exp |\n| `other` | x |\n|\n"
    rec = crosscheck.parse(text, ["alpha", "beta"])
    assert rec["alpha"]["status"] == crosscheck.WRAPS and "torch.exp" in rec["alpha"]["evidence"]
    assert rec["beta"]["evidence"] == crosscheck.NONE_RECORDED
    short = crosscheck.parse("## Torch wrappers\n\n| `alpha` |\n", ["alpha"])
    assert short["alpha"]["evidence"].startswith("wraps torch;")


def test_script_helpers_parse_cases_and_format_numbers():
    out = "x\nGFNet Block dim=16 6x6      max|diff| = 1.20e-07  OK\nbad  max|diff| = 3.00e-02  MISMATCH\n"
    assert audit.parse_cases(out) == [
        ("GFNet Block dim=16 6x6", 1.2e-07, True),
        ("bad", 0.03, False),
    ]
    assert audit.fmt(None) == "-" and audit.fmt(0.0) == "0" and audit.fmt(1.5e-6) == "1.5e-06"


def test_the_commit_check_names_a_clone_at_another_commit(tmp_path):
    bad = audit.check_commits(tmp_path)
    assert bad and all("!= pinned" in b for b in bad)
