"""qa/compare.py: old Markdown reports and results.json, the noise rule, the exit code."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "qa"))

import compare as cmp

MATRIX = """# QA matrix run
| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| CLI-a | CLI | automated | PASS | 10s |
| CLI-b | CLI | automated | PASS | 100s |
| CLI-c | CLI | automated | PASS | 5s |
| CLI-d | CLI | automated | FAIL | boom |
| CLI-e | CLI | automated | PASS | 7s |
"""
STRESS = """| ID | Long | Result | Detail |
|---|---|---|---|
| S1 |  | PASS | 148s |
### S1: eight designs

- parameters: designs=8
- measured: rss_mb=200, errors=0, name=text
"""


def write(root, version, matrix=None, stress=None, results=None):
    d = root / version
    d.mkdir(parents=True)
    if matrix:
        (d / "matrix-2026-12-24-container.md").write_text(matrix)
    if stress:
        (d / "stress.md").write_text(stress)
    if results:
        (d / "results.json").write_text(json.dumps({"rows": results}))


def test_old_markdown_reports_are_read(tmp_path):
    write(tmp_path, "1.0.0", MATRIX, STRESS)
    rows = cmp.load("1.0.0", tmp_path)
    assert rows["CLI-a"] == {"state": "PASS", "seconds": 10.0, "metrics": {}}
    assert rows["CLI-d"]["state"] == "FAIL" and rows["CLI-d"]["seconds"] is None
    assert rows["S1"]["seconds"] == 148.0 and rows["S1"]["metrics"] == {
        "rss_mb": 200.0,
        "errors": 0.0,
    }


def test_the_real_report_of_2_12_0_is_read():
    rows = cmp.load("2.12.0")
    assert len(rows) > 400 and rows["S1"]["state"] == "PASS" and "CLI-design" in rows


def test_worse_gone_fixed_slower_memory_and_the_noise_rule(tmp_path):
    write(tmp_path, "1.0.0", MATRIX, STRESS)
    new_rows = [
        {"id": "CLI-a", "state": "PASS", "seconds": 12},  # 1.2x: noise
        {"id": "CLI-b", "state": "FAIL", "seconds": 1},  # worse
        {"id": "CLI-d", "state": "PASS", "seconds": 3},  # fixed
        {"id": "CLI-e", "state": "PASS", "seconds": 60},  # 8x and +53 s: slower
        {"id": "S1", "state": "PASS", "seconds": 150, "metrics": {"rss_mb": 400}},  # +200 MB, x2
        {"id": "CLI-new", "state": "PASS", "seconds": 1},
    ]  # CLI-c is gone
    write(tmp_path, "2.0.0", results=new_rows)
    d = cmp.compare(cmp.load("1.0.0", tmp_path), cmp.load("2.0.0", tmp_path))
    assert d["worse"] == [("CLI-b", "PASS", "FAIL")] and d["gone"] == [("CLI-c", "PASS")]
    assert d["fixed"] == [("CLI-d", "FAIL", "PASS")] and d["new"] == [("CLI-new", "PASS")]
    assert [r[0] for r in d["slower"]] == ["CLI-e"] and d["memory"] == [("S1 rss_mb", 200.0, 400)]
    small = cmp.compare({"x": {"state": "PASS", "seconds": 100, "metrics": {"rss_mb": 100}}},
                        {"x": {"state": "PASS", "seconds": 140, "metrics": {"rss_mb": 120}}})  # fmt: skip
    assert small["slower"] == [] and small["memory"] == []
    neg = cmp.compare({"S8": {"state": "PASS", "seconds": 1, "metrics": {"rss_growth_pct": -15.0}}},
                      {"S8": {"state": "PASS", "seconds": 1, "metrics": {"rss_growth_pct": -3.0}}})  # fmt: skip
    assert neg["memory"] == []  # a smaller shrink is not growth


def test_the_report_and_the_exit_code(tmp_path, capsys):
    write(tmp_path, "1.0.0", MATRIX, STRESS)
    write(
        tmp_path,
        "2.0.0",
        results=[
            {"id": r, "state": "PASS", "seconds": 1}
            for r in ("CLI-a", "CLI-b", "CLI-c", "CLI-d", "CLI-e", "S1")
        ],
    )
    assert cmp.main(["1.0.0", "2.0.0", "--reports", str(tmp_path)]) == 0
    text = capsys.readouterr().out
    assert "## Rows that worked and do not any more (0)" in text and "Noise rule" in text
    write(tmp_path, "3.0.0", results=[{"id": "CLI-a", "state": "SKIPPED", "seconds": 0}])
    out = tmp_path / "d.md"
    assert (
        cmp.main(["1.0.0", "3.0.0", "--reports", str(tmp_path), "--out", str(out)]) == 1
    )  # a PASS row is gone
    assert "CLI-a | PASS | SKIPPED" in out.read_text()
    assert cmp.main(["1.0.0", "9.9.9", "--reports", str(tmp_path)]) == 2
    (tmp_path / "empty").mkdir()
    assert cmp.main(["1.0.0", "empty", "--reports", str(tmp_path)]) == 2
    assert "no results.json" in capsys.readouterr().err
