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
    src = (ROOT / "qa/matrix/support/reg_checks.py").read_text() + (
        ROOT / "qa/matrix/support/reg_data.py"
    ).read_text()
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


def test_at_least_five_checks_were_proved_red_on_a_release_and_green_on_another():
    proof = json.loads((ROOT / "qa" / "regression_proof.json").read_text())
    both = [b for b, v in proof.items() if "RED" in v.values() and "GREEN" in v.values()]
    assert len(both) >= 5, proof


# ------------------------------------------------------------------ the checks judge the bug, not the container


@pytest.fixture
def rc_mod(monkeypatch, tmp_path):
    monkeypatch.setenv("SCRATCH", str(tmp_path))
    monkeypatch.setenv("SUPPORT", str(ROOT / "qa" / "matrix" / "support"))
    import reg_checks

    monkeypatch.setattr(reg_checks, "project", lambda rep, w, env, name="proj": w / name)
    monkeypatch.setattr(reg_checks, "exp_start", lambda rep, p, env, text="idea": "E001")
    return reg_checks


def test_b033_reads_the_option_where_the_template_keeps_it(rc_mod, tmp_path, capsys):
    p = tmp_path / "reg033" / "proj"
    (p / "scripts").mkdir(parents=True)
    (p / "configs").mkdir()
    (p / "src" / "proj").mkdir(parents=True)
    (p / "scripts" / "train.py").write_text("from proj.cli import train_main\n")
    (p / "configs" / "base.yaml").write_text("seeds: [1, 2]\n")
    (p / "src" / "proj" / "cli.py").write_text('ap.add_argument("--seeds")\n')
    assert rc_mod.b033() == 0
    (p / "src" / "proj" / "cli.py").write_text("nothing\n")
    assert rc_mod.b033() == 1  # no --seeds anywhere: still the bug


def test_b047_a_missing_module_is_not_the_bug_but_the_int_error_is(rc_mod, monkeypatch, capsys):
    numpy_error = "ModuleNotFoundError: No module named 'numpy'\nTraceback (most recent call last)"
    monkeypatch.setattr(rc_mod, "has_torch", lambda: False)
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (1, numpy_error))
    assert rc_mod.b047() == 0
    assert "NOTE not checked" in capsys.readouterr().out
    monkeypatch.setattr(
        rc_mod.lib, "sh", lambda *a, **k: (2, "argument --seeds: invalid int value")
    )
    assert rc_mod.b047() == 1
    monkeypatch.setattr(rc_mod, "has_torch", lambda: True)  # the training can run: it must
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (1, numpy_error))
    assert rc_mod.b047() == 1
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (0, "E001 seed 1: ok"))
    assert rc_mod.b047() == 0


def test_b053_a_python_without_pytest_still_proves_the_command_exists(rc_mod, monkeypatch, capsys):
    partial = (
        "  1 tree   ok  clean\n  2 tests  FAILED  pytest is not installed in /usr/bin/python3\n"
        "  3 project_check ok  passes\n"
    )
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (1, partial))
    assert rc_mod.b053() == 0 and "NOTE not checked" in capsys.readouterr().out
    full = "1 tree ok\n2 tests ok\n3 project_check ok\n"
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (0, full))
    assert rc_mod.b053() == 0
    gone = "dlnet: error: argument cmd: invalid choice: 'check'"  # the command does not exist (red)
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (2, gone))
    assert rc_mod.b053() == 1
    broken = "2 tests FAILED  3 tests failed\n3 project_check FAILED\n"
    monkeypatch.setattr(rc_mod.lib, "sh", lambda *a, **k: (1, broken))
    assert rc_mod.b053() == 1


def test_the_bug_055_container_gets_the_rpm_installed_first():
    sc = {s["id"]: s for s in json.loads((ROOT / "qa/matrix/matrix.json").read_text())["scenarios"]}
    steps = sc["RB-BUG-055"]["steps"]
    assert steps.index('dnf install -y -q "$PKG_DIR"/*.rpm') < steps.index("reg_checks.py")
    assert "dnf" not in sc["RB-BUG-053"]["steps"]


def test_the_keyboard_drive_makes_its_data_file_after_the_empty_workspace_card_and_reloads():
    src = (ROOT / "qa/matrix/support/ui_drive.py").read_text()
    body = src[src.index("def run_keyboard") :]
    assert body.index("first_run_keyboard(d, rep)") < body.index("make_csv(data_csv)")
    assert "pg.reload(" in body[: body.index("the first Tab stop is the skip link")]
    main = src[src.index("def main") :]
    assert 'if mode == "mouse"' in main and main.index("make_csv") > main.index("data =")
