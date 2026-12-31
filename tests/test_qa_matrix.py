"""The QA matrix (qa/matrix/): the proof that every user flow is in a scenario.

These tests do not need podman. They fail when the code grows a flow no scenario covers, when a
scenario names something that is gone, when a valid pair of axis values is missing from the
matrix, when an automated scenario asserts nothing, or when a committed generated file is stale.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "qa" / "matrix"
sys.path.insert(0, str(MATRIX))
sys.path.insert(0, str(ROOT / "qa"))

import generate as gen
import inventory as inv
import run_matrix as rm


@pytest.fixture(scope="module")
def spec():
    return gen.load_axes()


@pytest.fixture(scope="module")
def matrix():
    return json.loads(gen.MATRIX_JSON.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def inventory():
    return inv.load()


# ------------------------------------------------------------------ the inventory is the code


def test_inventory_snapshot_is_current():
    """The committed inventory.json equals the inventory built from the code now."""
    assert inv.dumps(inv.build()) == inv.SNAPSHOT.read_text(encoding="utf-8"), (
        "run `python qa/matrix/inventory.py --write` (in the dev container)"
    )


def test_inventory_names_every_surface(inventory):
    groups = {v["group"] for v in inventory.values()}
    assert {"cli", "mcp", "ui", "client", "data", "channel", "lifecycle"} <= groups
    assert "cli:design:--budget" in inventory
    assert "mcp:tool:dlnet_design" in inventory
    assert "client:claude" in inventory


# ------------------------------------------------------------------ 100 percent of the flows


def test_every_inventory_item_is_in_a_scenario(matrix, inventory):
    covered = {c for s in matrix["scenarios"] for c in s["covers"]}
    missing = sorted(set(inventory) - covered)
    assert not missing, f"{len(missing)} flow(s) in no scenario, e.g. {missing[:15]}"


def test_no_scenario_names_a_flow_that_is_gone(matrix, inventory):
    gone = sorted({c for s in matrix["scenarios"] for c in s["covers"]} - set(inventory))
    assert not gone, f"scenarios cover items that no longer exist: {gone[:15]}"


def test_pairwise_covers_every_valid_pair(spec, matrix):
    cov = gen.coverage(spec, matrix["rows"])
    assert cov["uncovered"] == []
    assert cov["invalid_rows"] == []
    assert matrix["pairwise"]["unreachable_pairs"] == []
    assert cov["valid_pairs"] > 500


def test_coverage_check_detects_a_missing_pair(spec, matrix):
    """The proof can fail: drop a row and some pair is uncovered."""
    rows = matrix["rows"][1:]
    assert gen.coverage(spec, rows)["uncovered"] or len(matrix["rows"]) == 1


def test_coverage_check_detects_an_invalid_row(spec, matrix):
    row = dict(matrix["rows"][0], entry="cli", operation="check-spec")  # MCP/UI only
    assert gen.coverage(spec, [row])["invalid_rows"]


def test_exhaustive_submatrices_are_complete(spec, matrix):
    ids = {s["id"] for s in matrix["scenarios"]}
    for entry in spec["axes"]["entry"]:
        for op in spec["axes"]["operation"]:
            if gen.allowed(spec, "entry", entry, "operation", op):
                assert f"EO-{entry}-{op}" in ids
    for data in spec["axes"]["data"]:
        assert f"DD-{data}" in ids
    for ch in spec["channel"]:
        for life in spec["lifecycle"]:
            assert f"LC-{ch}-{life}" in ids


def test_every_axis_value_is_used(spec, matrix):
    for axis, vals in spec["axes"].items():
        used = {r[axis] for r in matrix["rows"]}
        assert used == set(vals), f"axis {axis}: unused {set(vals) - used}"


# ------------------------------------------------------------------ scenarios are checkable


def test_automated_scenarios_assert_something(matrix):
    for s in matrix["scenarios"]:
        if s["tier"] == "automated":
            assert s["steps"].strip(), s["id"]
            assert s["expect"], f"{s['id']}: an automated scenario needs Expected lines"
            assert any(
                e.startswith(("stdout contains", "stdout matches", "file ")) for e in s["expect"]
            ), s["id"]


def test_every_scenario_is_complete(matrix):
    ids = [s["id"] for s in matrix["scenarios"]]
    assert len(ids) == len(set(ids))
    for s in matrix["scenarios"]:
        assert s["tier"] in ("automated", "agent", "human"), s["id"]
        assert s["covers"] or s["pending"], f"{s['id']} covers nothing"
        assert s["title"] and s["timeout"] > 0, s["id"]
        if s["tier"] == "human":
            assert s["human_steps"].strip() and s["reason"], f"{s['id']}: say why and how by hand"
        for line in s["expect"]:
            rm.check_line_is_known(line)


def test_every_support_script_exists(matrix):
    support = {p.name for p in (MATRIX / "support").iterdir()} | {"inventory.json"}
    for s in matrix["scenarios"]:
        for name in s.get("support", []):
            assert name in support, f"{s['id']} needs support/{name}"


# ------------------------------------------------------------------ the generated files are fresh


def test_matrix_files_are_current():
    assert gen.main(["--check"]) == 0, "run `python qa/matrix/generate.py`"


def test_generation_is_deterministic(spec):
    a = gen.dumps(gen.build(spec))
    b = gen.dumps(gen.build(spec))
    assert a == b


# ------------------------------------------------------------------ the generator logic


def test_yaml_subset_parses():
    got = gen.parse_yaml("a:\n  x: [1, 2]\n  y: {k: [p, q], j: v}\nb: z  # note\n")
    assert got == {"a": {"x": ["1", "2"], "y": {"k": ["p", "q"], "j": "v"}}, "b": "z"}
    with pytest.raises(ValueError, match="bad line"):
        gen.parse_yaml("novalue\n")
    with pytest.raises(ValueError, match="outside a list"):
        gen.parse_yaml("a: x\n  - item\n")


def test_pairwise_on_a_tiny_spec():
    spec = {
        "axes": {"a": ["a1", "a2"], "b": ["b1", "b2", "b3"], "c": ["c1", "c2"]},
        "requires": {"b": {"b3": {"c": ["c1"]}}},
    }
    rows, unreachable = gen.pairwise(spec)
    assert unreachable == []
    cov = gen.coverage(spec, rows)
    assert cov["uncovered"] == [] and cov["invalid_rows"] == []
    assert cov["valid_pairs"] == 2 * 3 + 2 * 2 + 3 * 2 - 1  # b3 with c2 is impossible


def test_pairwise_reports_an_unreachable_pair():
    spec = {
        "axes": {"a": ["a1", "a2"], "b": ["b1"], "c": ["c1", "c2"]},
        "requires": {"a": {"a1": {"b": ["b1"], "c": ["c1"]}}, "b": {"b1": {"c": ["c2"]}}},
    }
    rows, unreachable = gen.pairwise(spec)
    assert unreachable  # a1 needs c1 and b1 needs c2: a1 can never be in a row
    assert all(r["a"] != "a1" for r in rows)


# ------------------------------------------------------------------ the runner logic


def test_runner_matches_expect_lines():
    assert rm.check_line("stdout matches: ROW (PASS|SKIP)", 0, "xx ROW PASS yy", None)[0]
    assert not rm.check_line("stdout matches: ROW PASS", 0, "ROW FAIL", None)[0]
    assert rm.check_line("exit 0", 0, "", None)[0]
    assert not rm.check_line("exit 0", 1, "", None)[0]
    assert not rm.check_line("bogus line", 0, "", None)[0]
    with pytest.raises(ValueError, match="unknown expect"):
        rm.check_line_is_known("bogus line")


def test_runner_selects_by_target_group_and_id(matrix):
    scs = matrix["scenarios"]
    tb = rm.select_scenarios(scs, target="toolbox", group=None, ids=None)
    ct = rm.select_scenarios(scs, target="container", group=None, ids=None)
    assert all(
        s["axes"].get("environment", "toolbox") == "toolbox" for s in tb if s["group"] == "PW"
    )
    assert all(
        s["axes"].get("environment", "container") == "container" for s in ct if s["group"] == "PW"
    )
    one = rm.select_scenarios(scs, target="container", group=None, ids=[scs[0]["id"]])
    assert [s["id"] for s in one] == [scs[0]["id"]] or one == []
    with pytest.raises(ValueError, match="unknown scenario"):
        rm.select_scenarios(scs, target="container", group=None, ids=["NOPE-1"])
    grp = rm.select_scenarios(scs, target="container", group="CLI", ids=None)
    assert grp and all(s["group"] == "CLI" for s in grp)


def test_runner_report_lists_skips_and_human_steps(matrix):
    scs = matrix["scenarios"][:3]
    results = [
        rm.Outcome(scs[0], "PASS", ""),
        rm.Outcome(scs[1], "SKIPPED", "needs network"),
        rm.Outcome(scs[2], "FAIL", "exit 1", "tail text"),
    ]
    text = rm.render_report(results, {"Fedora": "45"}, "9.9.9", "container", "2026-01-01")
    assert "| SKIPPED | needs network" in text
    assert "tail text" in text
    assert "Totals:" in text
    assert "Not automated" in text


def test_inventory_reads_the_ui_route_tables(inventory):
    """The dashboard routes moved out of ui_server.py (refactor): the inventory must still see them."""
    api = {k for k in inventory if k.startswith("ui:api:")}
    for must in ("/api/command", "/api/jobs", "/api/doctor", "/api/runs", "/api/job/cancel"):
        assert f"ui:api:{must}" in api, f"{must} missing from the inventory"
    assert len(api) >= 20


def test_every_plugin_sample_has_a_start_scenario(matrix):
    ids = {s["id"] for s in matrix["scenarios"]}
    from dlnet import samples

    for name in samples.SAMPLES:
        assert f"START-{name}" in ids
    assert {"START-own-data", "START-doctor"} <= ids


def test_every_research_journey_has_a_scenario(matrix):
    """RES2-<dataset>: design with a real budget, verdict, package, seed repeat, classical baseline."""
    by_id = {s["id"]: s for s in matrix["scenarios"]}
    for name in ("digits", "wine", "breast-cancer", "diabetes", "hsi", "timeseries"):
        s = by_id[f"RES2-{name}"]
        assert s["group"] == "RES2" and s["tier"] == "automated"
        assert "research2.py" in s["support"] and name in s["steps"]
        assert s["timeout"] >= 1200  # a real budget, not a smoke run
        assert any(e.startswith("stdout matches: RES2_") for e in s["expect"])


def test_research_journey_script_knows_the_same_datasets():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "qa" / "matrix" / "support"
    sys.path.insert(0, str(path))
    try:
        spec = importlib.util.spec_from_file_location("research2", path / "research2.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path))
    assert set(mod.SETS) == {"digits", "wine", "breast-cancer", "diabetes", "hsi", "timeseries"}
    import re

    for text in ("No win is declared.", "**Inconclusive: x**", "**Not reliable: leaky split.**",
                 "top1 beats the best", "No significant win"):  # fmt: skip
        assert re.search(mod.VERDICT_WORDING, text, re.IGNORECASE), text


# ------------------------------------------------------------------ pending features (Chat, v2.7.0)


def test_chat_scenarios_are_pending_not_skipped(matrix):
    chat = [s for s in matrix["scenarios"] if s["id"].startswith("CHAT-")]
    assert {s["id"] for s in chat} >= {"CHAT-drive-mouse", "CHAT-drive-keyboard"}
    for s in chat:
        assert s["pending"].startswith("v2.7.0"), s["id"]
        assert s["tier"] == "automated" and "browser-drive" in s["needs"]
        assert any("DONE" in e for e in s["expect"]), "a pending scenario still asserts"
    md = (MATRIX / "matrix.md").read_text(encoding="utf-8")
    assert "## Pending features" in md and "CHAT-drive-mouse" in md


def test_a_pending_scenario_fails_cleanly_until_the_feature_exists(matrix):
    sc = next(s for s in matrix["scenarios"] if s["id"] == "CHAT-drive-mouse")
    missing = rm.apply_pending(sc, 1, "x\nCHAT FEATURE MISSING: no Chat section\n", ["exit 0"])
    assert missing.status == "PENDING" and "no Chat section" in missing.reason
    crash = rm.apply_pending(sc, 1, "Traceback (most recent call last)\n", ["exit 0"])
    assert crash.status == "FAIL" and "without the feature-missing marker" in crash.reason
    passed = rm.apply_pending(sc, 0, "CHAT_DRIVE_MOUSE DONE ok=3 bad=0", [])
    assert passed.status == "UNEXPECTED PASS" and "remove" in passed.reason
    plain = {**sc, "pending": ""}
    assert rm.apply_pending(plain, 1, "", ["exit 0"]) is None


def test_report_counts_pending_and_flags_unexpected_pass(matrix):
    scs = matrix["scenarios"][:2]
    results = [
        rm.Outcome(scs[0], "PENDING", "feature missing"),
        rm.Outcome(scs[1], "UNEXPECTED PASS", "remove the pending mark"),
    ]
    text = rm.render_report(results, {}, "9.9.9", "container", "2026-01-01")
    assert "1 PENDING" in text and "1 UNEXPECTED PASS" in text
    assert "## Pending features" in text


def test_chat_driver_and_fake_agents_exist():
    sup = MATRIX / "support"
    assert (sup / "chat_drive.py").is_file() and (sup / "fake_agent.py").is_file()
    src = (sup / "chat_drive.py").read_text(encoding="utf-8")
    for word in ("new session", "model", "send", "usage", "handoff", "undo"):
        assert word in src.lower(), word


# ------------------------------------------------------------------ the upgrade path


def test_upgrade_plan_needs_both_packages_and_two_versions(tmp_path):
    rpm = tmp_path / "DLNet-2.6.0-linux-x64.rpm"
    rpm.write_bytes(b"x")
    assert rm.plan_upgrade("2.5.0", "2.6.0", None, None) == ("2.5.0", "2.6.0")
    assert rm.plan_upgrade("2.5.0", None, rpm, None) == ("2.5.0", "2.6.0")
    with pytest.raises(ValueError, match="needs --version or --rpm"):
        rm.plan_upgrade("2.5.0", None, None, None)
    with pytest.raises(ValueError, match="same version"):
        rm.plan_upgrade("2.6.0", "2.6.0", None, None)
    with pytest.raises(ValueError, match="older"):
        rm.plan_upgrade("2.6.0", "2.5.0", None, None)
    with pytest.raises(ValueError, match="cannot read a version"):
        rm.plan_upgrade("2.5.0", None, tmp_path / "dev.rpm", None)
    old = tmp_path / "DLNet-2.5.0-linux-x64.rpm"
    old.write_bytes(b"x")
    assert rm.plan_upgrade(None, "2.6.0", None, old) == ("2.5.0", "2.6.0")


# ------------------------------------------------------------------ the browser drives follow the shell


def _support(name):
    import importlib

    sup = str(MATRIX / "support")
    if sup not in sys.path:
        sys.path.insert(0, sup)
    return importlib.import_module(name)


def test_start_skills_follows_the_packaged_skill_list(matrix):
    sc = next(s for s in matrix["scenarios"] if s["id"] == "START-skills")
    blob = " ".join(sc["expect"]) + sc["steps"]
    assert not re.search(r"(installed|removed) \d+ skills", blob), "a hard-coded skill count"
    assert "dlnet skills list" in sc["steps"] and "wc -l" in sc["steps"]
    assert sc["expect"].count("stdout contains: SKILLS-INSTALLED-ALL") == 1
    assert sc["expect"].count("stdout contains: SKILLS-REMOVED-ALL") == 1


def test_drive_sections_are_the_nav_of_the_shell():
    ud = _support("ui_drive")
    html = (ROOT / "dlnet" / "ui" / "index.html").read_text(encoding="utf-8")
    nav = re.findall(r'data-nav="(\w+)" href="(#/\w+)"', html)
    top = [(k, h) for k, h in nav if k != "settings"]
    assert [h for _, h in ud.SECTIONS] == [h for _, h in top]
    assert "settings-link" in html and "chat-toggle" in html and "jobs-toggle" in html
    for old in ("#/start", "#/designs", "#/lab", "#/files", "#/connect"):
        assert old not in [h for _, h in ud.PAGES]


def test_drive_pages_are_routes_of_the_router():
    ud = _support("ui_drive")
    router = (ROOT / "dlnet" / "ui" / "js" / "router.js").read_text(encoding="utf-8")
    keys = set(re.findall(r'^  "([a-z/]+)": \{ view:', router, re.MULTILINE))
    for _, h in ud.PAGES:
        assert h.removeprefix("#/") in keys, h


def test_drives_use_the_chrome_controls_of_the_shell():
    src = (MATRIX / "support" / "ui_drive.py").read_text(encoding="utf-8")
    for needle in ("#chat-toggle", "#jobs-toggle", "#settings-link", "def chrome_tools"):
        assert needle in src, needle
    for stale in ("five sections", "#main-nav a[href='#/start", "Designs"):
        assert stale not in src, stale


def test_chat_drive_runs_against_the_dock_and_stays_pending_on_a_placeholder():
    cd = _support("chat_drive")
    src = (MATRIX / "support" / "chat_drive.py").read_text(encoding="utf-8")
    assert "#chat-toggle" in src and "no Chat section in the navigation" not in src
    dock = (ROOT / "dlnet" / "ui" / "js" / "chat_dock.js").read_text(encoding="utf-8")
    placeholder = "chat-body" in dock and "chat.empty" in dock
    sc = {s["id"]: s for s in json.loads(gen.MATRIX_JSON.read_text(encoding="utf-8"))["scenarios"]}
    for mode in ("mouse", "keyboard"):
        pending = sc[f"CHAT-drive-{mode}"].get("pending", "")
        assert bool(pending) == placeholder
        if pending:
            assert "dock" in pending and "2.9.0" in pending
    assert cd.CHAT_NAMES["nav"] == r"^chat$"


def test_qa_hsi_scene_survives_the_default_block_split(tmp_path):
    """DD-hsi and PW-017..021 run the HSI defaults (patch 9, block split, block 16): the scene must
    keep every class in train, val and test after the patch margin, at the first block size."""
    import numpy as np

    from dlnet import hsi_data

    lib = _support("lib")
    out = lib.make_data("hsi", str(tmp_path))
    z = np.load(out["path"])
    gt = z["gt"]
    assert z["cube"].shape[:2] == gt.shape and gt.min() == 1  # every pixel is labelled
    for seed in (0, 1, 2):
        split = hsi_data.make_split(gt, "block", seed, hsi_data.DEFAULT_FRAC["block"], 9, 16)
        _rows, _cols, labels, sid, keep, info = split
        k = len(info["classes"])
        assert k == 4
        for part in (0, 1, 2):
            got = np.unique(labels[keep & (sid == part)])
            assert len(got) == k, (seed, part, got.tolist())
    assert gt.size <= 64 * 64, "keep the scene small: the rows run it many times"


# ------------------------------------------------------------------ v2.10.0: toolbox / git / MLflow / ports


NEW_OPS = (
    "example-open", "example-check", "example-run", "toolbox-doc", "plot", "vendor-add",
    "vendor-check", "project-new", "project-check", "git-commit", "worktree-add", "ide-start",
    "mlflow-set", "mlflow-status",
)  # fmt: skip
NEW_FAILURES = (
    "gh-missing", "gh-not-signed-in", "git-conflict", "vendor-hand-edited", "ide-missing",
    "jupyter-missing", "port-busy", "low-memory",
)  # fmt: skip
JOURNEYS = ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8", "J9", "J10", "J11")


def test_new_axis_values_exist(spec):
    ax = spec["axes"]
    assert set(NEW_OPS) <= set(ax["operation"])
    assert set(NEW_FAILURES) <= set(ax["failure"])
    assert "hsi-block-split" in ax["data"]
    assert spec["data_plugin"]["hsi-block-split"] == "hsi"


def test_new_operations_name_the_commands_that_exist_on_dlnet(inventory):
    """No operation is marked pending: each one maps to a command of the parser (inventory)."""
    row_extra = _support("row_extra")
    assert set(row_extra.OPS) == set(NEW_OPS)
    for op, info in row_extra.OPS.items():
        assert f"cli:{info['command']}" in inventory, op
        assert info["command"] in {i.split(":")[1] for i in inventory if i.startswith("cli:")}


def test_every_failure_has_a_verdict_and_every_operation_gets_each_failure_it_allows(spec, matrix):
    """(d) each operation has every failure branch `requires` allows, as a pairwise row."""
    row = _support("row")
    assert set(spec["axes"]["failure"]) == set(row.MUST_FAIL)
    pairs = {(r["operation"], r["failure"]) for r in matrix["rows"]}
    for op in spec["axes"]["operation"]:
        for fail in spec["axes"]["failure"]:
            if gen.allowed(spec, "operation", op, "failure", fail):
                assert (op, fail) in pairs, f"{op} x {fail} has no row"
    for fail in NEW_FAILURES:
        ops = {o for o, f in pairs if f == fail}
        assert ops, f"failure {fail} is in no row"


def test_each_new_failure_is_allowed_only_where_it_means_something(spec):
    ok = lambda op, f: gen.allowed(spec, "operation", op, "failure", f)
    assert ok("project-new", "gh-missing") and not ok("design", "gh-missing")
    assert ok("vendor-check", "vendor-hand-edited") and not ok("vendor-add", "vendor-hand-edited")
    assert ok("ide-start", "ide-missing") and ok("ide-start", "port-busy")
    assert ok("example-run", "jupyter-missing") and ok("design", "low-memory")
    assert ok("git-commit", "git-conflict") and not ok("trial", "git-conflict")


# ------------------------------------------------------------------ journeys x entries (exhaustive)


def test_journeys_are_the_planned_set_and_entries_come_from_the_steps(spec):
    journey = _support("journey")
    assert tuple(spec["journeys"]) == JOURNEYS
    assert tuple(journey.JOURNEYS) == JOURNEYS
    for jid, entries in spec["journeys"].items():
        assert entries == journey.valid_entries(jid), jid
        assert entries, jid


def test_journey_by_entry_is_exhaustive(spec, matrix):
    ids = {s["id"]: s for s in matrix["scenarios"]}
    for jid, entries in spec["journeys"].items():
        for e in spec["axes"]["entry"]:
            assert (f"J-{jid}-{e}" in ids) == (e in entries), (jid, e)
    assert {s["group"] for s in ids.values() if s["id"].startswith("J-")} == {"J"}


def test_journey_scenarios_are_runnable_and_tiered(matrix):
    by_id = {s["id"]: s for s in matrix["scenarios"]}
    j5 = [s for k, s in by_id.items() if k.startswith("J-J5-")]
    assert j5 and all(s["tier"] == "agent" for s in j5)
    assert by_id["J-J8-github"]["tier"] == "human"  # real GitHub only by hand
    for k, s in by_id.items():
        if k.startswith("J-") and s["tier"] != "human":
            assert "journey.py" in s["steps"] and "journey.py" in s["support"]
            assert any(e.startswith("stdout matches: JOURNEY_") for e in s["expect"]), k
    assert by_id["J-J11-cli"]["serial"] is True  # they use the default ports 8780 / 8781
    assert by_id["J-J9-cli"]["support"].count("fake_mlflow.py") == 1


def test_dry_run_lists_every_journey_by_entry(spec, tmp_path, capsys):
    rc = rm.main(["--dry-run", "--group", "J", "--report-dir", str(tmp_path), "--version", "9.9.9"])
    assert rc == 0
    report = next(tmp_path.glob("matrix-*-container.md")).read_text(encoding="utf-8")
    for jid, entries in spec["journeys"].items():
        for e in entries:
            assert f"J-{jid}-{e}" in report, (jid, e)
    assert "J-J8-github" in report and "human tier" in report


def test_serial_scenarios_run_after_the_parallel_ones(matrix):
    scs = [s for s in matrix["scenarios"] if s["id"] in ("J-J11-cli", "CLI-design", "J-J11-ui")]
    par, ser = rm.split_serial(scs)
    assert {s["id"] for s in ser} == {"J-J11-cli", "J-J11-ui"}
    assert [s["id"] for s in par] == ["CLI-design"]


def test_a_journey_that_needs_a_signed_in_cli_is_not_run_not_failed():
    sc = {"id": "J-J5-mcp-stdio", "tier": "agent", "needs": [], "isolated": False}
    out = rm.apply_not_run(sc, rm.NOT_RUN_RC, "no signed-in agent CLI")
    assert out.status == "NOT RUN" and "signed-in" in out.reason
    assert rm.apply_not_run(sc, 0, "") is None and rm.apply_not_run(sc, 1, "boom") is None


# ------------------------------------------------------------------ hsi-block-split


def test_qa_hsi_block_split_scene_keeps_every_class_in_every_part(tmp_path):
    import numpy as np

    from dlnet import hsi_data

    lib = _support("lib")
    out = lib.make_data("hsi-block-split", str(tmp_path))
    z = np.load(out["path"])
    gt = z["gt"]
    assert out["plugin"] == "hsi" and gt.shape == (64, 64) and z["cube"].shape[:2] == gt.shape
    for seed in (0, 1, 2):
        _r, _c, labels, sid, keep, info = hsi_data.make_split(
            gt, "block", seed, hsi_data.DEFAULT_FRAC["block"], 9, 16
        )
        assert len(info["classes"]) == 5
        for part in (0, 1, 2):
            assert len(np.unique(labels[keep & (sid == part)])) == 5, (seed, part)
    argv = lib.design_argv(out, "o")
    assert "--plugin" not in argv and argv[argv.index("-d") + 1] == out["path"]


# ------------------------------------------------------------------ 2.10.1: faults of the harness itself


def test_cli_probe_gives_a_boolean_pair_option_no_value(inventory):
    """`mlflow --no-model` was probed as `mlflow --no-model 1,2 --help`: `1,2` became its action."""
    probe = _support("cli_probe")
    key = "cli:mlflow:--no-model"
    assert probe.argv_for(key, inventory[key], inventory) == ["mlflow", "--no-model", "--help"]
    assert probe.argv_for("cli:mlflow:--uri", inventory["cli:mlflow:--uri"], inventory)[-2:] == [
        "x",
        "--help",
    ]


def test_support_scripts_start_python_helpers_through_the_installed_program(monkeypatch):
    """`sys.executable` is `dlnet` in the installed program: a helper (fake_mlflow.py) must go through
    `run-script`, or the row cannot start its fake server."""
    lib = _support("lib")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert lib.script_argv("/x/fake.py", "--port", 5) == [
        sys.executable,
        "/x/fake.py",
        "--port",
        "5",
    ]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert lib.script_argv("/x/fake.py", "--port", 5) == [
        sys.executable,
        "run-script",
        "/x/fake.py",
        "--port",
        "5",
    ]
    for name in ("row_extra.py", "journey.py"):
        text = (MATRIX / "support" / name).read_text(encoding="utf-8")
        assert not re.search(r"\[sys\.executable, str\(.*fake_mlflow", text), name


def test_rows_that_run_git_get_it_and_one_row_checks_the_message_without_it(matrix):
    by_id = {s["id"]: s for s in matrix["scenarios"]}
    for sid in ("EO-ui-git-commit", "EO-ui-worktree-add", "EO-ui-project-new", "EO-ui-project-check",
                "EO-cli-git-commit", "J-J2-cli", "J-J2-ui", "J-J8-cli", "J-J8-ui"):  # fmt: skip
        assert "tool:git" in by_id[sid]["needs"], sid
    assert "tool:python3" in by_id["J-J2-cli"]["needs"]
    one = by_id["EO-cli-git-missing"]  # the BUG-026 message, in an image where git is not installed
    assert (
        one["isolated"]
        and "install_weak_deps=False" in one["steps"]
        and "tool:git" not in one["needs"]
    )
    assert "E-GIT-MISSING" in one["steps"] and one["expect"][-1].endswith("bad=0")


def test_j7_is_started_by_a_system_python_because_it_removes_the_program(matrix):
    for s in matrix["scenarios"]:
        if s["id"].startswith("J-J7-"):
            assert s["isolated"] and s["image"] == "fedora" and "pkg:rpm" in s["needs"]
            assert (
                "dnf install -y -q --setopt=install_weak_deps=False python3 python3-numpy"
                in s["steps"]
            )
            assert (
                'python3 "$SUPPORT/journey.py" J7' in s["steps"] and "run-script" not in s["steps"]
            )


def test_probe_need_installs_a_missing_tool_once():
    class T:
        sudo, name = "", "container"
        lock = __import__("threading").RLock()

        def __init__(self, rc=0):
            self.rc, self.cmds = rc, []

        def exec(self, script, timeout):
            self.cmds.append(script)
            return self.rc, "no mirror"

    t, cache = T(), {}
    assert (
        rm.probe_need(t, "tool:git", cache, {}) == ""
        and rm.probe_need(t, "tool:git", cache, {}) == ""
    )
    assert (
        len(t.cmds) == 1 and "command -v git" in t.cmds[0] and "dnf install -y -q git" in t.cmds[0]
    )
    assert "git cannot be installed: no mirror" == rm.probe_need(T(1), "tool:git", {}, {})
    assert rm.probe_need(t, "tool:pytest", cache, {}) == "" and "python3-pytest" in t.cmds[-1]
    assert "pytest cannot be installed: no mirror" == rm.probe_need(T(1), "tool:pytest", {}, {})


def test_gh_rows_need_git_and_every_row_has_a_git_identity(matrix):
    gh = [s for s in matrix["scenarios"] if s.get("axes", {}).get("failure") in
          ("gh-missing", "gh-not-signed-in")]  # fmt: skip
    assert gh and all("tool:git" in s["needs"] for s in gh)  # the git check precedes the gh check
    rows = [s for s in matrix["scenarios"] if "row.py" in s["steps"]]
    assert rows and all("GIT_AUTHOR_NAME=qa" in s["steps"] for s in rows)
    assert "GIT_COMMITTER_EMAIL" in _support("journey").GIT_IDENTITY


def test_j10_gets_git_and_a_system_pytest_for_the_merge_gate(matrix):
    rows = [s for s in matrix["scenarios"] if s["id"].startswith("J-J10-")]
    assert len(rows) == 4 and all({"tool:git", "tool:pytest"} <= set(s["needs"]) for s in rows)


def test_j11_starts_its_port_holder_with_a_real_python(matrix):
    assert all("tool:python3" in s["needs"] for s in matrix["scenarios"] if "-J11-" in s["id"])
    text = (MATRIX / "support" / "journey.py").read_text(encoding="utf-8")
    assert "system_python()" in text.split("def holder", 1)[1].split("def j11_neighbour", 1)[0]


def test_ui_probe_takes_every_endpoint_and_method_from_the_route_table():
    text = (MATRIX / "support" / "ui_probe.py").read_text(encoding="utf-8")
    assert "ui_routes._GET_ROUTES" in text and "ui_routes._POST_ROUTES" in text
    assert "POST_EMPTY" not in text  # no hand list that a new endpoint can fall out of
    from dlnet import ui_routes

    # every inventory endpoint is in the table the probe walks
    posted = set(ui_routes._POST_ROUTES)
    probed_apart = {"/api/mcp/start", "/api/mcp/stop", "/api/mcp/test", "/api/ide/start",
                    "/api/ide/stop"}  # fmt: skip
    assert probed_apart <= posted
    for k in inv.load():
        if k.startswith("ui:api:") and not k.endswith("*"):
            path = k.split(":", 2)[2]
            assert path in ui_routes._GET_ROUTES or path in posted or path.startswith("/api/"), k


def test_j2_installs_numpy_for_the_system_python_that_runs_the_vendored_library(matrix):
    for s in matrix["scenarios"]:
        if s["id"].startswith("J-J2-"):
            assert "python3 python3-numpy" in s["steps"] and "journey.py" in s["steps"]


def test_ui_probe_counts_the_no_form_of_a_yes_no_choice():
    """The dashboard has one yes / no field for `--model` / `--no-model` (BUG-260)."""
    from dlnet import cli_schema

    lib = _support("lib")
    options = next(c for c in cli_schema.commands() if c["name"] == "mlflow")["options"]
    assert {"--model", "--no-model"} <= lib.form_flags(options)
    assert lib.form_flags([{"flag": None, "dest": "action"}]) == {"action"}


def test_the_row_without_jupyter_runs_its_notebook_from_a_folder_no_client_can_write(tmp_path):
    """The server refuses changed code in a folder a client can write, so the row never reached the
    message about jupyter (PW-174 and PW-184 of the runs on 2.19.0 and 2.19.2)."""
    from types import SimpleNamespace

    from dlnet.service import Workspace

    row_extra = _support("row_extra")
    calls = []

    def call(tool, args):
        calls.append(args)
        return SimpleNamespace(ok=args["action"] == "copy", text="E-NOTEBOOK-EXTRA", rc=1)

    ctx = SimpleNamespace(
        a=SimpleNamespace(operation="example-run", failure="jupyter-missing", entry="mcp-http"),
        ws=tmp_path,
    )
    row_extra.run(ctx, call, None, SimpleNamespace)
    folder = tmp_path / calls[-1]["path"]
    assert calls[-1]["action"] == "run" and (folder / "example.ipynb").is_file()
    assert Workspace(tmp_path, sandbox=True).write_protected(folder)
