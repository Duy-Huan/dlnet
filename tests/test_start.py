"""`dlnet start` (dlnet/start.py, dlnet/samples.py): a guided first run on a built-in synthetic
sample of every data plugin, ending at a ranked leaderboard, with no prompts and no downloads."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from dlnet import cli, doctor, plugins, samples
from dlnet.cli_util import CliError

ROOT = Path(__file__).resolve().parents[1]
FAST = ["--budget", "40ep"]  # epochs, not seconds: the same result on any machine


@pytest.fixture(autouse=True)
def _no_terminal(monkeypatch, tmp_path):
    """`start` must never wait for a person: stdin is empty, the network is off."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(doctor, "check_update", list)


def test_every_plugin_has_a_sample_and_the_router_finds_that_plugin(tmp_path):
    assert set(samples.SAMPLES) == set(plugins._registry()), "a new plugin needs a built-in sample"
    for name in samples.SAMPLES:
        s = samples.make(name, tmp_path / name)
        assert plugins.route(s.path).name == name, name
        assert s.path.stat().st_size < 1_000_000  # tiny: generated, never downloaded


@pytest.mark.parametrize("name", sorted(samples.SAMPLES))
def test_start_reaches_a_ranked_leaderboard_on_the_sample_of_every_plugin(capsys, tmp_path, name):
    rc = cli.main(["start", "--sample", name, "--out", str(tmp_path / "run"), *FAST, "--json"])
    out = capsys.readouterr().out
    r = json.loads(out)
    assert rc == 0 and r["plugin"] == name and r["sample"] is True
    assert (
        r["top_k"]
        and r["top_k"][0]["rank"] == 1
        and (tmp_path / "run" / "run" / "leaderboard.md").exists()
    )


def test_start_text_walks_through_the_steps_and_ends_with_next_commands(capsys, tmp_path):
    rc = cli.main(["start", "--sample", "tabular", "--out", str(tmp_path / "run"), *FAST])
    out = capsys.readouterr().out
    assert rc == 0
    for step in ("[1/4] checking", "[2/4] data", "[3/4] designing", "[4/4] results"):
        assert step in out, step
    assert (
        "best network" in out
        and "best simple method" in out
        and "next:" in out
        and "dlnet design --data" in out
    )


def test_the_words_the_release_qa_waits_for_are_printed(capsys, tmp_path):
    """The rows START-* of `qa/matrix` waited for "rank 1:", which `dlnet start` had stopped to print: 17 red rows on
    the installed 2.22.0 with nothing broken."""
    rows = json.loads((ROOT / "qa" / "matrix" / "matrix.json").read_text(encoding="utf-8"))
    row = next(r for r in rows["scenarios"] if r["id"] == "START-tabular")
    cli.main(["start", "--sample", "tabular", "--out", str(tmp_path / "run"), *FAST, "--json"])
    got = capsys.readouterr()
    waits = [e.split(": ", 1)[1] for e in row["expect"] if e.startswith("stdout contains: ")]
    assert len(waits) >= 4
    assert [w for w in waits if w not in got.out + got.err] == []


def test_start_on_own_data_needs_a_target_for_a_csv(tmp_path):
    csv = samples.make("tabular", tmp_path / "d").path
    with pytest.raises(CliError) as e:
        cli.main(["start", "--data", str(csv), "--out", str(tmp_path / "run")])
    assert e.value.error_id == "E-TARGET-MISSING"


def test_start_on_own_data_uses_the_given_target(capsys, tmp_path):
    csv = samples.make("tabular", tmp_path / "d").path
    rc = cli.main(["start", "--data", str(csv), "--target", "y", "--out", str(tmp_path / "run"),
                   *FAST, "--json"])  # fmt: skip
    r = json.loads(capsys.readouterr().out)
    assert rc == 0 and r["sample"] is False and r["data"] == str(csv)


def test_start_stops_at_a_failed_health_check_and_prints_the_fix(capsys, monkeypatch, tmp_path):
    bad = doctor.check("torch", "torch", "fail", "not installed", "pip install torch")
    monkeypatch.setattr(doctor, "run_checks", lambda smoke=False, offline=False: [bad])
    rc = cli.main(["start", "--sample", "tabular", "--out", str(tmp_path / "run")])
    out = capsys.readouterr().out
    assert rc == 1 and "pip install torch" in out and "[3/4]" not in out


def test_start_warnings_do_not_stop_the_run(capsys, monkeypatch, tmp_path):
    warn = doctor.check("ports", "ports", "warn", "in use", "use another port")
    monkeypatch.setattr(doctor, "run_checks", lambda smoke=False, offline=False: [warn])
    rc = cli.main(["start", "--sample", "tabular", "--out", str(tmp_path / "run"), *FAST])
    assert rc == 0 and "use another port" in capsys.readouterr().out


def test_a_design_that_fails_returns_its_exit_code(capsys, monkeypatch, tmp_path):
    real = cli._main

    def fail_design(argv=None):
        if argv and argv[0] == "design":
            return 5
        return real(argv)

    monkeypatch.setattr(cli, "_main", fail_design)
    assert cli.main(["start", "--sample", "tabular", "--out", str(tmp_path / "run")]) == 5


def test_samples_are_deterministic(tmp_path):
    import numpy as np

    a = np.load(samples.make("image_classification", tmp_path / "a").path)
    b = np.load(samples.make("image_classification", tmp_path / "b").path)
    assert all(np.array_equal(a[k], b[k]) for k in a.files)


# --- the functions the dashboard shares with `dlnet start` --------------------------------------


def test_proposal_is_the_one_budget_and_search_of_start():
    from dlnet import start

    s = start.proposal(True)
    assert (s["budget"], s["topk"], s["search"]) == ("1m", 2, start.SAMPLE_SEARCH)
    own = start.proposal(False)
    assert (own["budget"], own["topk"], own["search"]) == ("5m", 3, [])
    assert start.proposal(True, "40ep")["budget"] == "40ep"
    assert start.proposal(False)["search"] is not start.SAMPLE_SEARCH  # a copy


def test_design_argv_matches_what_start_runs(tmp_path):
    from dlnet import start

    plan = start.proposal(True, "40ep")
    argv = start.design_argv(plan, tmp_path / "d.csv", "y", tmp_path / "run")
    assert argv[:9] == ["design", "--data", str(tmp_path / "d.csv"), "--budget", "40ep",
                        "--topk", "2", "--out", str(tmp_path / "run")]  # fmt: skip
    assert argv[-2:] == ["--target", "y"] and "--per-family" in argv
    assert "--target" not in start.design_argv(plan, tmp_path / "d.npz", None, tmp_path / "r")


def test_health_verdict_words_and_blocking_checks():
    from dlnet import start

    ok, warn, bad = ({"status": s} for s in ("ok", "warn", "fail"))
    assert start.health_verdict([ok]) == "ok"
    assert start.health_verdict([ok, warn]) == "ok, with warnings"
    assert start.health_verdict([ok, warn, bad]) == "failed"
    assert start.failed_checks([ok, warn, bad]) == [bad]
    assert start.health()  # the same list as `dlnet doctor --offline --no-smoke`


def test_sample_catalog_lists_every_sample_with_its_description():
    from dlnet import start

    cat = start.sample_catalog()
    assert [c["plugin"] for c in cat] == sorted(samples.SAMPLES)
    assert all(c["what"] for c in cat)


def test_resolve_data_for_a_sample_and_for_own_files(tmp_path):
    from dlnet import start

    path, target, what, plugin = start.resolve_data(None, None, "tabular", tmp_path)
    assert (plugin, target) == ("tabular", "y") and what.startswith("built-in sample:")
    p2, t2, w2, pl2 = start.resolve_data(str(path), "y", "tabular", tmp_path)
    assert (p2, t2, pl2) == (path, "y", "tabular") and w2.startswith("your file")
    with pytest.raises(CliError) as e:
        start.resolve_data(str(path), None, "tabular", tmp_path)
    assert e.value.error_id == "E-TARGET-MISSING"


def test_the_results_say_how_large_the_difference_is_and_how_sure(tmp_path, capsys):
    from types import SimpleNamespace

    from dlnet import start

    pair = {"reference": "bicubic", "diff": 0.46, "low": 0.4, "high": 0.52, "level": 0.95, "units": 38,
            "unit": "tile", "samples": 38, "better_on": 38, "worse_on": 0, "equal_on": 0,
            "reliable": True}  # fmt: skip
    board = {"metric": "psnr", "top_k": [],
             "verdict": {"beats_reference": True, "best_reference": "bicubic",
                         "paired": {"val": pair, "test": [pair]}}}  # fmt: skip
    args = SimpleNamespace(json=False, data=None, sample="x", out=tmp_path)
    start._results(args, board, tmp_path, tmp_path / "d.npz", None)
    text = capsys.readouterr().out
    assert "verdict: the network is better than the best simple method (bicubic)" in text
    assert (
        "test, top1 minus bicubic: +0.4600 (95 % interval +0.4000 to +0.5200; better on 38 of 38"
        in text
    )
