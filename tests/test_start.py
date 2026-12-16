"""`dlnet start` (dlnet/start.py, dlnet/samples.py): a guided first run on a built-in synthetic
sample of every data plugin, ending at a ranked leaderboard, with no prompts and no downloads."""

from __future__ import annotations

import io
import json
import sys

import pytest

from dlnet import cli, doctor, plugins, samples
from dlnet.cli_util import CliError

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
    assert "rank 1" in out.lower() and "next:" in out and "dlnet design --data" in out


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
    real = cli.main

    def fail_design(argv=None):
        if argv and argv[0] == "design":
            return 5
        return real(argv)

    monkeypatch.setattr(cli, "main", fail_design)
    assert real(["start", "--sample", "tabular", "--out", str(tmp_path / "run")]) == 5


def test_samples_are_deterministic(tmp_path):
    import numpy as np

    a = np.load(samples.make("image_classification", tmp_path / "a").path)
    b = np.load(samples.make("image_classification", tmp_path / "b").path)
    assert all(np.array_equal(a[k], b[k]) for k in a.files)
