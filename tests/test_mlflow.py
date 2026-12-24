"""MLflow tracking (v2.10.0 mlflow-track): dlnet/mlflow_log.py against a scripted MLflow server
(tests/fakes.py FakeMlflow), its hooks in core.py and an exported package run without DLNet."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from dlnet import core, mlflow_log

PKG = Path(mlflow_log.__file__).parent


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_TRACKING_TOKEN", "MLFLOW_TRACKING_USERNAME",
              "MLFLOW_TRACKING_PASSWORD", "MLFLOW_PARENT_RUN_ID", "DLNET_MLFLOW_MODEL", "DLNET_RESUME",
              "DLNET_TRIAL_ID", "DLNET_PACKAGE", "DLNET_TRACK"):  # fmt: skip
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DLNET_GIT_SHA", "abc1234")
    mlflow_log._TRACKERS.clear()
    yield
    mlflow_log._TRACKERS.clear()


def cfg_of(server, **env):
    return mlflow_log.settings({"MLFLOW_TRACKING_URI": server.url, **env})


def package(tmp_path):
    p = tmp_path / "pkg"
    p.mkdir()
    (p / "config.yaml").write_text("task: classification\nrecipe:\n  name: adamw\n  epochs: 3\nspec:\n  - op: a\n    k: 1\nlr: 0.01\n")  # fmt: skip
    (p / "report.md").write_text("# report")
    return p


def tracker_for(server, tmp_path, resume=False, **env):
    pkg = package(tmp_path) if not (tmp_path / "pkg").exists() else tmp_path / "pkg"
    return mlflow_log.Tracker(tmp_path / "track", cfg_of(server, **env), resume, pkg)


# --------------------------------------------------------------------------- settings and requests


def test_settings_need_an_http_uri():
    assert mlflow_log.settings({}) is None
    assert mlflow_log.settings({"MLFLOW_TRACKING_URI": "/some/folder"}) is None
    s = mlflow_log.settings({"MLFLOW_TRACKING_URI": "http://box:5000/"})
    assert s == {"uri": "http://box:5000", "experiment": "dlnet", "headers": {}}


def test_settings_token_wins_over_user_and_password():
    env = {"MLFLOW_TRACKING_URI": "https://m", "MLFLOW_EXPERIMENT_NAME": "phd"}
    assert mlflow_log.settings({**env, "MLFLOW_TRACKING_TOKEN": "t0k"})["headers"] == {
        "Authorization": "Bearer t0k"
    }
    s = mlflow_log.settings(
        {**env, "MLFLOW_TRACKING_USERNAME": "u", "MLFLOW_TRACKING_PASSWORD": "p"}
    )
    assert s["headers"]["Authorization"] == "Basic dTpw" and s["experiment"] == "phd"
    both = mlflow_log.settings(
        {**env, "MLFLOW_TRACKING_TOKEN": "t", "MLFLOW_TRACKING_USERNAME": "u"}
    )
    assert both["headers"]["Authorization"] == "Bearer t"
    assert (
        mlflow_log.settings({**env, "MLFLOW_TRACKING_USERNAME": "u"})["headers"]["Authorization"]
        == "Basic dTo="
    )


def test_settings_read_the_process_environment(monkeypatch):
    assert mlflow_log.settings() is None
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://x:1")
    assert mlflow_log.settings()["uri"] == "http://x:1"


def test_request_kinds_of_failure(fake_mlflow, monkeypatch):
    cfg = cfg_of(fake_mlflow)
    fake_mlflow.fail = 500
    with pytest.raises(mlflow_log.MlflowError) as e:
        mlflow_log.request(cfg, "GET", "/x")
    assert e.value.kind == "server" and "HTTP 500" in str(e.value)
    fake_mlflow.fail = None
    fake_mlflow.auth = "Bearer right"
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        with pytest.raises(mlflow_log.MlflowError) as e:
            mlflow_log.request({**cfg, "headers": headers}, "GET", "/x")
        assert e.value.kind == "auth"
    fake_mlflow.stop()
    with pytest.raises(mlflow_log.MlflowError) as e:
        mlflow_log.request(cfg, "GET", "/x")
    assert e.value.kind == "unreachable"

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib_request(), "urlopen", lambda req, timeout: Reply(b"  "))
    assert mlflow_log.request(cfg, "GET", "/x") == {}
    monkeypatch.setattr(urllib_request(), "urlopen", lambda req, timeout: Reply(b"<html>"))
    with pytest.raises(mlflow_log.MlflowError) as e:
        mlflow_log.request(cfg, "GET", "/x")
    assert e.value.kind == "server" and "not JSON" in str(e.value)

    def boom(req, timeout):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(urllib_request(), "urlopen", boom)
    with pytest.raises(mlflow_log.MlflowError, match="no route to host"):
        mlflow_log.request(cfg, "GET", "/x")


def urllib_request():
    import urllib.request

    return urllib.request


def test_the_timeout_is_three_seconds(fake_mlflow, monkeypatch):
    seen = []
    real = urllib_request().urlopen

    def spy(req, timeout):
        seen.append(timeout)
        return real(req, timeout=timeout)

    monkeypatch.setattr(urllib_request(), "urlopen", spy)
    cfg = cfg_of(fake_mlflow)
    mlflow_log.experiment_id(cfg, "a")
    assert mlflow_log.TIMEOUT == 3.0 and seen[0] == 3.0


def test_experiment_is_found_or_created_and_real_errors_surface(fake_mlflow):
    cfg = cfg_of(fake_mlflow)
    assert mlflow_log.experiment_id(cfg, "my exp") == "1"  # created
    assert mlflow_log.experiment_id(cfg, "my exp") == "1"  # found
    fake_mlflow.auth = "Bearer x"
    with pytest.raises(mlflow_log.MlflowError) as e:
        mlflow_log.experiment_id(cfg, "other")
    assert e.value.kind == "auth"


# --------------------------------------------------------------------------- helpers


def test_config_params_flatten_and_skip_lists(tmp_path):
    f = tmp_path / "config.yaml"
    assert mlflow_log.config_params(f) == {}
    f.write_text(
        "# comment\n\ntask: 'regression'\nrecipe:\n  name: adamw\n  deep:\n    x: 1\nspec:\n  - op: a\n    k: 1\n"
        "- loose: 2\nlr: 0.01\nno colon here\nback: 2\n"
    )
    assert mlflow_log.config_params(f) == {"task": "regression", "recipe.name": "adamw", "recipe.deep.x": "1",
                                           "lr": "0.01", "back": "2"}  # fmt: skip
    f.write_text("".join(f"k{i}: {i}\n" for i in range(150)))
    assert len(mlflow_log.config_params(f)) == mlflow_log.MAX_PARAMS


def test_config_params_read_the_json_text_dlnet_writes(tmp_path):
    f = tmp_path / "config.yaml"
    f.write_text(json.dumps({"plugin": "hsi", "arch": {"lr": 1e-3, "act@1": None, "deep": {"x": 1}},
                             "shape": [9, 9], "note": "n" * 300}))  # fmt: skip
    got = mlflow_log.config_params(f)
    assert got.pop("note") == "n" * 250
    assert got == {"plugin": "hsi", "arch.lr": "0.001", "arch.act_1": "null", "arch.deep.x": "1"}
    f.write_text("5")  # valid JSON, but no config
    assert mlflow_log.config_params(f) == {}


@pytest.mark.parametrize(
    ("given", "name"),
    [("val_acc", "val_acc"), ('"lr"', "_lr_"), ("acc@1", "acc_1"), ("a/b c:d-e.f", "a/b c:d-e.f"),
     ("../x//y/.", "x/y"), ("/a", "a"), ("", "_"), ("..", "_"), ("x" * 300, "x" * 250), (3, "3")],
)  # fmt: skip
def test_clean_name_is_what_a_server_takes(given, name):
    from fakes import _mlflow_rules

    assert mlflow_log.clean_name(given) == name
    assert _mlflow_rules()({"params": [{"key": name, "value": "1"}]}, {}) is None


def test_git_sha(monkeypatch, tmp_path):
    assert mlflow_log.git_sha(tmp_path) == "abc1234"  # DLNET_GIT_SHA
    monkeypatch.delenv("DLNET_GIT_SHA")

    def fake(code, out):
        return lambda *a, **k: subprocess.CompletedProcess(a, code, out, "")

    monkeypatch.setattr(subprocess, "run", fake(0, "0123456789abcdef\n"))
    assert mlflow_log.git_sha(tmp_path) == "0123456789abcdef"
    monkeypatch.setattr(subprocess, "run", fake(128, ""))
    assert mlflow_log.git_sha(tmp_path) is None

    def missing(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert mlflow_log.git_sha(tmp_path) is None


def test_metric_list_keeps_finite_numbers_only():
    got = mlflow_log.metric_list(
        "val", {"score": 0.5, "loss": float("nan"), "ok": True, "name": "x", "n": 3}, 7
    )
    assert [(m["key"], m["value"], m["step"]) for m in got] == [
        ("val_score", 0.5, 7),
        ("val_n", 3.0, 7),
    ]
    assert mlflow_log.metric_list("", None, 1) == []
    assert mlflow_log.metric_list("", {"a": 1}, 1)[0]["key"] == "a"


def test_run_url():
    assert mlflow_log.run_url("http://m:5000", "2", "r") == "http://m:5000/#/experiments/2/runs/r"


# --------------------------------------------------------------------------- one tracked run


def rows(n=3):
    return [{"epoch": e, "train_loss": 1.0 / e, "val": e / 10, "lr": 0.01, "seconds": 0.5, "gpu_mem_mb": None}
            for e in range(1, n + 1)]  # fmt: skip


def test_a_run_is_recorded_epoch_by_epoch_and_closed(fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_TRIAL_ID", "tr-1")
    monkeypatch.setenv("DLNET_PACKAGE", "top1_mlp")
    monkeypatch.setenv("MLFLOW_PARENT_RUN_ID", "parent9")
    t = tracker_for(fake_mlflow, tmp_path, MLFLOW_EXPERIMENT_NAME="phd")
    for r in rows():
        t.row(r)
    (tmp_path / "track" / "metrics.jsonl").write_text('{"epoch": 1}\n')
    t.row(
        {"final": True, "val": {"score": 0.9}, "test": {"score": 0.8, "acc": 0.7}, "params": 1234}
    )
    run = fake_mlflow.runs["run001"]
    assert fake_mlflow.experiments == {"phd": "1"} and run["experiment"] == "1"
    assert fake_mlflow.metric("run001", "val") == [(1, 0.1), (2, 0.2), (3, 0.3)]
    assert [s for s, _ in fake_mlflow.metric("run001", "train_loss")] == [1, 2, 3]
    assert fake_mlflow.metric("run001", "gpu_mem_mb") == []  # None is not logged
    assert fake_mlflow.metric("run001", "val_score") == [(3, 0.9)]
    assert fake_mlflow.metric("run001", "test_acc") == [(3, 0.7)]
    assert fake_mlflow.metric("run001", "params") == [(3, 1234.0)]
    assert run["status"] == "FINISHED"
    assert run["params"]["task"] == "classification" and run["params"]["recipe.name"] == "adamw"
    assert "spec.op" not in run["params"]
    assert run["tags"] == {"dlnet.trial_id": "tr-1", "dlnet.package": "top1_mlp",
                           "mlflow.source.git.commit": "abc1234", "mlflow.parentRunId": "parent9"}  # fmt: skip
    assert sorted(fake_mlflow.artifacts) == [f"1/run001/artifacts/{n}" for n in ("config.yaml", "metrics.jsonl", "report.md")]  # fmt: skip
    assert (
        fake_mlflow.artifacts["1/run001/artifacts/metrics.jsonl"] == b'{"epoch": 1}\n'
    )  # the run folder first
    state = json.loads((tmp_path / "track" / "mlflow.json").read_text())
    assert state["run_id"] == "run001" and state["last_step"] == 3 and state["finished"] is True
    assert state["url"] == f"{fake_mlflow.url}/#/experiments/1/runs/run001"
    t.row({"final": True, "val": {"score": 1}})  # a second closing row is ignored
    assert len(fake_mlflow.metric("run001", "val_score")) == 1


def test_names_default_to_the_folder_and_the_package(fake_mlflow, tmp_path):
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    assert fake_mlflow.runs["run001"]["tags"]["dlnet.trial_id"] == "track"
    assert fake_mlflow.runs["run001"]["tags"]["dlnet.package"] == "pkg"
    assert fake_mlflow.runs["run001"]["name"] == "track"


def test_no_git_tag_without_a_sha(fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setattr(mlflow_log, "git_sha", lambda folder: None)
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    assert "mlflow.source.git.commit" not in fake_mlflow.runs["run001"]["tags"]


def test_a_resumed_run_goes_on_in_the_same_run_without_repeating_steps(fake_mlflow, tmp_path):
    t = tracker_for(fake_mlflow, tmp_path)
    for r in rows(2):
        t.row(r)
    again = tracker_for(fake_mlflow, tmp_path, resume=True)  # a new process after a crash
    for r in rows(4):  # the replayed epochs 1-2 are not logged twice
        again.row(r)
    assert list(fake_mlflow.runs) == ["run001"]
    assert [s for s, _ in fake_mlflow.metric("run001", "val")] == [1, 2, 3, 4]
    assert again.state["last_step"] == 4


def test_without_resume_a_new_run_starts_and_another_server_resets_the_state(fake_mlflow, tmp_path):
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    fresh = tracker_for(fake_mlflow, tmp_path, resume=False)
    fresh.row(rows(1)[0])
    assert list(fake_mlflow.runs) == ["run001", "run002"]
    (tmp_path / "track" / "mlflow.json").write_text("not json")
    broken = tracker_for(fake_mlflow, tmp_path, resume=True)  # unreadable state: start again
    assert broken.state == {}
    (tmp_path / "track" / "mlflow.json").write_text(
        json.dumps({"uri": "http://elsewhere", "run_id": "x"})
    )
    assert tracker_for(fake_mlflow, tmp_path, resume=True).state == {}


def test_the_server_going_away_mid_run_warns_once_and_stops_logging(fake_mlflow, tmp_path, capsys):
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    fake_mlflow.stop()
    for r in rows(4)[1:]:
        t.row(r)
    t.row({"final": True, "val": {"score": 1}})
    err = capsys.readouterr().err
    assert err.count("warning: MLflow tracking is off") == 1 and "dlnet mlflow sync" in err
    assert t.off and json.loads((tmp_path / "track" / "mlflow.json").read_text())["last_step"] == 1


def test_a_server_that_is_down_from_the_start_never_creates_a_run(fake_mlflow, tmp_path, capsys):
    t = tracker_for(fake_mlflow, tmp_path)
    fake_mlflow.stop()
    t.row(rows(1)[0])
    t.row({"final": True, "val": {"score": 1}})
    assert t.off and not (tmp_path / "track" / "mlflow.json").exists()
    assert capsys.readouterr().err.count("warning") == 1


def test_wrong_credentials_warn_with_the_way_out(fake_mlflow, tmp_path, capsys):
    fake_mlflow.auth = "Bearer right"
    t = tracker_for(fake_mlflow, tmp_path, MLFLOW_TRACKING_TOKEN="wrong")
    t.row(rows(1)[0])
    err = capsys.readouterr().err
    assert "refused the credentials" in err and "dlnet mlflow set" in err and t.off


def test_a_failing_log_batch_and_a_failing_close_turn_tracking_off(fake_mlflow, tmp_path, capsys):
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    fake_mlflow.fail = 503
    t.row(rows(2)[1])
    assert t.off and t.state["last_step"] == 1
    fake_mlflow.fail = None
    t2 = tracker_for(fake_mlflow, tmp_path, resume=True)
    t2.row(rows(2)[1])
    fake_mlflow.fail = 503
    t2.row({"final": True, "val": {"score": 1}})
    assert t2.off and not t2.state["finished"]
    assert capsys.readouterr().err.count("warning") == 2


def test_the_weights_are_uploaded_only_on_request(fake_mlflow, tmp_path, monkeypatch, capsys):
    t = tracker_for(fake_mlflow, tmp_path)
    (tmp_path / "pkg" / "model.pt").write_bytes(b"weights")
    t.model()  # not asked
    t.row(rows(1)[0])
    t.model()
    assert not any(k.endswith("model.pt") for k in fake_mlflow.artifacts)
    monkeypatch.setenv("DLNET_MLFLOW_MODEL", "1")
    t.model()
    assert fake_mlflow.artifacts["1/run001/artifacts/model.pt"] == b"weights"
    (tmp_path / "pkg" / "model.pt").unlink()
    t.model()  # no file: nothing to do
    (tmp_path / "pkg" / "model.pt").write_bytes(b"w")
    fake_mlflow.fail = 500
    t.model()
    assert t.off and "warning" in capsys.readouterr().err
    t.model()  # off: silent


def test_the_closing_row_of_a_run_without_a_report_uploads_what_exists(fake_mlflow, tmp_path):
    t = tracker_for(fake_mlflow, tmp_path)
    (tmp_path / "pkg" / "report.md").unlink()
    t.final({"final": True, "val": {"score": 1}})  # no epoch row before: the run is created now
    assert sorted(fake_mlflow.artifacts) == ["1/run001/artifacts/config.yaml"]
    assert fake_mlflow.runs["run001"]["status"] == "FINISHED"


def test_parameters_are_sent_again_when_the_server_went_away_before_them(
    fake_mlflow, tmp_path, monkeypatch, capsys
):
    t = tracker_for(fake_mlflow, tmp_path)
    real = mlflow_log.log_batch

    def gone(*a, **k):
        raise mlflow_log.MlflowError("unreachable", "no answer")

    monkeypatch.setattr(mlflow_log, "log_batch", gone)
    t.row(rows(1)[0])
    assert t.off and "no answer" in capsys.readouterr().err
    monkeypatch.setattr(mlflow_log, "log_batch", real)
    again = tracker_for(fake_mlflow, tmp_path, resume=True)
    again.row(rows(1)[0])
    (run,) = fake_mlflow.runs.values()  # the same run, now with its parameters
    assert run["params"]["task"] == "classification" and len(run["metrics"]) == 4


def test_a_reply_of_another_shape_is_one_warning(fake_mlflow, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mlflow_log, "request", lambda *a, **k: {"run": None})
    t = tracker_for(fake_mlflow, tmp_path)
    t.row(rows(1)[0])
    t.row(rows(2)[1])
    err = capsys.readouterr().err
    assert t.off and err.count("warning") == 1 and "KeyError" in err


# --------------------------------------------------------------------------- a research project


def test_a_project_run_closes_itself_with_the_status_of_the_training(
    fake_mlflow, tmp_path, monkeypatch
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)

    def one(name, error=None):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "mlflow.json").write_text(json.dumps({"uri": fake_mlflow.url, "run_id": "old"}))
        with mlflow_log.project_run(folder, name, "lab/E001", {"dlnet.exp": "E001"}) as run:
            run.row({"epoch": 1, "val_acc": 0.5})
            if error:
                raise error
        return run.url

    assert one("a").endswith("/#/experiments/1/runs/run001")
    with pytest.raises(ValueError):
        one("b", ValueError("diverged"))
    with pytest.raises(KeyboardInterrupt):
        one("c", KeyboardInterrupt())
    assert [r["status"] for r in fake_mlflow.runs.values()] == ["FINISHED", "FAILED", "KILLED"]
    assert [r["name"] for r in fake_mlflow.runs.values()] == ["a", "b", "c"]
    assert fake_mlflow.experiments == {"lab/E001": "1"}
    mlflow_log.add_scores(tmp_path / "a", {"test_acc": 0.4})
    assert fake_mlflow.metric("run001", "test_acc") == [(1, 0.4)]
    (tmp_path / "d").mkdir()
    mlflow_log.add_scores(tmp_path / "d", {"test_acc": 0.4})  # trained without MLflow
    assert len(fake_mlflow.runs) == 3


def test_a_project_run_without_a_server_does_nothing(tmp_path):
    (tmp_path / "mlflow.json").write_text("{}")  # of the run this training replaces
    with mlflow_log.project_run(tmp_path, "E001-seed-1", "lab/E001", {}) as run:
        run.row({"epoch": 1, "val_acc": 0.5})
        run.model()
    assert run.url == "" and list(tmp_path.iterdir()) == []
    mlflow_log.add_scores(tmp_path, {"test_acc": 0.4})


def test_a_project_run_says_where_its_numbers_stay(fake_mlflow, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    with mlflow_log.project_run(tmp_path, "s", "lab/E001", {}) as run:
        run.row({"epoch": 1, "val_acc": 0.5})
        fake_mlflow.fail = 500
        run.row({"epoch": 2, "val_acc": 0.5})
    assert "metrics.jsonl" in capsys.readouterr().err and run.url
    mlflow_log.add_scores(tmp_path, {"test_acc": 0.4})
    assert "run.json" in capsys.readouterr().err


def test_tracker_factory_is_off_without_a_server_and_cached_per_folder(fake_mlflow, tmp_path):
    assert mlflow_log.tracker(tmp_path / "a", env={}) is None
    env = {"MLFLOW_TRACKING_URI": fake_mlflow.url}
    a = mlflow_log.tracker(tmp_path / "a", env=env, package=tmp_path)
    assert a is mlflow_log.tracker(tmp_path / "a", env=env) and a is not mlflow_log.tracker(
        tmp_path / "b", env=env
    )
    assert a.package == tmp_path
    assert mlflow_log.tracker(tmp_path / "c", env=env).package == PKG


# --------------------------------------------------------------------------- core.py hooks


def test_core_track_row_logs_to_mlflow_when_it_is_switched_on(fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    core.track_row(tmp_path, {"epoch": 1, "val": float("nan"), "train_loss": 0.5})
    core.track_row(
        tmp_path, {"final": True, "val": {"score": 0.5}, "test": {"score": 0.4}, "params": 7}
    )
    assert (
        fake_mlflow.metric("run001", "train_loss") == [(1, 0.5)]
        and fake_mlflow.metric("run001", "val") == []
    )
    assert fake_mlflow.runs["run001"]["status"] == "FINISHED"
    assert (tmp_path / "metrics.jsonl").read_text().count(
        "\n"
    ) == 2  # metrics.jsonl stays the source of truth


def test_core_resume_flag_reaches_the_tracker(fake_mlflow, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    core.track_row(tmp_path, {"epoch": 1, "val": 0.1})
    mlflow_log._TRACKERS.clear()
    monkeypatch.setenv("DLNET_RESUME", "1")
    core.track_row(tmp_path, {"epoch": 2, "val": 0.2})
    assert list(fake_mlflow.runs) == ["run001"]


def test_core_without_mlflow_only_writes_the_file(tmp_path):
    core.track_row(tmp_path, {"epoch": 1})
    assert json.loads((tmp_path / "metrics.jsonl").read_text()) == {"epoch": 1}
    assert not (tmp_path / "mlflow.json").exists()


def test_core_never_lets_tracking_break_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")

    def broken(*a, **k):
        raise RuntimeError("bug in tracking")

    monkeypatch.setattr(mlflow_log, "tracker", broken)
    core.track_row(tmp_path, {"epoch": 1})
    assert "MLflow tracking failed: bug in tracking" in capsys.readouterr().err
    assert (tmp_path / "metrics.jsonl").exists()
    monkeypatch.setattr(mlflow_log, "tracker", lambda *a, **k: None)
    core.track_row(tmp_path, {"epoch": 2})  # switched on but no tracker: nothing happens


def test_core_save_artifacts_hands_the_weights_to_the_tracker(fake_mlflow, tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path / "t"))
    monkeypatch.setenv("DLNET_MLFLOW_MODEL", "1")
    (tmp_path / "t").mkdir()
    core.track_row(tmp_path / "t", {"epoch": 1, "val": 0.1})
    tracker = mlflow_log.tracker(tmp_path / "t")
    tracker.package = tmp_path  # model.pt is written here by save_artifacts
    core.save_artifacts(torch.nn.Linear(2, 1), {"task": "regression"}, tmp_path)
    assert fake_mlflow.artifacts["1/run001/artifacts/model.pt"][:2] == b"PK"
    monkeypatch.delenv("DLNET_TRACK")
    core.save_artifacts(
        torch.nn.Linear(2, 1), {"task": "regression"}, tmp_path
    )  # untracked: nothing to hand over


def test_core_imports_mlflow_log_in_a_package_and_survives_a_package_without_it(monkeypatch):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, PKG / "core.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    monkeypatch.syspath_prepend(str(PKG))
    monkeypatch.delitem(sys.modules, "mlflow_log", raising=False)
    standalone = load(
        "core_exported"
    )  # no parent package: `import mlflow_log` finds the sibling file
    assert standalone._mlflow is not None and standalone._mlflow.__name__ == "mlflow_log"
    monkeypatch.setitem(sys.modules, "mlflow_log", None)  # an old package has no such file
    old = load("core_old")
    assert old._mlflow is None
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    old._mlflow_call(Path("."), "row", {})  # nothing to call


# --------------------------------------------------------------------------- an exported package


DRIVER = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not put this folder on the path
import core

class Model:
    def parameters(self):
        import torch
        return [torch.zeros(3)]

class Trainer:
    model = Model()
    def evaluate(self, split):
        return {"score": 0.75 if split == "va" else 0.7}

for e in (1, 2):
    core.track_row(core.track_dir(), {"epoch": e, "train_loss": 1.0, "val": 0.5 + e / 10, "lr": 0.1})
core.report_final(Trainer())
assert "dlnet" not in sys.modules, "an exported package must not import DLNet"
"""


def test_an_exported_package_logs_with_python_dash_i_and_no_dlnet(fake_mlflow, tmp_path):
    pkg = tmp_path / "top1"
    pkg.mkdir()
    for name in ("core.py", "mlflow_log.py"):
        (pkg / name).write_bytes((PKG / name).read_bytes())
    (pkg / "config.yaml").write_text("task: regression\n")
    (pkg / "report.md").write_text("# r")
    (pkg / "train.py").write_text(DRIVER)
    track = tmp_path / "trial"
    track.mkdir()
    env = {"PATH": "/usr/bin:/bin", "DLNET_TRACK": str(track), "MLFLOW_TRACKING_URI": fake_mlflow.url,
           "MLFLOW_EXPERIMENT_NAME": "exported", "DLNET_GIT_SHA": "feed123"}  # fmt: skip
    r = subprocess.run([sys.executable, "-I", str(pkg / "train.py")], cwd=pkg, env=env, capture_output=True,
                       text=True, timeout=120, check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert fake_mlflow.metric("run001", "val") == [(1, 0.6), (2, 0.7)]
    assert fake_mlflow.metric("run001", "val_score") == [(2, 0.75)]
    assert fake_mlflow.metric("run001", "test_score") == [(2, 0.7)]
    run = fake_mlflow.runs["run001"]
    assert run["status"] == "FINISHED" and run["tags"]["dlnet.package"] == "top1" and run["params"] == {"task": "regression"}  # fmt: skip
    assert "1/run001/artifacts/config.yaml" in fake_mlflow.artifacts and "1/run001/artifacts/report.md" in fake_mlflow.artifacts  # fmt: skip


def test_a_closing_row_that_is_the_first_call_against_a_dead_server_warns_once(
    fake_mlflow, tmp_path, capsys
):
    t = tracker_for(fake_mlflow, tmp_path)
    fake_mlflow.stop()
    t.final({"final": True, "val": {"score": 1}})  # no run could be created
    assert t.off and not (tmp_path / "track" / "mlflow.json").exists()
    assert capsys.readouterr().err.count("warning") == 1


def test_end_closes_an_unfinished_run_once_and_a_failing_end_turns_tracking_off(
    fake_mlflow, tmp_path, capsys
):
    t = tracker_for(fake_mlflow, tmp_path)
    t.end("FAILED")  # no run yet: nothing to close
    assert not fake_mlflow.runs
    t.row(rows(1)[0])
    t.end("FAILED")
    assert fake_mlflow.runs["run001"]["status"] == "FAILED" and t.state["finished"]
    fake_mlflow.runs["run001"]["status"] = "RUNNING"
    t.end("KILLED")  # already closed: not asked again
    assert fake_mlflow.runs["run001"]["status"] == "RUNNING"
    (tmp_path / "x").mkdir()
    other = tracker_for(fake_mlflow, tmp_path / "x")
    other.row(rows(1)[0])
    fake_mlflow.fail = 500
    other.end("FAILED")
    assert other.off and not other.state["finished"] and "warning" in capsys.readouterr().err
