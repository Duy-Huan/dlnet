"""CLI ergonomics (dlnet/cli_util.py, dlnet/cli_tools.py, exit codes, --json, completion)."""

from __future__ import annotations

import argparse
import json

import pytest

pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from dlnet import cli, cli_schema, cli_tools, cli_util, design_run, doctor, envsetup, selfmanage
from dlnet.cli_util import CliError

pytestmark = pytest.mark.regression

FAST = ["--per-family", "1", "--zoo", "2", "--evolve", "0"]


def _run(capsys, *argv):
    rc = cli.main(list(argv))
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def _err(*argv) -> CliError:
    with pytest.raises(CliError) as e:
        cli.main(list(argv))
    return e.value


# ------------------------------------------------------------------ budget and validators
@pytest.mark.parametrize(
    ("text", "want"),
    [("90s", (90, "time")), ("5m", (300, "time")), ("2h", (7200, "time")), ("300", (300, "time")),
     ("1h30m", (5400, "time")), ("2m30s", (150, "time")), ("400ep", (400, "work")),
     ("0.5m", (30, "time"))],
)  # fmt: skip
def test_budget_forms(text, want):
    assert cli_util.parse_budget_mode(text) == want


@pytest.mark.parametrize("text", ["0", "0m", "0ep", "abc", "-5m", "5x", ""])
def test_bad_budgets_exit_2(text):
    with pytest.raises(CliError, match="bad --budget") as e:
        cli_util.parse_budget_mode(text)
    assert e.value.code == 2
    with pytest.raises(argparse.ArgumentTypeError):
        cli_util.budget_arg(text)


def test_budget_echo_and_help():
    assert cli_util.describe_budget("5m") == "5m = 300s"
    assert cli_util.describe_budget("400ep") == "400ep = 400 epochs"
    assert cli_util.budget_arg("1h30m") == "1h30m"
    assert "bare number" in cli_util.BUDGET_HELP and "300" in cli_util.BUDGET_HELP


def test_zero_budget_and_topk_fail_at_parse_time(capsys):
    for flag, value in (("--budget", "0"), ("--topk", "0"), ("-k", "-1"), ("-b", "x")):
        with pytest.raises(SystemExit) as e:
            cli.build_parser().parse_args(["design", "-d", "f.csv", flag, value])
        assert e.value.code == 2
    assert "it must be at least 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["design", "-d", "f.csv", "-k", "two"])
    assert "invalid int value" in capsys.readouterr().err


def test_short_flags_and_env_defaults(monkeypatch):
    monkeypatch.setenv("DLNET_BUDGET", "7m")
    monkeypatch.setenv("DLNET_OUT", "outdir")
    monkeypatch.setenv("DLNET_DEVICE", "cpu")
    for cmd in ("design", "plan"):
        a = cli.build_parser().parse_args([cmd, "-d", "x.csv", "-t", "y", "-k", "2"])
        assert (a.data, a.target, a.topk) == ("x.csv", "y", 2)
        assert (a.budget, a.out, a.device) == ("7m", "outdir", "cpu")
        b = cli.build_parser().parse_args([cmd, "-d", "x.csv", "-b", "1m", "-o", "o2"])
        assert (b.budget, b.out) == ("1m", "o2")
    design = next(c for c in cli_schema.commands() if c["name"] == "design")
    helps = {o["dest"]: o["help"] for o in design["options"]}
    assert "DLNET_BUDGET" in helps["budget"] and "DLNET_OUT" in helps["out"]


def test_workspace_default_is_env_or_here(monkeypatch):
    monkeypatch.delenv("DLNET_WORKSPACE", raising=False)
    assert cli_util.workspace_default() == "."
    monkeypatch.setenv("DLNET_WORKSPACE", "/tmp/ws")
    assert cli_util.workspace_default() == "/tmp/ws"
    for cmd in ("trials", "sweep", "colab"):
        a = cli.build_parser().parse_args([cmd, "list"] if cmd != "colab" else [cmd, "status"])
        assert a.workspace == "/tmp/ws"


def test_every_option_has_help():
    missing = [
        f"{c['name']} {o['dest']}"
        for c in cli_schema.commands()
        for o in c.get("options", [])
        if not o["help"] and o["dest"] != "budget_s"  # the deprecated alias is hidden on purpose
    ]
    assert missing == []


def test_design_options_are_grouped_and_hidden_alias_stays():
    design = next(c for c in cli_schema.commands() if c["name"] == "design")
    groups = {o["group"] for o in design["options"]}
    assert {"Data", "Budget and hardware", "Search", "Objective"} <= groups
    gan = next(c for c in cli_schema.commands() if c["name"] == "gan")
    assert {"budget", "budget_s", "device", "amp"} <= {o["dest"] for o in gan["options"]}
    assert cli.build_parser().parse_args(["gan", "--data", "x", "--budget-s", "9"]).budget_s == 9


# ------------------------------------------------------------------ welcome, info, completion
def test_no_arguments_prints_welcome_and_returns_0(capsys):
    rc, out, _ = _run(capsys)
    assert rc == 0
    for word in ("doctor", "quickstart", "design --data FILE --target COL", "plan", "<command> -h"):
        assert word in out


def test_top_level_help_lists_commands_once(capsys):
    with pytest.raises(SystemExit):
        cli.main(["-h"])
    out = capsys.readouterr().out
    assert "<command>" in out and "{" not in out.split("positional arguments")[0]
    assert "Exit codes" in out


def test_info_text_and_json(capsys, monkeypatch):
    monkeypatch.setattr(cli_tools, "_device_kind", lambda: "cpu")
    rc, out, _ = _run(capsys, "info", "--json")
    d = json.loads(out)
    assert rc == 0 and d["version"] and d["device"] == "cpu"
    assert set(d) == {"version", "python", "torch", "device", "workspace", "install"}
    rc, out, _ = _run(capsys, "info")
    assert "workspace" in out and "install" in out


def test_install_kind_is_the_one_from_selfmanage(monkeypatch):
    from dlnet import selfmanage

    monkeypatch.setattr(
        selfmanage,
        "detect_install",
        lambda via=None: selfmanage.Install("rpm", "/opt/dlnet", "t", False),
    )
    assert cli_tools.install_kind() == "rpm"


def test_device_kind_reads_the_machine_scan(monkeypatch):
    monkeypatch.setattr(envsetup, "scan", lambda: {"kind": "mps"})
    assert cli_tools._device_kind() == "mps"


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completion_scripts_list_commands_and_flags(capsys, shell):
    rc, out, _ = _run(capsys, "completion", shell)
    assert rc == 0 and "design" in out and "doctor" in out
    assert ("-l budget" if shell == "fish" else "--budget") in out and (
        "-l topk" if shell == "fish" else "--topk"
    ) in out


# ------------------------------------------------------------------ early validation
def test_bad_inputs_fail_early_with_exit_2(tmp_path, tabular_csv, capsys):
    e = _err("design", "--data", str(tmp_path / "nope.csv"), "--target", "y")
    assert e.code == 2 and "file not found" in str(e) and "Supported" in str(e)
    odd = tmp_path / "x.parquet"
    odd.write_text("x")
    e = _err("design", "--data", str(odd))
    assert "unsupported file type" in str(e) and "tabular | " in str(e)
    e = _err("design", "--data", str(tabular_csv))
    assert e.code == 2 and "columns: f0, f1" in str(e) and "the last is usually the label" in str(e)
    e = _err("plan", "--data", str(tabular_csv), "--target", "label")
    assert "is not a column" in str(e) and "y" in str(e)
    e = _err("design", "--data", str(tabular_csv), "--target", "y", "--plugin", "nope")
    assert "use auto or one of: " in str(e) and " | " in str(e)
    assert "[plugin]" not in capsys.readouterr().err  # no startup noise before the message


def test_unreadable_csv_is_a_data_error(tmp_path):
    empty = tmp_path / "e.csv"
    empty.write_text("")
    e = _err("design", "--data", str(empty), "--target", "y")
    assert e.code == 3 and "header row" in str(e)


def test_tiny_csv_is_exit_3_with_a_hint_not_a_traceback(tmp_path, capsys):
    tiny = tmp_path / "tiny.csv"
    tiny.write_text("a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    for cmd in ("design", "plan"):
        e = _err(
            cmd,
            "--data",
            str(tiny),
            "--target",
            "y",
            "--budget",
            "5s",
            "--out",
            str(tmp_path / "o"),
        )
        assert e.code == 3 and "Need at least about 30" in str(e)
    err = capsys.readouterr().err
    assert err.count("dlnet: error:") == 2 and "Traceback" not in err


def test_data_hint_other_errors():
    assert "header row" in design_run._data_hint("could not convert string")


def test_notebook_and_latex_on_an_empty_folder(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    for argv in (["notebook", str(empty), "--data", "x.csv"], ["latex", str(empty)]):
        e = _err(*argv)
        assert e.code == 2 and "run `dlnet design" in str(e)


def test_paper_without_cards_fails():
    for action in ("check", "build", "verify"):
        e = _err("paper", action)
        assert e.code == 2 and "give at least one card file (.yaml/.json)" in str(e)


def test_zoo_json(capsys):
    rc, out, _ = _run(capsys, "zoo", "--json")
    rows = json.loads(out)
    assert rc == 0 and rows and {"op", "in_kinds", "tags"} <= set(rows[0])


# ------------------------------------------------------------------ design / plan stdout
def test_plan_json_is_pure_json_on_stdout(tabular_csv, capsys):
    rc, out, err = _run(capsys, "plan", "-d", str(tabular_csv), "-t", "y", "-b", "20s", "--json",
                        *FAST)  # fmt: skip
    plan = json.loads(out)  # every [tag] line went to stderr
    assert rc == 0 and plan["plugin"] == "tabular"
    assert "[load]" in err or "[budget]" in err or "[cost]" in err


def test_design_json_result_and_stderr_logs(tabular_csv, tmp_path, capsys):
    out_dir = tmp_path / "run"
    rc, out, err = _run(capsys, "design", "-d", str(tabular_csv), "-t", "y", "-b", "1h30m", "-k", "1",
                        "-o", str(out_dir), "--json", *FAST)  # fmt: skip
    res = json.loads(out)
    assert rc == 0 and res["out"] == str(out_dir)
    assert {"leaderboard", "top_k", "beats_reference", "warnings", "artifacts"} <= set(res)
    assert res["top_k"] and set(res["artifacts"]) == {"notebook", "latex"}
    assert "[budget] 1h30m = 5400s" in err and "[done]" in err and "[done]" not in out


def test_design_text_mode_logs_to_stderr(tabular_csv, tmp_path, capsys):
    rc, out, err = _run(capsys, "design", "-d", str(tabular_csv), "-t", "y", "-b", "20s", "-k", "1",
                        "-o", str(tmp_path / "run"), *FAST)  # fmt: skip
    assert rc == 0 and "[plugin]" in err and "[plugin]" not in out


def _design_args(tabular_csv, tmp_path, *extra):
    return [
        "design",
        "-d",
        str(tabular_csv),
        "-t",
        "y",
        "-b",
        "20s",
        "-o",
        str(tmp_path / "r"),
        *FAST,
        *extra,
    ]


def test_no_valid_candidate_is_exit_4(tabular_csv, tmp_path):
    e = _err(*_design_args(tabular_csv, tmp_path, "--max-params", "1"))
    assert e.code == 4 and "no valid candidate" in str(e)


def test_budget_exhausted_is_exit_5_and_all_failed_is_exit_4(tabular_csv, tmp_path, monkeypatch):
    from dlnet import search

    monkeypatch.setattr(search, "run_search", lambda *a, **k: [])
    e = _err(*_design_args(tabular_csv, tmp_path))
    assert e.code == 5 and "raise --budget (try 1m)" in str(e)

    def failing(data, cands, deadline, topk, build, **kw):
        kw["trace"]["failed"] = [{"candidate": "x", "error": "boom"}]
        return []

    monkeypatch.setattr(search, "run_search", failing)
    e = _err(*_design_args(tabular_csv, tmp_path))
    assert e.code == 4 and "failed or diverged" in str(e)


def test_suggest_budget():
    assert design_run._suggest_budget("90s") == "3m"
    assert design_run._suggest_budget("10s") == "1m"
    assert design_run._suggest_budget("100ep") == "200ep"


def test_bad_device_is_a_cli_error(tabular_csv, tmp_path):
    e = (
        _err(*_design_args(tabular_csv, tmp_path, "--device", "cuda:7"))
        if not _has_cuda()
        else None
    )
    assert e is None or ("--device" in str(e))


def _has_cuda():
    import torch

    return torch.cuda.is_available()


def test_cpu_only_commands_ignore_a_gpu_request(monkeypatch, capsys):
    from dlnet import core

    monkeypatch.setattr(core, "pick_device", lambda name="auto": __import__("torch").device(
        "cuda" if name == "cuda" else "cpu"))  # fmt: skip
    a = argparse.Namespace(device="cuda", amp="off")
    with cli_util.apply_device(a, cpu_only="gan") as (dev, _):
        assert dev.type == "cpu"
    assert "trains on the CPU" in capsys.readouterr().err


# ------------------------------------------------------------------ gan / unfold options
def test_gan_budget_goes_through_parse_budget():
    a = cli.build_parser().parse_args(["gan", "--data", "x.npz", "-b", "2m", "--device", "cpu"])
    assert a.budget == "2m" and a.device == "cpu" and a.budget_s is None
    u = cli.build_parser().parse_args(["unfold", "--data", "x.npz", "--amp", "off"])
    assert u.amp == "off" and u.device == "auto"


# ------------------------------------------------------------------ quickstart, doctor
def test_quickstart_runs_design_and_prints_next_commands(tmp_path, capsys, monkeypatch):
    real = cli.main
    seen = {}

    def fake(argv):
        if argv and argv[0] == "design":
            seen["argv"] = argv
            return 0
        return real(argv)

    monkeypatch.setattr(cli, "main", fake)
    rc, out, _ = _run(capsys, "quickstart", "--out", str(tmp_path / "q"))
    assert rc == 0 and (tmp_path / "q" / "quickstart.csv").exists()
    assert seen["argv"][:5] == [
        "design",
        "--data",
        str(tmp_path / "q" / "quickstart.csv"),
        "--target",
        "y",
    ]
    assert "--topk" in seen["argv"] and "1m" in seen["argv"]
    assert "leaderboard:" in out and out.count("dlnet ") >= 3

    monkeypatch.setattr(cli, "main", lambda argv: 4)
    assert cli_tools.quickstart(argparse.Namespace(out=str(tmp_path / "q2"))) == 4


def _fake_scan(kind):
    sc = envsetup.scan()
    return lambda: {**sc, "kind": kind}


def test_doctor_all_ok_json(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(
        doctor, "check_smoke", lambda: doctor.check("smoke", "smoke design", "ok", "fine")
    )
    monkeypatch.setattr(
        selfmanage, "latest_release", lambda kind: {"version": "9", "source": "t", "assets": {}}
    )
    monkeypatch.setattr(envsetup, "scan", _fake_scan("cpu"))
    rc, out, _ = _run(capsys, "doctor", "--json")
    d = json.loads(out)
    assert rc == 0 and d["ok"] is True
    names = [c["name"] for c in d["checks"]]
    assert names == [
        "python",
        "install",
        "torch",
        "device",
        "output folder",
        "disk space",
        "ports",
        "leafgit",
        "ca store",
        "update",
        "colab",
        "claude",
        "codex",
        "smoke design",
    ]
    assert all(c["status"] in ("ok", "warn", "fail") for c in d["checks"])


def test_doctor_text_reports_fixes_and_fails(capsys, monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("DLNET_WORKSPACE", str(blocker / "ws"))  # cannot be created
    monkeypatch.setattr(envsetup, "scan", _fake_scan("cuda"))  # a GPU torch cannot use
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr(doctor, "_torch_version", lambda: None)
    rc, out, _ = _run(capsys, "doctor", "--no-smoke")
    assert rc == 1 and "[fail]" in out and "fix:" in out and "something needs fixing" in out
    assert "smoke" not in out


def test_doctor_warns_when_torch_cannot_use_the_gpu(capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(envsetup, "scan", _fake_scan("cuda"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    rc, out, _ = _run(capsys, "doctor", "--no-smoke")
    assert rc == 0 and "[warn] device" in out and "dlnet env setup" in out


def test_doctor_gpu_usable_and_torch_import_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(envsetup, "scan", _fake_scan("cuda"))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert {c["name"]: c for c in doctor.run_checks(smoke=False, offline=True)}["device"][
        "detail"
    ].endswith("(GPU usable)")

    def boom():
        raise RuntimeError("driver")

    monkeypatch.setattr("torch.cuda.is_available", boom)
    assert {c["name"]: c for c in doctor.run_checks(smoke=False, offline=True)}["device"][
        "status"
    ] == "warn"


def test_smoke_check_outcomes(monkeypatch):
    def writes(argv):
        out = argv[argv.index("--out") + 1]
        import pathlib

        pathlib.Path(out).mkdir(parents=True)
        (pathlib.Path(out) / "leaderboard.json").write_text("{}")
        return 0

    monkeypatch.setattr(cli, "main", writes)
    assert doctor.check_smoke()["status"] == "ok"
    monkeypatch.setattr(cli, "main", lambda argv: 5)
    r = doctor.check_smoke()
    assert r["status"] == "fail" and "exit 5" in r["detail"]

    def stops(argv):
        raise CliError("no luck", 3)

    monkeypatch.setattr(cli, "main", stops)
    assert "no luck" in doctor.check_smoke()["detail"]

    def crashes(argv):
        raise RuntimeError("kaput")

    monkeypatch.setattr(cli, "main", crashes)
    assert "RuntimeError: kaput" in doctor.check_smoke()["detail"]


# ------------------------------------------------------------------ misc commands
def test_colab_status_exit_code_when_not_installed(capsys, monkeypatch, tmp_path):
    from dlnet import colab

    monkeypatch.setattr(colab, "binary", lambda: None)
    monkeypatch.setenv("DLNET_COLAB_BIN", "")
    rc, out, _ = _run(capsys, "colab", "status", "--json", "--workspace", str(tmp_path))
    assert rc == 1 and json.loads(out)["installed"] is False


def test_latex_json_and_paper_check_json(tabular_csv, tmp_path, capsys):
    out_dir = tmp_path / "run"
    assert (
        cli.main(
            [
                "design",
                "-d",
                str(tabular_csv),
                "-t",
                "y",
                "-b",
                "20s",
                "-k",
                "1",
                "-o",
                str(out_dir),
                *FAST,
            ]
        )
        == 0
    )
    capsys.readouterr()
    rc, out, _ = _run(capsys, "latex", str(out_dir), "--json")
    d = json.loads(out)
    assert rc == 0 and d["path"].endswith("results.tex") and "\\begin" in d["tex"]
    rc, out, _ = _run(capsys, "latex", str(out_dir))
    assert rc == 0 and "\\begin" in out
    rc, out, _ = _run(capsys, "notebook", str(out_dir), "--data", str(tabular_csv), "--target", "y")
    assert rc == 0 and (out_dir / "baselines.ipynb").exists()


def test_main_module_prints_cli_error_once(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["paper", "check"])
    assert e.value.code == 2 and capsys.readouterr().err.count("dlnet: error:") == 1


def test_cli_schema_lists_an_alias_once(monkeypatch):
    ap = argparse.ArgumentParser(prog="x")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("real", aliases=["alias"], help="a command with an alias")
    monkeypatch.setattr(cli_schema, "_parser", lambda: ap)
    assert [c["name"] for c in cli_schema.commands()] == ["real"]
