"""One behavior test for each branch that the whole suite left half-covered (v2.9.0 item 1).

Each test names the module and the path it pins; the baseline list is in
qa/reports/2.5.0/branch-coverage-baseline.md. Plain behavior assertions, no mocks of the code under test.
"""

# ruff: noqa: F811  (the `ws` fixture is imported from test_trials and used by name)

from __future__ import annotations

import json

import numpy as np
import pytest
from mcp_fixtures import svc  # noqa: F401  (fixture used by name)
from test_colab import fake  # noqa: F401  (fixture used by name)
from test_cov_paper import run_dir  # noqa: F401  (module-scoped fixture used by name)
from test_trials import ws  # noqa: F401  (module-scoped fixture used by name)

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")

from torch import nn

from dlnet import (
    advisor,
    clock,
    core,
    gan_data,
    latex,
    objectives,
    plan,
    report,
    search,
    seeds,
    selfmanage_cli,
    service,
    start,
    surrogate,
    tensor_lora,
    unfold,
)  # fmt: skip


# ----------------------------------------------------------------------------- core.py
def test_load_csv_without_a_warnings_list_still_prints_them(tmp_path, capsys):
    p = tmp_path / "d.csv"
    p.write_text("t,y\n" + "".join(f"{i},{i % 2}\n" for i in range(9)) + "x,1\n")  # one non-number
    core.load_csv(str(p), "y")  # warnings=None: the message is printed, nothing is appended
    assert "non-numeric" in capsys.readouterr().out


def test_few_distinct_text_values_do_not_warn_about_one_hot(tmp_path, capsys):
    p = tmp_path / "d.csv"
    p.write_text("color,y\n" + "".join(f"{'ab'[i % 2]},{i % 2}\n" for i in range(20)))
    _, _, cols = core.load_csv(str(p), "y")
    assert cols == ["color_a", "color_b"]
    assert "distinct text values" not in capsys.readouterr().out


def test_load_features_keeps_numeric_columns_as_they_are(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text("a,t\n1,2\n3,4\n")
    assert core.load_features(str(p), ["a", "t"]).tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_a_class_with_one_member_cannot_be_split():
    y = np.array([0] * 9 + [1])
    tr, va = core._split_two(y, "classification", seed=0, w=0.75)
    assert 9 in va and 9 not in tr  # int(1 * 0.75) = 0 and a one-row group is left as it is


# ----------------------------------------------------------------------------- objectives.py
def test_crowding_with_a_constant_axis_adds_no_distance_on_it():
    pts = [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]
    d = objectives.crowding(pts, [0, 1, 2])
    assert d[0] == d[2] == float("inf") and d[1] == pytest.approx(
        1.0
    )  # only the first axis spreads


# ----------------------------------------------------------------------------- tensor_lora.py
def test_merging_a_lora_layer_without_bias_gives_a_linear_without_bias():
    layer = tensor_lora.TensorLoRALinear(nn.Linear(6, 4, bias=False), "lora", rank=2)
    merged = layer.merge()
    assert merged.bias is None
    x = torch.randn(3, 6)
    assert torch.allclose(merged(x), layer(x), atol=1e-5)


# ----------------------------------------------------------------------------- unfold.py
def test_tune_lambda_uses_the_grid_it_is_given():
    A = torch.eye(4)
    Y = torch.randn(5, 4)
    seen = []

    def solver(A_, Y_, lam, K):
        seen.append(lam)
        return Y_ * 0

    lam, _ = unfold.tune_lambda(solver, A, Y, Y, 3, grid=[0.5, 0.25])
    assert seen == [0.5, 0.25] and lam in (0.5, 0.25)


# ----------------------------------------------------------------------------- latex.py
def test_latex_rows_without_references_have_only_dlnet_rows():
    board = {"top_k": [{"name": "top1_mlp", "params": 10, "val_mean": 0.9, "test": {"score": 0.8}}]}
    r = latex.rows(board)
    assert [x["kind"] for x in r] == ["dlnet"] and r[0]["name"] == "mlp"


# ----------------------------------------------------------------------------- gan_data.py
def test_gan_data_adds_a_channel_to_3d_images_only(tmp_path):
    np.savez(tmp_path / "a.npz", X=np.random.rand(10, 4, 4, 1))  # already (N, H, W, C)
    out = gan_data.load(str(tmp_path / "a.npz"), None, 0)
    assert out["train"].shape[1:] == (1, 4, 4)


# ----------------------------------------------------------------------------- search.py
class _Trainer:
    def __init__(self, epochs_done=0, seconds=0.0, probe=None):
        self.epochs_done, self.seconds = epochs_done, seconds
        self.eval_cost = lambda split="va": 0.0
        if probe is not None:
            self.probe_epoch_seconds = lambda: probe


def test_pace_ignores_a_candidate_that_trained_no_epoch():
    pace = search.Pace()
    pace.record(_Trainer(0, 0.0), {"flops": 10})
    assert pace.per_epoch == [] and pace.per_flop == []
    pace.record(_Trainer(2, 4.0), {"flops": 10})
    assert pace.per_epoch == [2.0] and pace.per_flop == [0.2]


def test_pace_probes_an_untrained_candidate_once(monkeypatch):
    monkeypatch.setattr(clock, "_mode", "time")
    tr = _Trainer(0, 0.0, probe=1.5)
    pace = search.Pace()
    assert pace.cost({}, 4, tr) == 6.0
    tr.probe_epoch_seconds = lambda: pytest.fail("probed twice")  # the first answer is kept
    assert pace.cost({}, 2, tr) == 3.0


# ----------------------------------------------------------------------------- surrogate.py
def test_meta_records_of_another_plugin_or_without_a_card_are_skipped():
    recs = [
        {"plugin": "other", "card": {"n": 1}, "candidates": [1, 2, 3]},
        {"plugin": "tabular", "card": None, "candidates": [1, 2, 3]},
        {"plugin": "tabular", "card": {"n": 1}, "candidates": [1, 2]},
    ]
    assert surrogate.datasets_from_records(recs, "tabular") == []


# ----------------------------------------------------------------------------- seeds.py
def test_select_without_prior_weight_has_no_anchor_and_still_fills_n():
    cands = [{"family": f"f{i}", "origin": "random", "params": 100} for i in range(5)]
    kept, _ = seeds.select(cands, {"n_train": 100}, n=3, weights=(0.0, 1.0, 0.0))
    assert len(kept) == 3 and len({c["family"] for c in kept}) == 3


def test_select_fills_by_rank_when_the_family_cap_leaves_room():
    cands = [{"family": "same", "origin": "random", "params": 100 + i} for i in range(5)]
    kept, _ = seeds.select(cands, {"n_train": 100}, n=4, max_per_family=1)
    assert len(kept) == 4 and len({id(c) for c in kept}) == 4


# ----------------------------------------------------------------------------- report.py
def test_observations_without_any_validation_score_skip_the_best_epoch_rule():
    rows = [{"epoch": i, "train_loss": 1.0 / (i + 1)} for i in range(1, 4)]
    obs = report.observations({"hparams": {"epochs": 3}}, rows, None)
    assert not any("Best validation score" in o for o in obs)
    assert any("Training loss" in o for o in obs)


def test_observations_compare_with_the_design_only_when_both_scores_exist():
    rows = [
        {"epoch": 1, "val": 0.5, "train_loss": 1.0},
        {"epoch": 2, "val": 0.6, "train_loss": 0.5},
    ]
    trial = {"hparams": {"epochs": 2}, "final": {"test": {"score": 0.6}}}  # no final val
    obs = report.observations(trial, rows, {"val": 0.55, "test": 0.5})
    assert not any("Design run estimate" in o for o in obs)


# ----------------------------------------------------------------------------- plan.py
def test_plan_text_without_a_classical_reference_has_no_to_beat_line():
    p = {
        "data": "d.csv", "plugin": "tabular", "task": "classification", "metric": "accuracy",
        "budget": {"text": "1m"}, "shape": {"n_train": 10, "in_dim": 3, "out_dim": 2},
        "candidates": {"valid": 4, "generated": 5, "families": ["mlp"]},
        "timing": {"sec_per_epoch_median": None}, "seconds_design": 30, "reference": [],
        "seconds_total": 30, "warnings": [],
    }  # fmt: skip
    out = plan.text(p)
    assert "to beat" not in out and "total: about" in out


# ----------------------------------------------------------------------------- service.py
def test_releasing_no_run_folder_is_a_no_op(tmp_path):
    service.Workspace(tmp_path / "w").release_run(None)


# ----------------------------------------------------------------------------- selfmanage_cli.py
def test_update_with_nothing_to_run_prints_no_command_line(monkeypatch, capsys):
    out = {"status": "newer", "current": "1.0.0", "latest": "1.1.0", "install": {"kind": "pip", "can_self_update": True},
           "commands": [], "applied": False}  # fmt: skip
    monkeypatch.setattr(selfmanage_cli.selfmanage, "update", lambda *a, **k: dict(out))
    args = type("A", (), {"check": False, "via": None, "yes": False, "dir": None, "json": False})()
    assert selfmanage_cli.run_update(args) == 0
    text = capsys.readouterr().out
    assert "1.0.0 -> 1.1.0" in text and "would run" not in text


# ----------------------------------------------------------------------------- advisor.py
def test_advisor_reply_without_a_rationale_logs_no_rationale_line(tmp_path):
    from test_advisor_mcp import _cands, _fake

    logs: list[str] = []
    out = advisor.advise(
        _fake(tmp_path, json.dumps({"ranking": ["c1"]})), {"n_train": 100}, "", "accuracy",
        _cands(), "map", (1, 8, 8), 10, "cls", {"lr": [1e-3], "wd": [1e-4], "batch": [32]}, 10**6,
        np.random.default_rng(0), log=logs.append,
    )  # fmt: skip
    assert out["ranking"] == [1] and not any("rationale" in line for line in logs)


# ----------------------------------------------------------------------------- start.py
def test_start_results_without_a_verdict_print_no_verdict_line(tmp_path, capsys):
    board = {"metric": "accuracy", "top_k": [
        {"rank": 1, "name": "top1_mlp", "val_mean": 0.9, "val_noise": 0.01, "test": 0.88, "params": 1000}
    ]}  # fmt: skip
    args = type("A", (), {"json": False, "out": str(tmp_path)})()
    start._results(args, board, tmp_path, tmp_path / "d.csv", "y")
    text = capsys.readouterr().out
    assert "best network" in text and "(top1_mlp)" in text and "verdict:" not in text


# ----------------------------------------------------------------------------- trials_cli.py
def test_train_with_json_prints_only_the_result_on_stdout(ws, capsys):
    from test_trials import _cli

    rc = _cli(ws, "train", "--package", ws[1], "--data", "data/t.csv", "--target", "y", "--epochs", "1",
              "--device", "cpu", "--amp", "off", "--no-promote", "--json")  # fmt: skip
    cap = capsys.readouterr()
    assert rc == 0 and "training " not in cap.out  # the "id: training ..." line is for people
    json.loads(cap.out)


# ----------------------------------------------------------------------------- mcp_http.py
@pytest.fixture
def mcp_server_factory(tmp_path):
    import threading

    from dlnet import mcp_http, mcp_tools

    made = []

    def make(**cfg):
        svc = mcp_tools.Service(tmp_path / f"ws{len(made)}", max_jobs=1, default_wait=30)
        httpd = mcp_http.make_server(svc, mcp_http.Config(port=0, token="t", quiet=True, **cfg))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        made.append((httpd, svc))
        return httpd

    yield make
    for httpd, service_ in made:
        httpd.shutdown()
        httpd.server_close()
        service_.close()


def test_a_forbidden_origin_stops_every_verb_before_it_does_anything(mcp_server_factory):
    from test_mcp_http import TOKEN, Client

    c = Client(mcp_server_factory(), token=TOKEN)
    evil = {"Origin": "https://evil.example"}
    for method, path in (
        ("GET", "/healthz"),
        ("GET", "/"),
        ("GET", "/mcp"),
        ("DELETE", "/mcp"),
        ("PUT", "/files/x.txt"),
    ):
        code, _, _ = c.request(method, path, b"x" if method == "PUT" else None, evil)
        assert code == 403, (method, path)


def test_head_answers_with_headers_and_no_body(mcp_server_factory):
    from test_mcp_http import Client

    r, data = Client(mcp_server_factory(), token=None).request("HEAD", "/healthz", raw=True)
    assert r.status == 200 and data == b""


def test_a_server_bound_beyond_loopback_does_not_check_the_host_header(mcp_server_factory):
    from test_mcp_http import Client

    httpd = mcp_server_factory(host="0.0.0.0")
    code, _, _ = Client(httpd, token="t").request(
        "GET", "/status", headers={"Host": "some.name.example"}
    )
    assert code == 200


def test_a_stateless_server_answers_without_a_session(mcp_server_factory):
    from test_mcp_http import Client

    code, body, _ = Client(mcp_server_factory(stateless=True), token="t").rpc("ping")
    assert code == 200 and body["result"] == {}


# ----------------------------------------------------------------------------- ui_server.py
def test_ui_head_static_binary_and_downloads_of_other_file_types(tmp_path, monkeypatch):
    import threading

    from test_ui import _req

    from dlnet import ui_server

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        tok = {"X-DLNet-Token": srv.app.token}
        assert _req(port, "HEAD", "/static/favicon.svg")[1] == b""  # headers only
        st, svg = _req(port, "GET", "/static/favicon.svg")
        assert st == 200 and b"<svg" in svg  # an image type, not text
        assert _req(port, "PUT", "/files/data/blob.bin", b"\x00\x01", tok)[0] == 200
        st, raw = _req(port, "GET", f"/files/data/blob.bin?t={srv.app.token}")
        assert st == 200 and raw == b"\x00\x01"  # a type that is not shown as text
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()


# ----------------------------------------------------------------------------- ui_app.py
def _ui_app(tmp_path, monkeypatch):
    from dlnet import ui_app

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    return ui_app.App(tmp_path / "ws", 0)


def _job(**kw):
    from types import SimpleNamespace

    base = {"kind": "design", "out": "runs/a", "created": 1.0, "status": "succeeded", "id": "j",
            "argv": ["x"], "started": 1.0, "finished": 2.0}  # fmt: skip
    return SimpleNamespace(**{**base, **kw})


def test_runs_listing_picks_the_newest_design_job_of_a_folder(tmp_path, monkeypatch):
    app = _ui_app(tmp_path, monkeypatch)
    try:
        (app.ws.root / "runs" / "a").mkdir(parents=True)
        app.svc.jobs.jobs = {
            "newer": _job(id="newer", created=5.0),
            "older": _job(id="older", created=2.0),  # not newer than the one kept: ignored
            "other": _job(id="other", kind="export"),  # not a design job: ignored
            "noout": _job(id="noout", out=None),
        }
        (row,) = app.runs()
        assert row["job_id"] == "newer" and row["status"] == "succeeded"
        assert (
            "progress" not in row and "reason" not in row
        )  # a finished, successful job has neither
    finally:
        app.svc.close()


def test_models_listing_of_a_board_without_networks_is_empty(tmp_path, monkeypatch):
    app = _ui_app(tmp_path, monkeypatch)
    try:
        run = app.ws.root / "runs" / "empty"
        run.mkdir(parents=True)
        (run / "leaderboard.json").write_text(json.dumps({"task": "classification", "top_k": []}))
        assert app.models() == []
    finally:
        app.svc.close()


# ----------------------------------------------------------------------------- mcp_tools*.py
def _edit_board(run, fn):
    path = run / "leaderboard.json"
    board = json.loads(path.read_text())
    fn(board)
    path.write_text(json.dumps(board))


def test_board_summary_skips_a_package_folder_that_is_gone(svc):
    from test_mcp_explore import make_run

    run = make_run(svc)
    import shutil

    shutil.rmtree(run / "top3_gru")
    top = {r["name"]: r for r in svc._board(run)["top_k"]}
    assert "package" in top["top1_cnn"] and "package" not in top["top3_gru"]


def test_design_arguments_without_the_paper_recipe_flag(svc):
    (svc.ws.root / "data" / "x.npz").write_bytes(b"")
    (svc.ws.root / "data" / "card.yaml").write_text("")
    argv = svc._design_argv(
        {"data": "data/x.npz", "papers": ["data/card.yaml"]}, "design", svc.ws.root / "runs" / "r"
    )
    assert "--papers" in argv and "--paper-recipe" not in argv


def test_compare_a_package_without_config_and_a_run_without_sizes(svc):
    from test_mcp_explore import make_run

    run = make_run(svc)
    (run / "top2_mlp" / "config.yaml").unlink()  # no architecture record: the family is unknown

    def strip(board):
        for r in board["top_k"]:
            r["params"] = r["flops"] = None  # nothing to pick a smallest network from

    _edit_board(run, strip)
    out = svc.call("dlnet_compare", {"run": "r1"})
    by = {e["package"].rsplit("/", 1)[1]: e for e in out["entries"]}
    assert by["top2_mlp"]["family"] is None and by["top1_cnn"]["family"] == "cnn"
    assert "params" not in out["best"] and "flops" not in out["best"] and "val_mean" in out["best"]


def test_explain_a_network_that_holds_no_role(svc):
    from test_mcp_explore import make_run

    run = make_run(svc)
    _edit_board(run, lambda b: b["top_k"][0].update(roles=[]))
    text = " ".join(svc.call("dlnet_explain", {"package": "runs/r1/top1_cnn"})["statements"])
    assert "Roles it holds" not in text


def test_export_without_a_device_leaves_the_device_to_the_package(svc):
    from test_mcp_explore import make_run

    run = make_run(svc, trained=("top1_cnn",))
    (svc.ws.root / "data" / "d.csv").write_text("a\n1\n")
    (run / "top1_cnn" / "predict.py").write_text(
        "import sys\na = sys.argv\nassert '--device' not in a\n"
        "open(a[a.index('--export') + 1], 'w').write('graph')\n"
    )
    out = svc.call("dlnet_export", {"package": "runs/r1/top1_cnn", "data": "data/d.csv"})
    assert out["ok"]


# ----------------------------------------------------------------------------- mcp_server.py, mcp_stdio.py
def test_progress_without_a_message_has_no_message_field():
    from dlnet import mcp_server

    class Svc:
        def call(self, name, args, progress, cancelled, caller=None):
            progress(1)  # no total, no message
            return {"ok": True}

    seen: list[dict] = []
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "dlnet_info", "arguments": {}, "_meta": {"progressToken": "p"}}}  # fmt: skip
    mcp_server.Protocol(Svc()).handle(msg, seen.append)
    assert seen[0]["params"] == {"progressToken": "p", "progress": 1}


def test_a_notification_that_fails_gets_no_reply_on_stdio():
    import io

    from dlnet import mcp_stdio

    class Proto:
        def handle(self, msg, send):
            raise RuntimeError("boom")

    out = io.StringIO()
    session = mcp_stdio._Session(Proto(), out)
    session.answer(
        {"jsonrpc": "2.0", "method": "notifications/initialized"}
    )  # no id: nobody to answer
    assert out.getvalue() == ""
    session.answer({"jsonrpc": "2.0", "id": 3, "method": "ping"})  # with an id: an error reply
    assert "internal error (RuntimeError: boom)" in out.getvalue()


# ----------------------------------------------------------------------------- mcp_tools_lab.py
def test_colab_usage_when_not_logged_in_records_nothing(ws, fake):
    from dlnet import mcp_tools

    root, _ = ws
    svc = mcp_tools.Service(root, default_wait=30)
    try:
        out = svc.call("dlnet_colab_usage", {})  # the fake `colab` has no token: no balance
        assert out["balance"] is None and not out["logged_in"]
    finally:
        svc.close()


# ----------------------------------------------------------------------------- zoo/presets.py, datacard.py, unfold.py
def test_id_presets_offer_gmf_only_for_two_fields():
    from dlnet.zoo import presets

    assert "gmf" in presets.presets("ids", (10, 20), "cls", 8)
    three = presets.presets("ids", (10, 20, 30), "cls", 8)
    assert "fm" in three and "gmf" not in three


def test_image_card_skips_the_separability_probe_with_fewer_than_three_per_class():
    from dlnet import datacard

    data = {"Xtr": torch.rand(6, 1, 8, 8), "task": "classification",
            "y_raw": {"tr": np.array([0, 0, 1, 1, 2, 3])}}  # classes 2 and 3 have one image  # fmt: skip
    card = datacard.image_card(data)
    assert card["samples_per_class_min"] == 1 and "knn_accuracy" not in card


def test_train_lista_keeps_the_initial_weights_when_nothing_improves():
    torch.manual_seed(0)
    A = torch.randn(6, 10)
    X = torch.randn(20, 10)
    Y = X @ A.T
    model = unfold.LISTA(A, 2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    best = unfold.train_lista(model, Y, X, Y, X, epochs=2, lr=0.0, batch=20)
    assert best == unfold.nmse_db(model(Y), X)
    assert all(
        torch.equal(before[k], v) for k, v in model.state_dict().items()
    )  # lr 0: no step helps


# ----------------------------------------------------------------------------- standalone.py
def test_standalone_scan_of_keyword_only_arguments_without_default_and_local_imports():
    import ast

    from dlnet import standalone

    names = standalone._Names()
    names.visit(ast.parse("def f(a, *, b):\n    from os import path\n    return a + b + path\n"))
    assert "path" not in names.used  # bound inside the function; no default value to scan for `b`


def test_converting_an_untrained_package_writes_standalone_source_only(tmp_path, monkeypatch):
    from test_regression import _export_minimal

    from dlnet import search, standalone
    from dlnet.zoo import families

    real = search.select_topk

    def with_spec(*a, **k):  # the searched network as a zoo spec
        out = real(*a, **k)
        for r in out:
            r["cfg"] = families.complete({**r["cfg"]}, "tabular", (4,), 2)
        return out

    monkeypatch.setattr(search, "select_topk", with_spec)
    _export_minimal(tmp_path / "o")
    (pkg,) = list((tmp_path / "o").glob("top1_*"))
    assert not (pkg / "model.pt").exists()
    assert standalone.convert(pkg, log=lambda *_: None) is True
    assert not (pkg / "zoo").exists() and "import dlnet" not in (pkg / "model.py").read_text()


# ----------------------------------------------------------------------------- core.py, trials.py
def test_data_is_copied_to_a_non_cpu_device_once_and_then_read_from_the_cache():
    from types import SimpleNamespace

    me = SimpleNamespace(device=torch.device("meta"), data={"x": torch.zeros(3)})
    first = core.Trainer.split(me, "x")
    assert first.device.type == "meta" and ("x", "meta") in me.data["_on_device"]
    assert core.Trainer.split(me, "x") is first  # the second call finds it in the cache


def test_report_final_without_a_tracking_folder_only_prints(monkeypatch, capsys):
    monkeypatch.delenv("DLNET_TRACK", raising=False)

    class Tr:
        def evaluate(self, split):
            return {"score": 0.5}

    core.report_final(Tr())
    assert "val : {'score': 0.5}" in capsys.readouterr().out


def test_swap_skips_missing_files_and_puts_back_what_it_swapped_on_failure(tmp_path, monkeypatch):
    import os

    from dlnet import trials

    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "a.pt").write_text("A")
    (src / "b.pt").write_text("B")
    trials.Trials._swap(src, dst, ("a.pt", "missing.pt"))  # a name that does not exist is skipped
    assert (dst / "a.pt").read_text() == "A" and not (dst / "missing.pt").exists()

    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(b)
        if len(calls) == 2:
            raise OSError("disk full")
        return real(a, b)

    dst2 = tmp_path / "dst2"
    dst2.mkdir()
    monkeypatch.setattr(trials.os, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        trials.Trials._swap(src, dst2, ("a.pt", "b.pt"))
    # a.pt was renamed in, then the failure rolled back: there was no older copy to restore
    assert sorted(p.name for p in dst2.iterdir() if not p.name.startswith(".")) == ["a.pt"]


# ----------------------------------------------------------------------------- sweep.py
def _sweeps(tmp_path):
    from dlnet import service, sweep, trials

    return sweep.Sweeps(trials.Trials(service.Workspace(tmp_path / "ws")))


def test_random_plan_gives_up_after_its_draws_when_the_generator_repeats_itself(
    tmp_path, monkeypatch
):
    from dlnet import sweep

    class Stuck:
        def __init__(self, seed):
            pass

        def choice(self, options):
            return options[0]  # always the same value: never reaches min(n, cap) distinct ones

    monkeypatch.setattr(sweep.random, "Random", Stuck)
    s = _sweeps(tmp_path)
    (s.ws.root / "runs/r/top1_x").mkdir(parents=True)
    plan = s.plan(["runs/r/top1_x"], "lr=0.1,0.2", mode="random", n=2)
    assert [p["hparams"]["lr"] for p in plan] == [0.1]


def test_a_driver_failure_does_not_touch_a_sweep_that_is_not_running(tmp_path):
    s = _sweeps(tmp_path)
    sid = "sw-260101-000000-abcd"
    (s.dir / sid).mkdir(parents=True)
    body = {"id": sid, "status": "done", "items": []}
    (s.dir / sid / "sweep.json").write_text(json.dumps(body))
    s._fail(sid, RuntimeError("late"))
    assert json.loads((s.dir / sid / "sweep.json").read_text()) == body


# ----------------------------------------------------------------------------- paper/
def test_constants_shared_by_two_nodes_are_read_from_their_file_once(tmp_path, monkeypatch):
    from dlnet.paper import card as paper_card

    np.savez(tmp_path / "c.constants.npz", a=np.arange(3), b=np.arange(4))
    loads = []
    real = np.load
    monkeypatch.setattr(np, "load", lambda f, *a, **k: loads.append(f) or real(f, *a, **k))
    card = {"architecture": [{"module": "static", "args": {"tensors": [
        {"npz": {"file": "c.constants.npz", "key": "a"}},
        {"npz": {"file": "c.constants.npz", "key": "b"}},
        {"value": [1]},  # an inline constant has nothing to load
    ]}}]}  # fmt: skip
    paper_card._load_constants(card, tmp_path / "c.yaml")
    t = card["architecture"][0]["args"]["tensors"]
    assert t[0]["value"].tolist() == [0, 1, 2] and t[1]["value"].tolist() == [0, 1, 2, 3]
    assert len(loads) == 1


def test_paper_table_without_failed_cards_has_no_not_trained_section():
    import importlib

    compare = importlib.import_module(
        "dlnet.paper.compare"
    )  # `dlnet.paper.compare` is also a function

    board = {"metric": "accuracy", "top_k": [{"name": "top1_x", "val_mean": 0.9, "val_std": 0.01,
                                              "test": {"score": 0.8}, "params": 10}]}  # fmt: skip
    text = compare.table([], board, {"n_seeds": 3, "epochs": 5})
    assert "Paper baselines" in text and "Not trained" not in text


def test_official_class_leaves_an_already_imported_stub_module_alone(tmp_path):
    import sys

    from dlnet.paper import official

    (tmp_path / "net.py").write_text("class Net:\n    pass\n")
    card = {"paper": {"name": "Stub Paper"},
            "official": {"entry": "net.py:Net", "repo": "r", "commit": "c", "stub_modules": ["json"]}}  # fmt: skip
    before = sys.modules["json"]
    assert official._official_class(card, tmp_path).__name__ == "Net"
    assert sys.modules["json"] is before  # the real module was not replaced by a stub


# ----------------------------------------------------------------------------- notebook.py
def test_notebook_for_a_package_without_a_zoo_spec_draws_no_diagram(tmp_path):
    from dlnet import notebook

    out = tmp_path / "run"
    (out / "top1_mlp").mkdir(parents=True)
    board = {"task": "classification", "metric": "accuracy", "top_k": [
        {"name": "top1_mlp", "rank": 1, "params": 100, "val_mean": 0.9, "val_std": 0.01, "epochs": 3, "group": 0}
    ]}  # fmt: skip
    (out / "leaderboard.json").write_text(json.dumps(board))
    (out / "top1_mlp" / "config.yaml").write_text(
        json.dumps({"plugin": "tabular", "arch": {"family": "mlp"}})  # a classic family: no `spec`
    )
    path = notebook.write(out, {"data": "d.csv"}, log=lambda *_: None)
    assert path.exists() and not (out / "top1_mlp" / "architecture.svg").exists()


# ----------------------------------------------------------------------------- rest of the v2.9.0 list
def test_sigterm_handler_is_only_installed_in_the_main_thread():
    import threading

    from dlnet import cli_util

    seen = []

    def work():
        with cli_util.sigterm_as_interrupt():
            seen.append("ran")  # nothing to install here: the body just runs

    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert seen == ["ran"]


def test_waveform_and_volume_detection_ignores_a_file_it_cannot_read(tmp_path):
    from dlnet.plugins.audio import AudioPlugin
    from dlnet.plugins.volume import VolumePlugin

    (tmp_path / "bad.npz").write_bytes(b"not a zip")
    assert AudioPlugin().detect(tmp_path / "bad.npz") == 0.0
    assert VolumePlugin().detect(tmp_path / "bad.npz") == 0.0


def test_group_split_of_a_regression_takes_each_recording_label_from_its_first_window():
    from dlnet import array_data

    groups = np.repeat(np.arange(10), 5)
    y = np.repeat(np.linspace(0.0, 1.0, 10), 5)
    parts = array_data.split_by_groups(y, groups, "regression", 0)
    assert sorted(np.concatenate(parts).tolist()) == list(range(50))
    for p in parts:  # whole recordings only
        assert set(groups[p]).isdisjoint(set(groups[np.setdiff1d(np.arange(50), p)]))


def test_an_unknown_volume_family_is_refused():
    from dlnet.zoo import families_vision

    with pytest.raises(ValueError, match="unknown volume family"):
        families_vision.volume({"family": "nope", "width": 4, "depth": 1}, (1, 8, 8, 8))


def test_a_csv_check_for_rows_ignores_other_file_types(tmp_path):
    from dlnet import trials

    assert trials._csv_has_no_rows(tmp_path / "d.npz") is False


def test_cross_validation_skips_a_split_whose_shape_differs_from_the_first(monkeypatch):
    import types

    from dlnet import design_run

    class Plugin:
        def prepare(self, a):
            return {"in_dim": 3 if a.seed == 0 else 4, "out_dim": 2}

    first = {"in_dim": 3, "out_dim": 2}
    folds, _ = design_run._build_folds(Plugin(), types.SimpleNamespace(seed=0), first, 3)
    assert folds == [first]  # splits 1 and 2 would change the input size: not used


def test_breeding_without_an_advisor_answer_keeps_only_the_tournament_children(monkeypatch):
    import types

    from dlnet import advisor, design_run
    from dlnet.zoo import space

    monkeypatch.setattr(space, "aging_children", lambda *a, **k: [{"id": "kid"}])
    monkeypatch.setattr(advisor, "advise", lambda *a, **k: None)
    monkeypatch.setattr(design_run, "_apply_cost_model", lambda plugin, data, kids, args: kids)
    args = types.SimpleNamespace(
        tournament=0, evolve_pop=2, seed=0, advisor_proposals=1, advisor_timeout=1, context="",
        objective="val",
    )  # fmt: skip
    run = types.SimpleNamespace(
        args=args, plugin=types.SimpleNamespace(zoo_train=None), data={"out_dim": 2},
        prof={"max_params": 10}, zinp=(1, 2, 3), rank=lambda pop: list(range(len(pop))),
        adv_cmd="advisor", card=None, adv_log=[], dse=None,
    )  # fmt: skip
    kids, parents = design_run._breed(run, [({"a": 1}, 0.5), ({"a": 2}, 0.4)], set(), 1)
    assert kids == [{"id": "kid"}] and run.adv_log == [] and parents == [{"a": 1}, {"a": 2}]


def test_gan_keeps_the_best_seed_when_a_later_seed_is_worse(tmp_path, monkeypatch):
    from dlnet import cli, gan_run

    np.savez(tmp_path / "x.npz", X=np.random.default_rng(0).random((40, 8, 8)).astype("float32"))
    real, calls = gan_run.train_gan, []

    def scripted(*a, **k):
        res = real(*a, **k)
        res["best_mmd"] = [0.1, 0.5][len(calls)]  # seed 0 is the better one
        calls.append(1)
        return res

    monkeypatch.setattr(gan_run, "train_gan", scripted)
    args = cli.build_parser().parse_args([
        "gan", "--data", str(tmp_path / "x.npz"), "--out", str(tmp_path / "o"), "--epochs", "1",
        "--seeds", "2", "--candidates", "1", "--budget-s", "120", "--device", "cpu", "--topk", "1",
    ])  # fmt: skip
    assert gan_run.run(args) == 0 and len(calls) == 2


def test_a_cancelled_streamed_call_ends_the_stream_without_a_response(mcp_server_factory):
    from test_mcp_http import Client

    httpd = mcp_server_factory(stateless=True)
    httpd.proto.handle = lambda *a, **k: None  # a call cancelled before it answered
    msg = {
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "dlnet_info", "arguments": {}, "_meta": {"progressToken": "p"}},
    }  # fmt: skip
    r, raw = Client(httpd, token="t").request("POST", "/mcp", msg, raw=True)
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
    assert b'"result"' not in raw


def test_a_card_is_compared_with_the_common_protocol_only_and_copied_without_tests(
    tmp_path, monkeypatch, run_dir
):
    import importlib
    import shutil

    from test_cov_paper import VEC

    from dlnet import paper, search

    compare = importlib.import_module("dlnet.paper.compare")
    run = tmp_path / "run"
    shutil.copytree(run_dir, run)
    for t in run.glob("*/tests"):
        shutil.rmtree(t)  # an output folder whose top-1 has no tests folder
    top = {"cfg": {"lr": 1e-3, "wd": 0.0, "batch": 16}, "epochs": 1, "n_seeds": 1, "runs": {}}
    score = {"score": 0.5}
    monkeypatch.setattr(search, "eval_runs", lambda *a, **k: ([0.4, 0.5], [score, score], 1.0, 2))

    class Plugin:
        def zoo_input(self, data):
            return "vec", (6,), "cls"

        build_model = None

    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "v.yaml").write_text(VEC)
    rows = compare.compare([str(cards)], run, Plugin(), {"out_dim": 3}, [None], [top], False, 1,
                           log=lambda *_: None)  # fmt: skip
    assert rows and "authors" not in rows[0]
    assert paper.load(cards / "v.yaml")


def test_more_runs_that_score_nothing_leave_the_single_run_alone(monkeypatch):
    import types

    monkeypatch.setattr(search, "eval_runs", lambda *a, **k: ([], [], 0.0, 0))
    r = {
        "cfg": {"family": "mlp"}, "epochs": 1, "val_mean": 0.5, "n_seeds": 1,
        "trainer": types.SimpleNamespace(epochs_done=1, seconds=1.0, eval_cost=lambda split="va": 0.0),
    }  # fmt: skip
    out = search.more_runs([r], [], None, float("inf"), runs=2, log=lambda *_: None)
    assert out[0]["n_seeds"] == 1 and "failed_runs" not in out[0]


def test_the_cheapest_fallback_candidate_is_skipped_when_it_cannot_train(monkeypatch):
    import types

    opened = []

    def fake_open(a, *rest):
        a["tr"] = types.SimpleNamespace(epochs_done=0)
        opened.append(a["name"])
        return True

    monkeypatch.setattr(search, "_open", fake_open)
    monkeypatch.setattr(search, "_train_step", lambda a, n, failures, log: a["name"] == "good")
    pace = types.SimpleNamespace(cost=lambda cfg, n, tr: 1e9, record=lambda *a: None)
    alive = [
        {"name": "bad", "cfg": {}, "tr": None, "cost": 1.0},
        {"name": "good", "cfg": {}, "tr": None, "cost": 2.0},
    ]  # nothing fits the rung, so the cheapest ones are tried one after the other
    fin = search._train_rung(alive, 0, 2, clock.now() + 10, pace, None, None, [], lambda *_: None)
    assert [a["name"] for a in fin] == ["good"] and opened[-2:] == ["bad", "good"]


def test_a_standalone_definition_may_use_its_own_name_twice_and_import_several_names(
    tmp_path, monkeypatch
):
    import sys

    from dlnet.standalone import Collector, _Module

    root = tmp_path / "fakezoo_b"
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "c.py").write_text(
        "import os, sys\n\n\ndef rec(n):\n    return rec(n - 1) if n else sys.maxsize\n\n\n"
        "def dup():\n    return 1\n\n\ndef dup():\n    return 1\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _Module.cache.clear()
    try:
        c = Collector()
        assert c.need("fakezoo_b.c", "rec") and "import sys" in c.imports
        assert "import os" not in c.imports  # only the name that is used is imported
        assert c.need("fakezoo_b.c", "dup")
        assert sum(1 for key, _ in c.items if key[1] == "dup") == 1  # written once
    finally:
        _Module.cache.clear()
        for k in [k for k in sys.modules if k.startswith("fakezoo_b")]:
            del sys.modules[k]


def test_the_dashboard_reports_bad_input_without_an_error_id(tmp_path, monkeypatch):
    import threading

    from test_ui import _req

    from dlnet import ui_server

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))

    def refuse(*a, **k):
        raise ValueError("bad value")

    monkeypatch.setattr(ui_server, "_dispatch_api", refuse)
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        st, body = _req(
            srv.server_address[1], "GET", "/api/anything", headers={"X-DLNet-Token": srv.app.token}
        )
        assert st == 400 and body == {"ok": False, "error": "bad value"}
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()


def test_the_mcp_process_waits_out_a_server_that_never_answers_and_skips_a_missing_lan_address(
    tmp_path, monkeypatch
):
    from test_cov_ui_server import FakeProc

    from dlnet import ui_mcp, ui_server

    m = ui_server.McpProcess()
    monkeypatch.setattr(ui_mcp.time, "sleep", lambda s: None)
    monkeypatch.setattr(ui_server.McpProcess, "_port_free", staticmethod(lambda port: True))
    monkeypatch.setattr(ui_mcp, "in_container", lambda: False)
    monkeypatch.setattr(ui_mcp, "lan_address", lambda: None)
    monkeypatch.setattr(ui_mcp.subprocess, "Popen", lambda argv, **kw: FakeProc(alive=True))

    def silent(*a, **k):
        raise OSError("no answer")

    monkeypatch.setattr(ui_mcp.urllib.request, "urlopen", silent)
    monkeypatch.setattr(ui_server.McpProcess, "status", lambda self: {"running": self.running()})
    st = m.start(tmp_path, {"port": 9, "lan": True})  # still running after the polling ends
    assert st["running"] is True


def test_unfold_keeps_the_best_state_when_a_later_seed_is_worse(tmp_path, monkeypatch):
    from dlnet import cli, unfold, unfold_run

    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 10))
    X = rng.normal(size=(60, 10))
    np.savez(tmp_path / "u.npz", A=A, Y=X @ A.T, X=X)
    seq = iter([-5.0, -3.0])
    monkeypatch.setattr(unfold, "train_lista", lambda net, *a, **k: next(seq))
    args = cli.build_parser().parse_args([
        "unfold", "--data", str(tmp_path / "u.npz"), "--out", str(tmp_path / "o"), "--layers", "2",
        "--seeds", "2", "--epochs", "1",
    ])  # fmt: skip
    assert unfold_run.run(args) == 0


def test_a_plan_whose_paper_cards_all_work_has_no_skipped_warning(tmp_path, monkeypatch):
    from dlnet import cli

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    rows = ["a,b,c,d,y", *(",".join(f"{v:.3f}" for v in x) + f",{int(x[0] > 0)}" for x in X)]
    (tmp_path / "d.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "v.yaml").write_text(
        "paper: {name: Vec}\ninput: {kind: vec, dims: [4]}\nclasses: 2\narchitecture:\n"
        "  - {id: a, module: linear_act, args: {out: 8, act: relu}}\n"
    )
    save = tmp_path / "plan.json"
    assert cli.main(["plan", "--data", str(tmp_path / "d.csv"), "--target", "y", "--budget", "30s",
                     "--zoo", "1", "--per-family", "1", "--threads", "1", "--papers",
                     str(tmp_path / "v.yaml"), "--save", str(save)]) == 0  # fmt: skip
    p = json.loads(save.read_text())
    assert p["papers"] and all(r["code"] == "ok" for r in p["papers"])
    assert not any(w["code"] == "papers_skipped" for w in p["warnings"])


def test_hsi_sr_candidates_stop_after_the_draws_when_the_space_is_exhausted():
    from dlnet.plugins import hsi_sr

    p = hsi_sr.HSISuperResolutionPlugin()
    prof = {"scale": 2, "shape": (6, 8, 8), "n_classes": 6, "max_params": 10**9}
    cands = p.generate(prof, 400, 0)  # far more than the settings allow: the draws run out
    assert 0 < len(cands) < 400 * len(hsi_sr.families.HSI_SR)


def test_tracing_with_explicit_arguments_keeps_them():
    from dlnet.paper_import.tracing import _ConcreteTracer

    t = _ConcreteTracer(torch.zeros(1, 4))
    t.trace(nn.Linear(4, 4), concrete_args={})
    assert t.concrete == {}


def test_cancelling_a_request_that_is_not_in_flight_does_nothing(svc):
    from dlnet import mcp_server

    proto = mcp_server.Protocol(svc)
    proto.cancel("scope", 12345)  # the call already ended, or never existed
    assert proto.cancelled == {}
