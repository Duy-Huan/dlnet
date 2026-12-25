"""The tools that let an MCP-only agent explore designs: compare, explain, export, delete_run, the
paged / bounded outputs, chunked upload, resources and the train result file."""

from __future__ import annotations

import base64
import json
import sys

import mcp_fixtures
import pytest

from dlnet import core, inference, mcp_server, mcp_tools, service, trials

svc = mcp_fixtures.svc  # the shared fixture (tests/mcp_fixtures.py)
from dlnet.service import ServiceError


def nop(*a):
    return None


def row(rank, name, val, noise, group, **kw):
    return {"rank": rank, "name": name, "roles": kw.pop("roles", ["accuracy"]), "group": group,
            "params": kw.pop("params", 1000 * rank), "flops": kw.pop("flops", 2_000_000 * rank),
            "val_mean": val, "val_std": noise, "val_noise": noise, "epochs": kw.pop("epochs", 12),
            "n_runs": 3, "origin": "zoo", "test": {"accuracy": val - 0.01}, "test_std": 0.01, **kw}  # fmt: skip


def make_run(svc, name="r1", extra=None, trained=()):
    ws = svc.ws
    run = ws.root / "runs" / name
    rows = [row(1, "top1_cnn", 0.90, 0.01, 0), row(2, "top2_mlp", 0.895, 0.012, 0, epochs=12),
            row(3, "top3_gru", 0.80, 0.02, 1, params=None, flops=None, epochs=6)]  # fmt: skip
    board = {"task": "classification", "metric": "accuracy", "top_k": rows,
             "verdict": {"beats_reference": True, "best_reference": "logreg", "val_margin": 0.1, "val_noise": 0.01,
                         "test_margin": 0.09, "test_noise": 0.02},
             "reference": [{"name": "logreg", "val": 0.8, "test": {"accuracy": 0.79}}], **(extra or {})}  # fmt: skip
    for r in rows:
        d = run / r["name"]
        d.mkdir(parents=True)
        (d / "config.yaml").write_text(json.dumps({"arch": {"family": r["name"].split("_")[1]}}))
        (d / "report.md").write_text("# report " + r["name"])
        (d / "model.py").write_text("x = 1\n")
        (d / "architecture.svg").write_text("<svg/>")
        (d / "model.bin").write_bytes(b"\0")
        if r["name"] in trained:
            (d / "model.pt").write_bytes(b"w")
    (run / "leaderboard.json").write_text(json.dumps(board))
    (run / "leaderboard.md").write_text("# Leaderboard")
    return run


def test_compare_explain(svc):
    make_run(svc, trained=("top1_cnn",))
    out = svc.call("dlnet_compare", {"run": "r1"})
    assert [e["family"] for e in out["entries"]] == ["cnn", "mlp", "gru"]
    assert (
        out["best"]["val_mean"] == "runs/r1/top1_cnn"
        and out["best"]["params"] == "runs/r1/top1_cnn"
    )
    assert out["entries"][0]["trained"] and out["entries"][0]["verdict"]["beats_reference"]
    assert (
        "verdict" not in out["entries"][1]
        and "top3_gru" in out["markdown"]
        and out["metric"] == "accuracy"
    )
    two = svc.call("dlnet_compare", {"packages": ["runs/r1/top2_mlp", "runs/r1/top1_cnn"]})
    assert [e["rank"] for e in two["entries"]] == [2, 1] and two["run"] is None
    with pytest.raises(ServiceError, match="two or more"):
        svc.call("dlnet_compare", {"packages": ["runs/r1/top1_cnn"]})
    with pytest.raises(ServiceError, match="two or more"):
        svc.call("dlnet_compare", {})
    with pytest.raises(ServiceError, match="not both"):
        svc.call("dlnet_compare", {"run": "r1", "packages": ["runs/r1/top1_cnn"]})

    e1 = svc.call("dlnet_explain", {"package": "runs/r1/top1_cnn"})
    text = " ".join(e1["statements"])
    assert (
        e1["rank"] == 1
        and "same indistinguishable group" in text
        and "beats the best reference" in text
    )
    assert e1["facts"]["below_neighbour"]["same_group"] and e1["facts"]["params_order"].startswith(
        "1 of 2"
    )
    e3 = svc.call("dlnet_explain", {"package": "runs/r1/top3_gru"})
    text = " ".join(e3["statements"])
    assert (
        "different group" in text
        and "ranked at 6 epochs" in text
        and "Best reference logreg" in text
    )
    assert "above_neighbour" in e3["facts"] and "params_order" not in e3["facts"]


def test_explain_uses_the_score_behind_the_order_when_the_splits_differ(svc):
    """BUG-061: the second model has the higher plain mean, from the easy split only."""
    run = make_run(svc, "r-adj")
    board = json.loads((run / "leaderboard.json").read_text())
    board["top_k"][1].update(val_mean=0.95, val_adjusted=0.88)
    (run / "leaderboard.json").write_text(json.dumps(board))
    e = svc.call("dlnet_explain", {"package": "runs/r-adj/top1_cnn"})
    assert e["facts"]["below_neighbour"]["gap"] == 0.02
    rows = svc.call("dlnet_leaderboard", {"run": "runs/r-adj"})["top_k"]
    assert rows[1]["val_adjusted"] == 0.88 and "val_adjusted" not in rows[0]


def test_explain_objective_warning_and_no_win(svc):
    make_run(
        svc,
        "r2",
        {
            "objective": {"objective": "pareto", "pareto_front": [{"family": "cnn"}]},
            "warnings": ["only 1 split"],
        },
    )
    f = svc.ws.root / "runs" / "r2" / "leaderboard.json"
    b = json.loads(f.read_text())
    b["verdict"]["beats_reference"] = False
    f.write_text(json.dumps(b))
    text = " ".join(svc.call("dlnet_explain", {"package": "runs/r2/top1_cnn"})["statements"])
    assert (
        "does NOT significantly beat" in text
        and "Pareto front" in text
        and "Run warning: only 1 split" in text
    )
    b.pop("reference"), b.pop("verdict")
    f.write_text(json.dumps(b))
    assert svc.call("dlnet_explain", {"package": "runs/r2/top2_mlp"})["rank"] == 2


def test_entry_errors(svc):
    ws = svc.ws
    (ws.root / "runs" / "bare" / "top1_x").mkdir(parents=True)
    (ws.root / "runs" / "bare" / "top1_x" / "config.yaml").write_text("{}")
    with pytest.raises(ServiceError, match="no leaderboard.json"):
        svc.call("dlnet_explain", {"package": "runs/bare/top1_x"})
    make_run(svc)
    (ws.root / "runs" / "r1" / "other").mkdir()
    (ws.root / "runs" / "r1" / "other" / "config.yaml").write_text("{}")
    with pytest.raises(ServiceError, match="not a Top-K package"):
        svc.call("dlnet_explain", {"package": "runs/r1/other"})


def test_export_and_delete_run(svc):
    run = make_run(svc, trained=("top1_cnn",))
    pkg = run / "top1_cnn"
    (svc.ws.root / "data" / "d.csv").write_text("a\n1\n")
    with pytest.raises(ServiceError, match="no trained weights"):
        svc.call("dlnet_export", {"package": "runs/r1/top2_mlp", "data": "data/d.csv"})
    with pytest.raises(ServiceError, match="format"):
        svc.call(
            "dlnet_export", {"package": "runs/r1/top1_cnn", "data": "data/d.csv", "format": "gguf"}
        )
    (pkg / "predict.py").write_text(
        "import sys\na = sys.argv\nopen(a[a.index('--export') + 1], 'w').write('graph')\nprint(a[-2:])\n"
    )
    out = svc.call("dlnet_export", {"package": "runs/r1/top1_cnn", "data": "data/d.csv", "format": "torchscript",
                                    "device": "cpu"})  # fmt: skip
    assert (
        out["ok"]
        and out["path"] == "runs/r1/top1_cnn/model.ts"
        and out["bytes"] == 5
        and out["format"] == "torchscript"
    )
    assert (pkg / "model.ts").exists()

    job = svc.jobs.submit("design", [sys.executable, "-c", "import time; time.sleep(30)"], out=run)
    with pytest.raises(ServiceError, match="still works"):
        svc.call("dlnet_delete_run", {"run": "r1"})
    svc.jobs.cancel(job.id)
    with pytest.raises(ServiceError, match="not a run folder"):
        svc.call("dlnet_delete_run", {"run": "runs/r1/top1_cnn"})
    done = svc.call("dlnet_delete_run", {"run": "r1"})
    assert done["deleted"] == "runs/r1" and done["files"] > 5 and not run.exists()
    with pytest.raises(ServiceError, match="not a run folder"):
        svc.call("dlnet_delete_run", {"run": "r1"})


def test_zoo_is_paged(svc):
    p1 = svc.call("dlnet_zoo", {"limit": 5})
    assert len(p1["ops"]) == 5 and p1["more"] and p1["next_offset"] == 5 and p1["total"] > 5
    p2 = svc.call("dlnet_zoo", {"offset": 5, "limit": 5})
    assert p2["ops"][0] != p1["ops"][0] and p2["offset"] == 5
    last = svc.call("dlnet_zoo", {"offset": p1["total"] - 1})
    assert not last["more"] and last["next_offset"] is None
    k = svc.call("dlnet_zoo", {"kind": "vec", "limit": 3})
    assert len(k["ops"]) == 3 and k["total"] >= 3


def test_big_diagram_and_profile_are_bounded(svc, monkeypatch):
    from dlnet import diagram

    monkeypatch.setattr(diagram, "svg", lambda cfg: "x" * (mcp_tools.DIAGRAM_LIMIT + 1))
    out = svc.call(
        "dlnet_check_spec",
        {"spec": [{"op": "linear", "out": 4}], "kind": "vec", "dims": [3], "diagram": True},
    )
    assert out["diagram_truncated"] and "diagram_svg" not in out
    monkeypatch.setattr(diagram, "svg", lambda cfg: "<svg/>")
    out = svc.call(
        "dlnet_check_spec",
        {"spec": [{"op": "linear", "out": 4}], "kind": "vec", "dims": [3], "diagram": True},
    )
    assert out["diagram_svg"] == "<svg/>"
    b = mcp_tools._bound({"a": list(range(300)), "s": "y" * 6000, "t": (1, 2), "n": 1}, 200, 5000)
    assert len(b["a"]) == 201 and b["a"][-1] == "... 100 more" and "1000 more characters" in b["s"]
    assert b["t"] == [1, 2] and b["n"] == 1


def test_job_log_offset(svc):
    job = svc.jobs.submit("other", [sys.executable, "-c", "print('hello'); print('world')"])
    assert job.done.wait(30)
    first = svc.call("dlnet_job", {"job_id": job.id, "offset": 0})["log_page"]
    assert first["text"] == "hello\nworld\n" and not first["more"] and first["next_offset"] == 12
    again = svc.call("dlnet_job", {"job_id": job.id, "offset": first["next_offset"]})["log_page"]
    assert again["text"] == "" and again["next_offset"] == 12
    assert "log_page" not in svc.call("dlnet_job", {"job_id": job.id})
    svc.jobs.log_path(job).unlink()
    assert svc.jobs.log_from(job)["size"] == 0


def test_chunked_upload(svc):
    b64 = lambda b: base64.b64encode(b).decode()
    r = svc.call("dlnet_write_file", {"path": "data/big.bin", "base64": b64(b"abc"), "offset": 0})
    assert r["next_offset"] == 3 and r["size"] == 3
    r = svc.call(
        "dlnet_write_file",
        {"path": "data/big.bin", "base64": b64(b"def"), "offset": r["next_offset"]},
    )
    r = svc.call("dlnet_write_file", {"path": "data/big.bin", "text": "gh", "append": True})
    assert r["size"] == 8 and (svc.ws.root / "data" / "big.bin").read_bytes() == b"abcdefgh"
    with pytest.raises(ServiceError, match="in order"):
        svc.call("dlnet_write_file", {"path": "data/big.bin", "text": "x", "offset": 3})
    with pytest.raises(ServiceError, match="exists"):
        svc.call("dlnet_write_file", {"path": "data/big.bin", "text": "x", "offset": 0})
    r = svc.call(
        "dlnet_write_file", {"path": "data/big.bin", "text": "z", "offset": 0, "overwrite": True}
    )
    assert r["size"] == 1
    with pytest.raises(ServiceError, match="0 or more"):
        svc.call("dlnet_write_file", {"path": "data/big.bin", "text": "x", "offset": -1})
    r = svc.call(
        "dlnet_write_file", {"path": "data/new.txt", "text": "q", "append": True}
    )  # append creates
    assert r["size"] == 1
    with pytest.raises(ServiceError, match="folder"):
        svc.call("dlnet_write_file", {"path": "data", "text": "x", "append": True})
    with pytest.raises(ServiceError, match="written by the service"):
        svc.call("dlnet_write_file", {"path": "jobs/x", "text": "x", "append": True})
    with pytest.raises(
        ServiceError, match="written by the service"
    ):  # same rule as a whole-file write
        svc.call("dlnet_write_file", {"path": "runs/r/train.py", "text": "x", "offset": 0})
    old = service.FILE_LIMIT
    service.FILE_LIMIT = 4
    try:
        with pytest.raises(ServiceError, match="larger than"):
            svc.call("dlnet_write_file", {"path": "data/new.txt", "text": "abcdef", "append": True})
    finally:
        service.FILE_LIMIT = old


def test_read_text_streams(svc):
    ws = svc.ws
    text = ("ñ" * 700_000) + "END"  # multibyte characters across the 1 MB read blocks
    (ws.root / "data" / "t.txt").write_text(text, encoding="utf-8")
    r = ws.read_text("data/t.txt", 0, 5)
    assert r["text"] == "ñññññ" and r["chars"] == len(text) and r["more"]
    r = ws.read_text("data/t.txt", 699_998, 10)
    assert r["text"] == "ññEND" and not r["more"]
    r = ws.read_text("data/t.txt", 0, 3, tail=True)
    assert r["text"] == "END" and r["offset"] == len(text) - 3 and not r["more"]
    assert ws.read_text("data/t.txt", 10_000_000, 5)["text"] == ""
    (ws.root / "data" / "e.txt").write_bytes(b"")
    assert ws.read_text("data/e.txt")["text"] == ""
    (ws.root / "data" / "b.bin").write_bytes(b"a\0b")
    with pytest.raises(ServiceError, match="binary"):
        ws.read_text("data/b.bin")


def rpc(proto, method, params=None):
    return proto.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})


def test_resources(svc):
    make_run(svc)
    proto = mcp_server.Protocol(svc)
    init = rpc(proto, "initialize", {"protocolVersion": "2025-11-25"})["result"]
    assert init["capabilities"]["resources"] == {"listChanged": False, "subscribe": False}
    res = rpc(proto, "resources/list")["result"]["resources"]
    uris = {r["uri"] for r in res}
    assert "dlnet://runs/r1/leaderboard.md" in uris and "dlnet://runs/r1/top1_cnn/model.py" in uris
    assert not any(u.endswith("model.bin") for u in uris)
    assert len([u for u in uris if u.startswith("dlnet://runs/")]) == 1 + 3 * 3  # plus the skills
    got = rpc(proto, "resources/read", {"uri": "dlnet://runs/r1/top1_cnn/architecture.svg"})[
        "result"
    ]["contents"][0]
    assert got["mimeType"] == "image/svg+xml" and got["text"] == "<svg/>"
    big = svc.ws.root / "runs" / "r1" / "leaderboard.md"
    big.write_text("x" * (service.TEXT_LIMIT + 5))
    cut = rpc(proto, "resources/read", {"uri": "dlnet://runs/r1/leaderboard.md"})["result"][
        "contents"
    ][0]["text"]
    assert cut.endswith("offset)") and len(cut) < service.TEXT_LIMIT + 100
    for uri, code in (
        ("dlnet://runs/r1/top1_cnn/model.bin", -32002),
        ("dlnet://runs/r1/nope/report.md", -32002),
        ("dlnet://data/x.csv", -32602),
        ("dlnet://runs/../data/report.md", -32602),
        ("dlnet://runs/r1/top1_cnn/../../../x/report.md", -32602),
        (None, -32602),
    ):
        assert rpc(proto, "resources/read", {"uri": uri})["error"]["code"] == code, uri
    page = svc.resource_list(page=4)
    assert len(page["resources"]) == 4 and page["nextCursor"] == "4"
    assert len(svc.resource_list("4", page=4)["resources"]) == 4
    assert rpc(proto, "resources/list", {"cursor": "bad"})["error"]["code"] == -32602
    modern = proto.handle({"jsonrpc": "2.0", "id": 2, "method": "resources/list",
                           "params": {"_meta": {mcp_server.META + "protocolVersion": "2026-07-28"}}})  # fmt: skip
    assert modern["result"]["ttlMs"] and "resources" in modern["result"]
    (svc.ws.root / "runs" / "loose.txt").write_text("x")  # a file in runs/ is not a run
    assert len([r for r in svc.resource_list()["resources"] if "/runs/" in r["uri"]]) == 1 + 3 * 3


def test_resources_without_runs_folder(tmp_path):
    s = mcp_tools.Service(tmp_path / "ws")
    import shutil

    shutil.rmtree(s.ws.root / "runs")
    assert not [r for r in s.resource_list()["resources"] if r["uri"].startswith("dlnet://runs/")]
    s.close()


def test_every_tool_has_an_output_schema_and_results_fit(svc):

    def check(
        value, schema, where
    ):  # the subset of JSON Schema the tools use: type, properties, required, items
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list,
                 "null": type(None)}  # fmt: skip
        want = schema.get("type")
        for t in [want] if isinstance(want, str) else want or []:
            if isinstance(value, types[t]) and not (
                t in ("integer", "number") and isinstance(value, bool)
            ):
                break
        else:
            assert want is None, f"{where}: {value!r} is not {want}"
        for k in schema.get("required", []):
            assert k in value, f"{where}: missing {k}"
        for k, sub in schema.get("properties", {}).items():
            if isinstance(value, dict) and k in value:
                check(value[k], sub, f"{where}.{k}")
        if isinstance(value, list) and "items" in schema:
            for i, v in enumerate(value):
                check(v, schema["items"], f"{where}[{i}]")

    assert all(t["outputSchema"]["type"] == "object" for t in mcp_tools.TOOLS)
    assert set(mcp_tools.OUTPUTS) == {t["name"] for t in mcp_tools.TOOLS}
    make_run(svc)
    (svc.ws.root / "data" / "a.csv").write_text("a\n1\n")
    calls = [("dlnet_files", {}), ("dlnet_read_file", {"path": "data/a.csv"}), ("dlnet_zoo", {"limit": 3}),
             ("dlnet_leaderboard", {"run": "r1"}), ("dlnet_package", {"package": "runs/r1/top1_cnn"}),
             ("dlnet_compare", {"run": "r1"}), ("dlnet_explain", {"package": "runs/r1/top1_cnn"}),
             ("dlnet_jobs", {}), ("dlnet_trials", {}), ("dlnet_archive", {"path": "runs/r1/top1_cnn"}),
             ("dlnet_write_file", {"path": "data/w.txt", "text": "x"}), ("dlnet_info", {})]  # fmt: skip
    for name, args in calls:
        out = json.loads(json.dumps(svc.call(name, args), default=str))
        check(out, next(t for t in mcp_tools.TOOLS if t["name"] == name)["outputSchema"], name)


def test_train_result_comes_from_result_json(svc):
    tid = "tr-260101-000000-abcd"
    d = svc.trials.dir / tid
    d.mkdir(parents=True)
    (d / "trial.json").write_text(
        json.dumps({"id": tid, "status": "succeeded", "backend": "local"})
    )
    job = svc.jobs.submit(
        "train", [sys.executable, "-c", "pass"], extra={"trial": tid, "package": "p"}
    )
    assert job.done.wait(30)
    (d / "metrics.jsonl").write_text(
        json.dumps({"final": True, "val": {"score": 0.5}, "test": {"score": 0.4}}) + "\n"
    )
    assert svc._result(job)["val"] == {"score": 0.5} and "params" not in svc._result(job)
    (d / "result.json").write_text(
        json.dumps({"val": {"score": 0.6}, "test": {"score": 0.5}, "params": 1234})
    )
    out = svc._result(job)
    assert out["val"] == {"score": 0.6} and out["params"] == 1234 and out["package"] == "p"


def test_report_final_writes_result_json(tmp_path, monkeypatch):
    import torch

    class Tr:  # like the real Trainer: a model and the device it runs on
        model = torch.nn.Linear(3, 2)
        device = torch.device("cpu")

        def evaluate(self, split):
            return {"score": float("nan") if split == "va" else 0.5}

    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    core.report_final(Tr())
    res = json.loads((tmp_path / "result.json").read_text())
    env = res.pop("env")  # what `dlnet pack` reads to choose the tolerance of a number
    assert res == {"val": {"score": None}, "test": {"score": 0.5}, "params": 8}
    assert env["device"] == "cpu" and env["threads"] == torch.get_num_threads()
    assert env["torch"] == torch.__version__ and env["gpu"] is None
    assert trials.read_metrics(tmp_path)["final"]["test"] == {"score": 0.5}


def test_torchscript_export(tmp_path):
    import torch

    if not hasattr(torch.jit, "trace"):  # pragma: no cover - torch >= 2.16 dropped TorchScript
        return
    m = torch.nn.Linear(3, 2).eval()
    out = inference.export(m, torch.zeros(2, 3), tmp_path / "m.ts")
    assert torch.jit.load(str(out))(torch.ones(1, 3)).shape == (1, 2)
