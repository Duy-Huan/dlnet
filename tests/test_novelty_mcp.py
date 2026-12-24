"""The MCP tool `dlnet_novelty` (declarative in mcp_schema.py) and the dashboard form of `dlnet novelty`."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from dlnet import cli_schema, mcp_schema, mcp_tools, novelty
from dlnet.service import ServiceError

ROOT = Path(__file__).resolve().parent.parent
BANNED = re.compile(
    r"\b(new|novel|first|original|originality|unique|breakthrough)\b", re.IGNORECASE
)


@pytest.fixture
def svc(tmp_path):
    ws = tmp_path / "ws"
    (ws / "runs").mkdir(parents=True)
    shutil.copytree(
        ROOT / "examples/hsi/ksc/output",
        ws / "runs" / "ksc",
        ignore=shutil.ignore_patterns("reference"),
    )
    (ws / "papers").mkdir()
    shutil.copy(ROOT / "papers" / "resnet20_cifar.yaml", ws / "papers")
    s = mcp_tools.Service(ws)
    yield s


def test_the_tool_is_declared_with_its_schema_and_a_read_hint_that_is_honest():
    tool = next(t for t in mcp_schema.TOOLS if t["name"] == "dlnet_novelty")
    assert tool["inputSchema"]["required"] == ["target"] and not tool["annotations"]["readOnlyHint"]
    assert set(tool["inputSchema"]["properties"]) == {
        "target",
        "rank",
        "meta_store",
        "papers",
        "top",
    }
    assert "dlnet_novelty" in mcp_schema.OUTPUTS
    assert not BANNED.search(tool["description"] + tool["title"])
    assert "not searched" in tool["description"] or "never searched" in tool["description"]


def test_the_tool_answers_for_a_run_and_a_package(svc):
    res = svc.call("dlnet_novelty", {"target": "runs/ksc", "rank": 1})
    assert [d["name"] for d in res["designs"]] == ["top1_mambahsi"] and res["run"] == "runs/ksc"
    b = res["designs"][0]["novelty"]
    assert b["status"] == "checked" and not any(
        n["name"].startswith("runs/ksc/") for n in b["nearest"]
    )
    assert "## Nearest known designs" in res["markdown"] and novelty.LITERATURE in res["markdown"]
    assert {s["source"] for s in res["sources"]} == {"preset", "family", "paper", "run"}
    one = svc.call("dlnet_novelty", {"target": "runs/ksc/top1_mambahsi"})
    assert [d["name"] for d in one["designs"]] == ["top1_mambahsi"]
    assert (svc.ws.root / "novelty" / "index.json").exists()
    # the same call twice is the same answer
    again = svc.call("dlnet_novelty", {"target": "runs/ksc", "rank": 1})
    assert json.dumps(again, sort_keys=True) == json.dumps(res, sort_keys=True)


def test_the_tool_refuses_what_it_cannot_do(svc, tmp_path):
    with pytest.raises(ServiceError):
        svc.call("dlnet_novelty", {"target": "runs/none"})  # not in the workspace
    with pytest.raises(ServiceError, match="neither a package"):
        svc.call("dlnet_novelty", {"target": "papers"})
    with pytest.raises(ServiceError, match="no design of rank 9"):
        svc.call("dlnet_novelty", {"target": "runs/ksc", "rank": 9})
    with pytest.raises(ServiceError, match="between 1 and 20"):
        svc.call("dlnet_novelty", {"target": "runs/ksc", "top": 99})
    with pytest.raises(ServiceError):  # a path outside the workspace
        svc.call("dlnet_novelty", {"target": str(tmp_path)})


def test_the_tool_takes_a_meta_store_and_a_card_folder_of_the_workspace(svc):
    (svc.ws.root / "data").mkdir(exist_ok=True)
    (svc.ws.root / "data" / "m.jsonl").write_text("")
    res = svc.call(
        "dlnet_novelty",
        {
            "target": "runs/ksc",
            "rank": 1,
            "meta_store": "data/m.jsonl",
            "papers": "papers",
            "top": 1,
        },
    )
    assert len(res["designs"][0]["novelty"]["nearest"]) == 1
    assert {s["source"] for s in res["sources"]} == {"preset", "family", "paper", "meta", "run"}


def test_the_index_is_not_writable_through_the_file_tools(svc):
    with pytest.raises(ServiceError):
        svc.call("dlnet_write_file", {"path": "novelty/index.json", "content": "{}"})


def test_the_dashboard_form_comes_from_the_cli_parser():
    forms = cli_schema.commands()
    cmd = next(c for c in forms if c["name"] == "novelty")
    names = {o["dest"] for o in cmd["options"]} | {a["dest"] for a in cmd.get("positionals", [])}
    assert {"target", "rank", "meta_store", "papers", "top"} <= names
