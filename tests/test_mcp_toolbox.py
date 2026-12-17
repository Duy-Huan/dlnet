"""The MCP tool `dlnet_toolbox`: list, search and describe the registered toolbox functions."""

from __future__ import annotations

import mcp_fixtures
import pytest

from dlnet import mcp_schema
from dlnet.service import ServiceError

svc = mcp_fixtures.svc


def test_tool_is_declared_read_only():
    tool = next(t for t in mcp_schema.TOOLS if t["name"] == "dlnet_toolbox")
    assert tool["annotations"]["readOnlyHint"] is True
    props = tool["inputSchema"]["properties"]
    assert props["action"]["enum"] == ["list", "search", "describe"]
    assert {"domain", "query", "name"} <= set(props)
    assert "dlnet_toolbox" in mcp_schema.OUTPUTS
    assert "dlnet_toolbox" in mcp_schema.INSTRUCTIONS


def test_list_default_and_domain_filter(svc):
    out = svc.call("dlnet_toolbox", {})
    names = {f["name"] for f in out["functions"]}
    assert {"hsi.sam", "hsi.cem", "hsi.slic"} <= names
    assert out["total"] == len(out["functions"])
    assert set(out["functions"][0]) == {"name", "domain", "summary", "citation", "topic"}
    assert svc.call("dlnet_toolbox", {"action": "list", "domain": "nope"})["functions"] == []
    hsi = svc.call("dlnet_toolbox", {"action": "list", "domain": "hsi"})
    assert hsi["total"] == len(hsi["functions"]) > 0


def test_search_and_errors(svc):
    out = svc.call("dlnet_toolbox", {"action": "search", "query": "endmember"})
    assert {"hsi.nfindr", "hsi.ppi"} <= {f["name"] for f in out["functions"]}
    scoped = svc.call("dlnet_toolbox", {"action": "search", "query": "sam", "domain": "hsi"})
    assert "hsi.sam" in {f["name"] for f in scoped["functions"]}
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_toolbox", {"action": "search"})
    assert e.value.error_id == "E-ARGS-INVALID"


def test_describe_and_errors(svc):
    out = svc.call("dlnet_toolbox", {"action": "describe", "name": "hsi.sam"})
    assert out["function"]["name"] == "hsi.sam" and "Kruse" in out["function"]["citation"]
    assert out["text"].startswith("hsi.sam(") and "Citation:" in out["text"]
    short = svc.call("dlnet_toolbox", {"action": "describe", "name": "ace"})
    assert short["function"]["name"] == "hsi.ace"
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_toolbox", {"action": "describe"})
    assert e.value.error_id == "E-ARGS-INVALID"
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_toolbox", {"action": "describe", "name": "nope"})
    assert e.value.error_id == "E-NOT-FOUND"
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_toolbox", {"action": "bogus"})
    assert e.value.error_id == "E-ARGS-INVALID"
