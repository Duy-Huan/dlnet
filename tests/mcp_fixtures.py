"""Fixtures shared by the MCP tool tests (import the name into a test module to use it)."""

import pytest

from dlnet import mcp_tools


@pytest.fixture
def svc(tmp_path):
    """An MCP `Service` over a fresh workspace; a tool waits up to 30 s for its job."""
    s = mcp_tools.Service(tmp_path / "ws", default_wait=30)
    yield s
    s.close()
