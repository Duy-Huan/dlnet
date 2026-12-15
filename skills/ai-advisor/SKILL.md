---
name: ai-advisor
description: Use, fix or measure DLNet's AI option - the advisor that calls AI CLIs (Claude Code, Codex, Gemini/Antigravity) and the MCP server `dlnet mcp`.
triggers: AI, advisor, MCP, claude, codex, antigravity, gemini, LLM, agent, tool
---
# AI advisor and MCP server (doc/ai-advisor.md)

1. **Optional, never required**: every path of `dlnet design` must work without AI. AI failures (missing command, timeout, broken reply) only log `[advisor] skipped`.
2. **The AI's answer is data**: only read ids present in the list and zoo specs; every spec goes through `space._candidate` (static check + parameter limit) and then the cost model. Never `eval`/run code written by the AI, and never let the AI choose file-write paths.
3. **Adding a CLI preset**: edit `advisor.PRESETS`, record that CLI's non-interactive flag and the documentation source in `doc/ai-advisor.md`; say explicitly if it has not been tried with the real CLI.
4. **MCP server** (`dlnet serve`; `dlnet/mcp_http.py` transport, `mcp_server.py` protocol, `mcp_tools.py` tools, `service.py` workspace + jobs; doc/mcp-server.md): adding a tool = adding one entry to `TOOLS` and one `tool_<name>` method in `Service` (a test checks that the two sides match); caller errors that can be fixed raise `ServiceError` (becomes `isError`); long work runs through `self.jobs.submit` then `self._wait`; every path goes through `self.ws.path`. Changing the transport or protocol requires running `scripts/verify_mcp.py` with the official MCP SDK (job `mcp-sdk`) and re-reading the specification at github.com/modelcontextprotocol/modelcontextprotocol (`docs/specification/<version>`).
5. **Tests**: use a fake advisor written as a Python script (no real AI calls in CI); include tests for garbage replies, unknown ids, malicious specs, and a nonexistent command.
6. **Measure before claiming**: run with the same `--budget`, several seeds, with and without `--advisor`; record the numbers in `agent.md` §16.6. If not measured, the documentation must say it is not measured.
