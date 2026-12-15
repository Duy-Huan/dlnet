# Install and agent-integration scenarios - DLNet 2.5.0

Date: 2026-12-15  
Target: container  
Fedora: Fedora release 45 (Forty Five)
  
dlnet --version: dlnet 2.5.0  
claude --version: bash: line 1: claude: command not found  
codex --version: bash: line 1: codex: command not found  
agy --version: bash: line 1: agy: command not found  

| ID | Title | Result | Detail |
|---|---|---|---|
| AGENT-001 | Claude Code calls a dlnet tool through the registered stdio server | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| AGENT-002 | Codex CLI calls a dlnet tool through the registered stdio server | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| AGENT-003 | Antigravity (agy) calls a dlnet tool through the registered stdio server | NOT RUN | agent tier: pass --agent (needs logged-in CLIs) |
| INST-001 | RPM installs and dlnet --version runs | PASS |  |
| INST-002 | dlnet selfcheck passes on the installed bundle | PASS |  |
| INST-003 | Removing the rpm leaves no /opt/dlnet and no /usr/bin/dlnet | PASS |  |
| MCP-001 | dlnet mcp --stdio answers initialize and tools/list | PASS |  |
| MCP-002 | a tool call over stdio writes into the workspace | FAIL | output lacks '"id":2' |
| MCP-003 | dlnet serve refuses a missing or wrong bearer token | PASS |  |
| REG-001 | dlnet mcp register claude writes ~/.claude.json and unregister removes it | PASS |  |
| REG-002 | dlnet mcp register codex writes CODEX_HOME/config.toml | PASS |  |
| REG-003 | dlnet mcp register antigravity writes mcp_config.json and agy sees it | PASS |  |
| UNI-001 | dlnet uninstall --dry-run changes nothing | PASS |  |
| UNI-002 | dlnet uninstall --yes then package removal leaves no user files but keeps the workspace | PASS |  |
| UPD-001 | dlnet update --check reports current and latest with exit 0 or 1 | FAIL | output lacks 'CHECK_RC_OK'; output lacks 'current'; output lacks 'latest'; output lacks 'rpm' |
| UPD-002 | dlnet update --check fails cleanly when the network is unreachable | PASS |  |

Totals: 11 PASS, 2 FAIL, 0 SKIPPED, 3 NOT RUN

## MCP-002 output (tail)

```
{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {"listChanged": false}, "prompts": {"listChanged": false}, "resources": {"listChanged": false, "subscribe": false}}, "serverInfo": {"name": "dlnet", "title": "DLNet", "version": "2.5.0"}, "instructions": "DLNet turns a dataset into Top-K trained PyTorch baselines and compares them with networks from papers under one protocol. All paths are relative to the server's workspace: datasets live in data/, results in runs/<name>/. Start with dlnet_info and dlnet_files. Typical flow: dlnet_profile (what the data is) -> dlnet_plan (cost, before spending the budget) -> optionally dlnet_zoo + dlnet_check_spec (write your own architectures as zoo specs) -> dlnet_design (search, train, evaluate; long: it returns a job_id when it does not finish within `wait`) -> dlnet_job (poll; `offset` follows the log) -> dlnet_leaderboard -> dlnet_compare / dlnet_explain (side by side; why a design ranked where it did) -> dlnet_read_file (report.md, model.py; also MCP resources) -> dlnet_train -> dlnet_predict / dlnet_export (ONNX, TorchScript) on a package; dlnet_archive to download, dlnet_delete_run to clean up. A file over 5 MB is written in pieces with dlnet_write_file (`offset`). Report numbers exactly as the tools return them (validation mean ± std and the single test evaluation); do not invent results."}}
```

## UPD-001 output (tail)

```
CHECK_RC_BAD=2
dlnet update: <urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1011)>
```
