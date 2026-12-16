# Chat fixtures

Output of the agent CLIs, replayed by the fake `claude`, `codex` and `agy` scripts of
`tests/chat_fakes.py`. No model is called by the tests.

| File | Origin |
|---|---|
| `claude_tool_turn.jsonl` | real `claude -p --output-format stream-json --verbose` 2.1.337: a turn that calls `dlnet_info` of a stub MCP server |
| `claude_denied_tool.jsonl` | real, same CLI: a tool that `--allowedTools` does not list is refused (`ask` level) |
| `claude_no_conversation.jsonl` | real: `--resume` of an unknown session id (the message `No conversation found...` is on stderr) |
| `codex_auth_failure.jsonl` | real `codex exec --json` 0.172.0 without a login: `error` events and `turn.failed` |
| `agy_auth_error.json` | real `agy -p --output-format json` 1.5.24 without a login |
| `codex_mcp_turn.jsonl` | written from the codex `ThreadItem` schema (`codex app-server generate-json-schema`): codex was not signed in on the machine that recorded these, so a success stream could not be captured. Re-record it when one is. |
| `agy_ok.json` | the shape of the real error output with a success status: same caveat |

Only the system `init` event of claude was trimmed (cwd, session id, tools, mcp servers, model,
permission mode) and thinking signatures were dropped; ids and paths are placeholders.
