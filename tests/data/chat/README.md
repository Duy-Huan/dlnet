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
Captured from the installed CLIs on 2026-12-16 (claude 2.1.337, codex 0.172.0, agy 1.5.24); ids and
uuids are scrubbed, no secrets or personal data.

| File | Origin |
|---|---|
| `claude_rate_limit_event.json`, `claude_result.json`, `claude_assistant.json` | real `claude -p --output-format stream-json --verbose` turn |
| `codex_models.json` | real `codex debug models`, trimmed of the prompt templates |
| `codex_app_server_auth_error.json` | real `codex app-server` answer when not logged in |
| `codex_rate_limits_read.json`, `codex_turn_completed.json` | shaped from the schema printed by `codex app-server generate-json-schema` (the sandbox was not logged in to codex, so no live answer) |
| `agy_usage.json` | the `agy usage --json` shape as documented by leafgit (agy was not signed in, so no live answer) |
