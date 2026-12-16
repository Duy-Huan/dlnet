# Chat fixtures

Captured from the installed CLIs on 2026-12-16 (claude 2.1.337, codex 0.172.0, agy 1.5.24); ids and
uuids are scrubbed, no secrets or personal data.

| File | Origin |
|---|---|
| `claude_rate_limit_event.json`, `claude_result.json`, `claude_assistant.json` | real `claude -p --output-format stream-json --verbose` turn |
| `codex_models.json` | real `codex debug models`, trimmed of the prompt templates |
| `codex_app_server_auth_error.json` | real `codex app-server` answer when not logged in |
| `codex_rate_limits_read.json`, `codex_turn_completed.json` | shaped from the schema printed by `codex app-server generate-json-schema` (the sandbox was not logged in to codex, so no live answer) |
| `agy_usage.json` | the `agy usage --json` shape as documented by leafgit (agy was not signed in, so no live answer) |
