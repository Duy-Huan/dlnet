"""Chat sessions with the user's own agent CLI (Claude Code, Codex, agy) over DLNet's MCP tools.

The small, stable Python API other parts (`dlnet chat`, the dashboard) build on:

    store.ChatStore(workspace)          sessions under <workspace>/chats/<uid>/ (create, list, rename,
                                        pin, delete, fork, messages, native session ids, events)
    runner.start_turn(store, uid, text) start one turn in a background thread; returns a `Turn` at once
    runner.cancel_turn(uid)             kill the turn's process group
    store.read_events(uid, after)       -> (events, next_offset): the turn's normalized events
    permissions                         the levels ask / approve_safe / accept_edits / full
    models / usage / handoff            the live model pool, usage windows and session handoff text
    mcp_wiring.prepare(...)             the throwaway per-turn MCP configuration

Event types in `<uid>/events.jsonl` (each has `turn` and `ts`): `start`, `notice`, `text`,
`tool_call`, `tool_result`, `usage`, `error`, `done`. See doc/architecture.md.
"""
