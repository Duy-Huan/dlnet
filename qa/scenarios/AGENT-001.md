---
id: AGENT-001
title: Claude Code calls a dlnet tool through the registered stdio server
automated: agent
needs: [rpm, feature:mcp-stdio, cli:claude]
timeout: 600
---
## Preconditions
Logged-in `claude` CLI in the target. Only the credential file is copied into the throwaway HOME.
Never run in public CI. Judged on the tool call in the transcript and the file in the workspace,
never on the model's prose.

## Steps
```sh
mkdir -p "$HOME/.claude"
cp "$REAL_HOME/.claude/.credentials.json" "$HOME/.claude/" 2>/dev/null || exit 77
cat > "$SCRATCH/mcp.json" <<JSON
{"mcpServers":{"dlnet":{"command":"dlnet","args":["mcp","--stdio","--workspace","$DLNET_WORKSPACE"]}}}
JSON
claude -p "Use the dlnet_write_file tool to write the text agent-claude into the file qa/agent.txt, then reply done." \
  --output-format stream-json --verbose \
  --mcp-config "$SCRATCH/mcp.json" --strict-mcp-config \
  --allowedTools "mcp__dlnet__*" --permission-mode dontAsk --no-session-persistence
```

## Expected
```expect
exit 0
stdout contains: mcp__dlnet__dlnet_write_file
file $DLNET_WORKSPACE/qa/agent.txt contains: agent-claude
```

## Cleanup
```sh
true
```

## Agent prompt
Use the dlnet_write_file tool to write the text agent-claude into the file qa/agent.txt, then reply done.

## Notes
Retried once by the runner. SKIPPED when the CLI is missing or not logged in.
