---
id: AGENT-002
title: Codex CLI calls a dlnet tool through the registered stdio server
automated: agent
needs: [rpm, feature:mcp-stdio, feature:mcp-register, cli:codex]
timeout: 600
---
## Preconditions
Logged-in `codex` CLI. Only `auth.json` is copied into the throwaway `CODEX_HOME`. Never run in public CI.

## Steps
```sh
cp "$REAL_HOME/.codex/auth.json" "$CODEX_HOME/" 2>/dev/null || exit 77
dlnet mcp register codex --workspace "$DLNET_WORKSPACE"
codex exec --skip-git-repo-check --ephemeral --json -s read-only -o "$SCRATCH/last.txt" \
  "Call the dlnet_info tool once and then reply done."
```

## Expected
```expect
exit 0
stdout contains: dlnet_info
```

## Cleanup
```sh
dlnet mcp unregister codex || true
```

## Agent prompt
Call the dlnet_info tool once and then reply done.

## Notes
The `--json` event stream names the MCP tool call; the final message file is not asserted.
