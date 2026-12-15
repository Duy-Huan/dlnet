---
id: AGENT-003
title: Antigravity (agy) calls a dlnet tool through the registered stdio server
automated: agent
needs: [rpm, feature:mcp-stdio, feature:mcp-register, cli:agy]
timeout: 600
---
## Preconditions
Logged-in `agy` CLI. Its credentials live under `~/.gemini`; only that folder is copied into the
throwaway HOME. Never run in public CI. The headless JSON envelope is not stable yet, so only the
tool name in the output is asserted.

## Steps
```sh
test -d "$REAL_HOME/.gemini" || exit 77
cp -r "$REAL_HOME/.gemini" "$HOME/.gemini"
dlnet mcp register antigravity --workspace "$DLNET_WORKSPACE"
agy -p "Call the dlnet_info tool once and then reply done." --output-format json --print-timeout 300s --mode auto
```

## Expected
```expect
exit 0
stdout contains: dlnet_info
```

## Cleanup
```sh
dlnet mcp unregister antigravity || true
```

## Agent prompt
Call the dlnet_info tool once and then reply done.

## Notes
Check the envelope and cost reporting by hand before building the v3.1.0 budget guard on it.
