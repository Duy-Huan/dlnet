---
id: AGENT-004
title: A chat turn through dlnet chat makes Claude Code call a dlnet tool
automated: agent
needs: [rpm, feature:chat, cli:claude]
timeout: 600
---
## Preconditions
Logged-in `claude` CLI in the target. Only the credential file is copied into the throwaway HOME.
Never run in public CI. Judged on the tool call in the session events and the chat store,
never on the model's prose.

## Steps
```sh
mkdir -p "$HOME/.claude"
cp "$REAL_HOME/.claude/.credentials.json" "$HOME/.claude/" 2>/dev/null || exit 77
dlnet chat --provider claude --message "Call the dlnet_info tool and tell me the DLNet version." --json
```

## Expected
```expect
exit 0
stdout contains: dlnet_info
stdout contains: "status": "done"
file $DLNET_WORKSPACE/chats exists
```

## Cleanup
```sh
true
```

## Agent prompt
Call the dlnet_info tool and tell me the DLNet version.
