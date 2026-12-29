# @winxkin/dlnet

Start [DLNet](https://github.com/Duy-Huan/DLNet) as a **stdio MCP server** with one command:

```bash
npx -y @winxkin/dlnet
```

This package is only a small Node launcher (no dependencies, no torch, no Python). It finds DLNet on your machine and runs `dlnet mcp --stdio`, in this order:

1. `dlnet` on `PATH` (the installer from the [releases page](https://github.com/Duy-Huan/DLNet/releases), or `pip install`).
2. Podman (or Docker if Podman is missing): `podman run -i --rm --userns=keep-id:uid=1000,gid=1000 -v <workspace>:/workspace:Z ghcr.io/duy-huan/dlnet:<version> mcp --stdio`. The container runs as you, so it can write your workspace and the files stay yours: `--userns=keep-id` with rootless Podman on Linux, `--user` with rootful Podman and Docker on Linux, nothing extra on macOS and Windows. The image tag is the version of this package.
3. Otherwise it prints install links on stderr and exits with code 1.

Only MCP protocol bytes are written to stdout; every diagnostic goes to stderr. Signals are forwarded and the exit code of DLNet is the exit code of the launcher.

## Options

| Option | Meaning |
|---|---|
| `--workspace DIR` | Workspace directory (default: `$DLNET_WORKSPACE`, else the current directory). Mounted at `/workspace` in a container. |
| `--image IMAGE` | Container image (default `ghcr.io/duy-huan/dlnet:<package version>`). |
| `--engine podman\|docker` | Force a container engine and skip the `dlnet` on `PATH`. |
| `--url URL [--token T]` | Do not start anything: bridge stdio to a DLNet MCP server that is already running (Streamable HTTP, e.g. `http://127.0.0.1:8781/mcp`). The token defaults to `$DLNET_TOKEN`. |

Files that a container of 2.19.1 or older wrote may belong to another user id. The launcher then prints the command that makes them yours again: `podman unshare chown -R 0:0 <workspace>`.

## Register it with an agent

```bash
claude mcp add dlnet -- npx -y @winxkin/dlnet
claude mcp add dlnet -- npx -y @winxkin/dlnet --workspace ~/dlnet-workspace
codex mcp add dlnet -- npx -y @winxkin/dlnet
```

JSON clients (Cursor `~/.cursor/mcp.json`, VS Code `.vscode/mcp.json` uses `"servers"` instead of `"mcpServers"`):

```json
{"mcpServers": {"dlnet": {"command": "npx", "args": ["-y", "@winxkin/dlnet"]}}}
```

More recipes: [doc/mcp-server.md](https://github.com/Duy-Huan/DLNet/blob/main/doc/mcp-server.md).

## Requirements

Node 18 or newer, and one of: DLNet installed, Podman (4.3 or newer on Linux), Docker (or a running DLNet server with `--url`).

## Develop

```bash
cd packaging/npm && node --test test/*.test.js
```
