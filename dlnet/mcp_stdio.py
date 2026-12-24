"""`dlnet mcp --stdio`: DLNet as an MCP server over the stdio transport.

The AI client starts DLNet as a child process and talks to it through the pipes: no port, no token.
Framing (MCP specification, transports/stdio): one JSON-RPC message per line on stdin, one per
line on stdout, UTF-8, no embedded newlines. Logs go to stderr. Nothing else may reach stdout, so
`run()` moves the protocol to a private copy of the original stdout and points file descriptor 1
(and `sys.stdout`) at stderr: a stray `print`, a library, or a child process (training jobs) cannot
corrupt the stream. File descriptor 0 is likewise handed to /dev/null for the children, so they
cannot swallow protocol bytes.

The protocol itself (`mcp_server.Protocol`) is the one of the HTTP server, with the same tools and
sandbox. A tool call can run for minutes, so each `tools/call` runs on its own thread: pings,
cancellations (`notifications/cancelled`) and progress notifications flow meanwhile. EOF on stdin
is the shutdown signal: running calls get `EOF_GRACE` seconds to answer, the ones still running are
cancelled, background jobs are left to finish on their own (they live in the workspace), and the
process exits.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time

from . import cli_util, jsonsafe, mcp_server, mcp_tools

MAX_LINE = 64 * 1024 * 1024  # one JSON-RPC message
EOF_GRACE = (
    5.0  # seconds a call in flight may still finish after stdin ended, before it is cancelled
)


class _Session:
    """One stdio conversation: replies are serialized on `out`, `tools/call` runs on its own thread."""

    def __init__(self, proto: mcp_server.Protocol, out):
        self.proto, self.out = proto, out
        self.lock = threading.Lock()
        self.workers: list[threading.Thread] = []

    def send(self, msg) -> None:
        line = jsonsafe.dumps(msg, default=str, ensure_ascii=False)
        with self.lock:
            try:
                self.out.write(line + "\n")
                self.out.flush()
            except (OSError, ValueError):  # the client is gone: the read loop sees the EOF next
                pass

    def answer(self, msg) -> None:
        try:
            resp = self.proto.handle(msg, self.send)
            if resp is not None:
                self.send(resp)
        except Exception as e:  # noqa: BLE001 - always reply
            mid = msg.get("id") if isinstance(msg, dict) else None
            if mid is not None:
                self.send(
                    mcp_server.error(
                        mid, mcp_server.INTERNAL_ERROR, f"internal error ({type(e).__name__}: {e})"
                    )
                )

    def dispatch(self, raw) -> None:
        if isinstance(raw, list):  # a batch (specification 2025-03-26): answers in one array
            if not raw:
                self.send(mcp_server.error(None, mcp_server.INVALID_REQUEST, "empty batch"))
                return
            out_list = [
                r for r in (self.proto.handle(m, self.send) for m in raw) if r is not None
            ]  # never raises
            if out_list:
                self.send(out_list)
        elif (
            isinstance(raw, dict)
            and raw.get("method") == "tools/call"
            and raw.get("id") is not None
        ):
            t = threading.Thread(target=self.answer, args=(raw,), daemon=True)
            self.workers.append(t)
            t.start()
        else:
            self.answer(raw)

    def finish(self) -> None:
        """EOF: a script that pipes its requests ends stdin right after the last one, so calls that
        finish soon still answer; only the ones that outlast the grace period are cancelled."""
        deadline = time.monotonic() + EOF_GRACE
        for t in self.workers:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        self.proto.cancel_all()
        for t in self.workers:
            t.join(timeout=10)


def serve(proto: mcp_server.Protocol, inp, out) -> None:
    """Serve the protocol on text streams until `inp` reaches EOF. `out` is the protocol stream."""
    session = _Session(proto, out)
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except ValueError as e:
            session.send(mcp_server.error(None, mcp_server.PARSE_ERROR, f"parse error: {e}"))
            continue
        session.dispatch(raw)
        session.workers[:] = [t for t in session.workers if t.is_alive()]
    session.finish()


def run(args) -> int:
    """`dlnet mcp --stdio`: the protocol on the process's own stdin / stdout."""
    svc = mcp_tools.Service(
        args.workspace,
        sandbox=not args.no_sandbox,
        max_jobs=args.max_jobs,
        default_wait=args.wait,
        max_budget=args.max_budget,
        allow_fetch=args.allow_fetch,
    )
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    inp = os.fdopen(os.dup(0), "r", encoding="utf-8", newline=None)
    os.dup2(2, 1)  # whatever else writes to stdout goes to the log
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    sys.stdout = sys.stderr
    print(f"[mcp] stdio server ready, workspace: {svc.ws.root}", file=sys.stderr)
    try:
        with cli_util.sigterm_as_interrupt():  # SIGTERM stops the jobs like Ctrl-C does (BUG-015)
            serve(mcp_server.Protocol(svc, via="stdio"), inp, out)
    except KeyboardInterrupt:
        print("[mcp] stopping", file=sys.stderr)
    finally:
        svc.close()
    return 0
