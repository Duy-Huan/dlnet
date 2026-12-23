"""Hold a loopback TCP port under a recognisable program name (QA journeys J11 and the port-busy rows).

    port_holder.py PORT          # prints `holding PORT`, listens, accepts and drops connections until SIGTERM

Start it with `executable=sys.executable, args=[NAME, port_holder.py, PORT]` so the process list shows
NAME (a stand-in for LeafGit on 8765): `dlnet` then names the holder in its busy-port message.
"""

from __future__ import annotations

import signal
import socket
import sys
import threading

NAME = "fakeleaf"


def main(argv: list[str]) -> int:
    port = int(argv[0])
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", port))
    s.listen(8)
    s.settimeout(0.2)
    done = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    print(f"holding {port}", flush=True)
    while (
        not done.is_set()
    ):  # a real server accepts: an unaccepted backlog would make later connects hang
        try:
            s.accept()[0].close()
        except (TimeoutError, OSError):
            continue
    s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
