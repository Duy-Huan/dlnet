"""Copy an agent login into the scratch HOME for one stage, safely (stdlib only).

The copy has no refresh token, so the scratch copy cannot renew (and so cannot invalidate) the
owner's login. It is made only when the access token outlives the stage, it has mode 0600, it is
removed after the stage even on failure, and no part of it is ever printed or returned in a message.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import time
from pathlib import Path

FILES = {"claude": (".claude", ".credentials.json"), "codex": (".codex", "auth.json")}
RESTART = "start `claude` once, then --resume"


def _jwt_exp(token: str) -> float | None:
    try:
        part = token.split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        return float(data["exp"])
    except (IndexError, KeyError, ValueError, TypeError, AttributeError):
        return None


def _strip(cli: str, doc: dict) -> tuple[dict, float | None]:
    """The document without its refresh token, and the expiry (epoch seconds) of the access token."""
    if cli == "claude":
        body = dict(doc["claudeAiOauth"])
        body.pop("refreshToken", None)
        exp = body.get("expiresAt")
        return {**doc, "claudeAiOauth": body}, (float(exp) / 1000 if exp else None)
    tokens = dict(doc["tokens"])
    tokens.pop("refresh_token", None)
    return {**doc, "tokens": tokens}, _jwt_exp(str(tokens.get("access_token", "")))


def prepare(
    cli: str, real_home, scratch_home, need_seconds: float, now: float | None = None, source=None
):
    """Copy the login. Returns (ok, why); `why` never contains any part of a secret.

    `source`: the folder that holds the login (the login shell's CLAUDE_CONFIG_DIR / CODEX_HOME);
    default `<real_home>/.claude` or `.codex`. It is only read."""
    if cli not in FILES:
        return False, f"{cli} has no login that can be copied safely"
    now = time.time() if now is None else now
    folder, name = FILES[cli]
    src = (Path(source) if source else Path(real_home) / folder) / name
    if not src.is_file():
        return False, f"no login found for {cli}"
    try:
        doc, exp = _strip(cli, json.loads(src.read_text()))
    except (OSError, ValueError, KeyError, TypeError):
        return False, f"cannot read the {cli} login"
    if exp is None:
        return False, f"the {cli} login has no expiry, so it cannot be checked"
    if exp < now + need_seconds:
        return False, f"the {cli} login ends before the stage would; {RESTART}"
    dest = Path(scratch_home) / folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(doc))
    dest.chmod(0o600)
    return True, "login copied without its refresh token"


def remove(cli: str, scratch_home) -> None:
    if cli in FILES:
        folder, name = FILES[cli]
        with contextlib.suppress(FileNotFoundError):
            (Path(scratch_home) / folder / name).unlink()


@contextlib.contextmanager
def scoped(
    cli: str, real_home, scratch_home, need_seconds: float, now: float | None = None, source=None
):
    try:
        yield prepare(cli, real_home, scratch_home, need_seconds, now, source)
    finally:
        remove(cli, scratch_home)
