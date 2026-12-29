"""Usage limits of each agent (Claude, Codex, agy) and the tokens of a chat session.

No token of the user is read and no private web endpoint is called; each number comes from the
agent's own interface:

- Codex: `codex app-server` JSON-RPC (`account/rateLimits/read` and `account/rateLimits/updated`).
- agy: `agy usage --json`.
- Claude: the `rate_limit_event` objects of `claude -p --output-format stream-json`, and the
  `rate_limits` that Claude passes to a session-only `statusLine` command (given with `--settings`
  for the sessions DLNet starts; `~/.claude/settings.json` is never read or written).

Anything an agent does not report is `None` and shown as unknown, never as 0%.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

from dlnet.cli_util import child_env

PROVIDERS = ("claude", "codex", "agy")
DEFAULT_TTL = 30.0
_CODEX_TIMEOUT = 10.0
_AGY_TIMEOUT = 15.0


class Window(TypedDict):
    id: str
    label: str
    used_percent: float | None
    resets_at: int | None
    disabled: bool
    status: str


class Snapshot(TypedDict):
    provider: str
    status: str  # ok | partial | unknown | unavailable
    windows: list[Window]
    source: str
    note: str
    updated_at: int | None


class TokenUsage(TypedDict):
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    context_tokens: int
    context_window: int | None
    context_percent: float | None


_WINDOW_LABELS = {
    "five_hour": "5-hour",
    "5h": "5-hour",
    "seven_day": "7-day",
    "weekly": "Weekly",
    "seven_day_sonnet": "7-day (Sonnet)",
    "seven_day_opus": "7-day (Opus)",
    "seven_day_oauth_apps": "7-day (OAuth)",
}

# Standalone stdlib-only script passed to `claude --settings` as the `statusLine` command. Claude
# gives it a JSON document on stdin; it merges `rate_limits` into the usage file and exits quietly.
_STATUSLINE_SCRIPT = """#!{python}
import contextlib, json, os, sys, tempfile, time
from pathlib import Path

OUT = Path({out_path!r})
LABELS = {{
    "five_hour": "5-hour",
    "seven_day": "7-day",
    "seven_day_sonnet": "7-day (Sonnet)",
    "seven_day_opus": "7-day (Opus)",
}}


def num(val):
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None


def main():
    try:
        data = json.loads(sys.stdin.read())
    except ValueError:
        return
    limits = data.get("rate_limits") if isinstance(data, dict) else None
    if not isinstance(limits, dict):
        return
    windows = {{}}
    try:
        for item in json.loads(OUT.read_text(encoding="utf-8")).get("windows") or []:
            windows[item["id"]] = item
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    changed = False
    for key, info in limits.items():
        if not isinstance(info, dict):
            continue
        used, resets = num(info.get("used_percentage")), num(info.get("resets_at"))
        if used is None and resets is None:
            continue
        windows[key] = {{
            "id": str(key),
            "label": LABELS.get(str(key), str(key).replace("_", " ")),
            "used_percent": round(max(0.0, min(100.0, used)), 1) if used is not None else None,
            "resets_at": int(resets) if resets is not None else None,
            "disabled": False,
            "status": "",
        }}
        changed = True
    if not changed:
        return
    payload = {{"windows": list(windows.values()), "source": "claude statusline",
               "updated_at": int(time.time())}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(OUT.parent), prefix=".usage-", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, OUT)


main()
"""


# --- small helpers -----------------------------------------------------------------------------
def _as_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return None


def _clamp_percent(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 1)


def _iso_to_epoch(value: Any) -> int | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return int(datetime.fromisoformat(text).timestamp())
    except ValueError:
        return None


def _window_label(key: str, fallback: str = "") -> str:
    return _WINDOW_LABELS.get(key) or fallback or key.replace("_", " ")


def _duration_label(mins: int | None, fallback: str) -> str:
    if mins is None or mins <= 0:
        return fallback
    if mins == 300:
        return "5-hour"
    if mins == 10080:
        return "7-day"
    if mins % 1440 == 0:
        return f"{mins // 1440}-day"
    if mins % 60 == 0:
        return f"{mins // 60}-hour"
    return f"{mins}m"


def _window(
    wid: str,
    label: str,
    used: float | None,
    resets: int | None,
    *,
    disabled: bool = False,
    status: str = "",
) -> Window:
    return {
        "id": wid,
        "label": label,
        "used_percent": _clamp_percent(used) if used is not None else None,
        "resets_at": resets,
        "disabled": disabled,
        "status": status,
    }


def _snapshot(
    provider: str,
    status: str,
    windows: list[Window],
    source: str = "",
    note: str = "",
    updated_at: int | None = None,
) -> Snapshot:
    return {
        "provider": provider,
        "status": status,
        "windows": windows,
        "source": source,
        "note": note,
        "updated_at": updated_at,
    }


def _unknown(provider: str, note: str, *, status: str = "unknown") -> Snapshot:
    return _snapshot(provider, status, [], note=note)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


# --- Codex -------------------------------------------------------------------------------------
def _codex_windows(snap: dict[str, Any], prefix: str = "", id_prefix: str = "") -> list[Window]:
    windows: list[Window] = []
    for slot, default in (("primary", "Primary"), ("secondary", "Secondary")):
        win = snap.get(slot)
        if not isinstance(win, dict):
            continue
        label = _duration_label(_as_int(win.get("windowDurationMins")), default)
        windows.append(
            _window(
                f"{id_prefix}{slot}",
                f"{prefix} · {label}" if prefix else label,
                _as_float(win.get("usedPercent")),
                _as_int(win.get("resetsAt")),
                status=str(snap.get("rateLimitReachedType") or ""),
            )
        )
    return windows


def parse_codex_rate_limits(payload: dict[str, Any]) -> list[Window]:
    """Windows of a Codex `account/rateLimits/read` result or `updated` notification."""
    by_id = payload.get("rateLimitsByLimitId")
    if isinstance(by_id, dict) and by_id:
        multi = len(by_id) > 1
        windows: list[Window] = []
        for limit_id, snap in by_id.items():
            if isinstance(snap, dict):
                name = (
                    str(snap.get("limitName") or snap.get("limitId") or limit_id) if multi else ""
                )
                windows.extend(
                    _codex_windows(snap, prefix=name, id_prefix=f"{limit_id}:" if multi else "")
                )
        if windows:
            return windows
    snap = payload.get("rateLimits")
    return _codex_windows(snap) if isinstance(snap, dict) else []


def merge_codex_windows(existing: list[Window], incoming: list[Window]) -> list[Window]:
    """Merge a sparse `updated` notification into the known windows (a missing number is kept)."""
    merged: dict[str, Window] = {w["id"]: w for w in existing if w.get("id")}
    for win in incoming:
        wid = win.get("id")
        if not wid:
            continue
        prev = merged.get(wid)
        if prev is None:
            merged[wid] = win
            continue
        used, resets = win["used_percent"], win["resets_at"]
        merged[wid] = {
            **prev,
            "label": win["label"] or prev["label"],
            "used_percent": used if used is not None else prev["used_percent"],
            "resets_at": resets if resets is not None else prev["resets_at"],
            "status": win["status"] or prev["status"],
        }
    return list(merged.values())


class _JsonRpc:
    """Line-delimited JSON-RPC over a child process, read by a thread (works on every OS)."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self.messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.notifications: list[dict[str, Any]] = []
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                self.messages.put(msg)
        self.messages.put(None)

    def send(self, obj: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", **obj}) + "\n")
        self.proc.stdin.flush()

    def wait_for(self, target_id: int, deadline: float) -> dict[str, Any] | None:
        while True:
            try:
                msg = self.messages.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if msg is None:
                return None
            if msg.get("method") == "account/rateLimits/updated":
                params = msg.get("params")
                if isinstance(params, dict):
                    self.notifications.append(params)
            if msg.get("id") == target_id:
                return msg


def _error_text(resp: dict[str, Any] | None, default: str) -> str:
    err = (resp or {}).get("error")
    return str(err.get("message") or default) if isinstance(err, dict) else default


def read_codex_usage(timeout: float = _CODEX_TIMEOUT) -> Snapshot:
    """Rate-limit windows of Codex through `codex app-server`."""
    exe = shutil.which("codex")
    if exe is None:
        return _unknown("codex", "codex is not installed.", status="unavailable")
    try:
        proc = subprocess.Popen(
            [exe, "app-server"],
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return _unknown("codex", f"Could not start codex app-server: {exc}")
    rpc = _JsonRpc(proc)
    deadline = time.monotonic() + timeout
    try:
        rpc.send(
            {
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "dlnet", "version": "0"}},
            }
        )
        init = rpc.wait_for(1, deadline)
        if init is None or "error" in init:
            return _unknown("codex", _error_text(init, "codex app-server did not initialize."))
        rpc.send({"method": "initialized"})
        rpc.send(
            {
                "id": 2,
                "method": "account/rateLimits/read",
                "params": {"excludeResetCreditDetails": True},
            }
        )
        resp = rpc.wait_for(2, deadline)
        if resp is None:
            return _unknown("codex", "codex app-server timed out reading rate limits.")
        if "error" in resp:
            return _unknown("codex", _error_text(resp, "Codex could not read rate limits."))
        result = resp.get("result")
        windows = parse_codex_rate_limits(result) if isinstance(result, dict) else []
        for note in rpc.notifications:
            windows = merge_codex_windows(windows, parse_codex_rate_limits(note))
        if not windows:
            return _unknown("codex", "Codex reported no rate-limit windows.")
        missing = any(w["used_percent"] is None for w in windows)
        return _snapshot(
            "codex", "partial" if missing else "ok", windows, "codex app-server",
            updated_at=int(time.time()),
        )  # fmt: skip
    except OSError as exc:
        return _unknown("codex", f"codex app-server communication failed: {exc}")
    finally:
        proc.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.communicate(timeout=1)


# --- agy ---------------------------------------------------------------------------------------
def _parse_agy_text(text: str) -> list[Window]:
    windows: list[Window] = []
    for index, line in enumerate(text.splitlines()):
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 3:
            continue
        group, name, val = parts[0], parts[1], parts[2]
        disabled = val.lower() == "disabled"
        used: float | None = None
        if not disabled and val.endswith("%"):
            with contextlib.suppress(ValueError):
                used = 100.0 - float(val[:-1])
        reset = parts[3] if len(parts) > 3 else ""
        windows.append(
            _window(
                f"agy-{index}",
                f"{group} · {name}" if group else name,
                used,
                _iso_to_epoch(reset),
                disabled=disabled,
                status="disabled" if disabled else "",
            )
        )
    return windows


def parse_agy_usage(stdout: str) -> list[Window]:
    """Windows of `agy usage --json` (or of its tab-separated text)."""
    try:
        payload = json.loads(stdout)
    except ValueError:
        return _parse_agy_text(stdout)
    if not isinstance(payload, dict):
        return []
    command = payload.get("command")
    data = command.get("data") if isinstance(command, dict) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    windows: list[Window] = []
    if isinstance(groups, list):
        multi = len(groups) > 1
        for group in groups:
            if not isinstance(group, dict):
                continue
            gname = str(group.get("name") or "").strip()
            for bucket in group.get("buckets") or []:
                if not isinstance(bucket, dict):
                    continue
                wkey = str(bucket.get("window") or "").strip()
                wlabel = _window_label(wkey, str(bucket.get("name") or wkey))
                disabled = bool(bucket.get("disabled"))
                remaining = _as_float(bucket.get("remaining_fraction"))
                used = (1.0 - remaining) * 100.0 if remaining is not None and not disabled else None
                bid = str(bucket.get("id") or "").strip() or (f"{gname}:{wkey}" if gname else wkey)
                windows.append(
                    _window(
                        bid,
                        f"{gname} · {wlabel}" if multi and gname else wlabel,
                        used,
                        _iso_to_epoch(bucket.get("reset_time")),
                        disabled=disabled,
                        status="disabled" if disabled else "",
                    )
                )
    if windows:
        return windows
    resp = payload.get("response")
    return _parse_agy_text(resp) if isinstance(resp, str) and resp.strip() else []


def read_agy_usage(timeout: float = _AGY_TIMEOUT) -> Snapshot:
    """Quota windows of agy through `agy usage --json`."""
    exe = shutil.which("agy")
    if exe is None:
        return _unknown("agy", "agy is not installed.", status="unavailable")
    try:
        proc = subprocess.Popen(
            [exe, "usage", "--json"],
            env=child_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return _unknown("agy", f"Could not start agy: {exc}")
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return _unknown("agy", "agy usage timed out.")
    if proc.returncode != 0:
        detail = (err or out).strip()[-300:] or f"exit {proc.returncode}"
        return _unknown("agy", f"agy usage failed: {detail}")
    windows = parse_agy_usage(out.strip())
    if not windows:
        return _unknown("agy", "agy reported no usage windows.")
    missing = any(not w["disabled"] and w["used_percent"] is None for w in windows)
    return _snapshot(
        "agy", "partial" if missing else "ok", windows, "agy usage", updated_at=int(time.time())
    )


# --- Claude ------------------------------------------------------------------------------------
def _utilization_to_percent(value: Any) -> float | None:
    num = _as_float(value)
    if num is None:
        return None
    # Claude reports a fraction (0.22 = 22%); a number above 1 is already a percent.
    return _clamp_percent(num * 100.0 if 0.0 <= num <= 1.0 else num)


def parse_claude_rate_limit_event(event: dict[str, Any]) -> list[Window]:
    """Windows of one `rate_limit_event` object of Claude's stream-json output."""
    info = event.get("rate_limit_info")
    if event.get("type") != "rate_limit_event" or not isinstance(info, dict):
        return []
    status = str(info.get("status") or "")
    windows: list[Window] = []
    seen: set[str] = set()
    unified = info.get("unifiedWindows")
    for key, item in unified.items() if isinstance(unified, dict) else []:
        if not isinstance(item, dict):
            continue
        used = _utilization_to_percent(item.get("utilization"))
        resets = _as_int(item.get("resetsAt"))
        if used is None and resets is None:
            continue
        seen.add(str(key))
        windows.append(_window(str(key), _window_label(str(key)), used, resets, status=status))
    rl_type = str(info.get("rateLimitType") or "").strip()
    if rl_type and rl_type not in seen:
        used = _utilization_to_percent(info.get("utilization"))
        resets = _as_int(info.get("resetsAt"))
        if used is not None or resets is not None:
            windows.append(_window(rl_type, _window_label(rl_type), used, resets, status=status))
    return windows


def parse_claude_statusline_payload(payload: dict[str, Any]) -> list[Window]:
    """Windows of the `rate_limits` object Claude passes to a `statusLine` command."""
    limits = payload.get("rate_limits")
    windows: list[Window] = []
    for key, item in limits.items() if isinstance(limits, dict) else []:
        if not isinstance(item, dict):
            continue
        used = _as_float(item.get("used_percentage"))
        resets = _as_int(item.get("resets_at"))
        if used is not None or resets is not None:
            windows.append(_window(str(key), _window_label(str(key)), used, resets))
    return windows


def claude_usage_path(config_dir: Path) -> Path:
    return config_dir / "status" / "usage_claude.json"


def claude_statusline_settings(config_dir: Path) -> str:
    """Write the session-only statusLine helper and return the JSON for `claude --settings`.

    `~/.claude/settings.json` is never read or modified: the setting lives only on the command line
    of the sessions DLNet starts.
    """
    status_dir = config_dir / "status"
    script = status_dir / "claude_statusline.py"
    frozen = bool(getattr(sys, "frozen", False))
    # the installed program is `dlnet`, not a Python: it runs the script through `run-script`
    python = "/usr/bin/env python3" if frozen else sys.executable
    _atomic_write(
        script,
        _STATUSLINE_SCRIPT.format(python=python, out_path=str(claude_usage_path(config_dir))),
    )
    script.chmod(0o700)
    command = str(script)
    if frozen:
        argv = [sys.executable, "run-script", command]  # a shell runs it
        command = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
    return json.dumps({"statusLine": {"type": "command", "command": command}})


def _current(win: dict[str, Any]) -> dict[str, Any]:
    """`win`, without its numbers once it has ended: they say nothing about the next window."""
    ends = _as_int(win.get("resets_at"))
    if ends is None or ends > time.time():
        return win
    return {**win, "used_percent": None, "resets_at": None, "status": ""}


def record_claude_usage(
    config_dir: Path, windows: list[Window] | list[dict[str, Any]], *, source: str = "claude stream"
) -> Snapshot:
    """Merge observed Claude windows into the usage file (a missing number keeps the old one)."""
    path = claude_usage_path(config_dir)
    known: dict[str, dict[str, Any]] = {}
    with contextlib.suppress(OSError, ValueError, AttributeError, TypeError, KeyError):
        for item in json.loads(path.read_text(encoding="utf-8")).get("windows") or []:
            known[str(item["id"])] = item
    for win in windows:
        wid = str(win.get("id") or "")
        if not wid:
            continue
        prev = _current(known.get(wid, {}))
        known[wid] = {
            "id": wid,
            "label": win.get("label") or prev.get("label") or _window_label(wid),
            "used_percent": (
                win["used_percent"]
                if win.get("used_percent") is not None
                else prev.get("used_percent")
            ),
            "resets_at": (
                win["resets_at"] if win.get("resets_at") is not None else prev.get("resets_at")
            ),
            "disabled": bool(win.get("disabled", False)),
            "status": str(win.get("status") or prev.get("status") or ""),
        }
    payload = {"windows": list(known.values()), "source": source, "updated_at": int(time.time())}
    _atomic_write(path, json.dumps(payload, indent=2))
    return read_claude_usage(config_dir)


def read_claude_usage(config_dir: Path) -> Snapshot:
    """The last Claude windows observed in DLNet's own sessions (unknown until a turn ran)."""
    if shutil.which("claude") is None:
        return _unknown("claude", "claude is not installed.", status="unavailable")
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(claude_usage_path(config_dir).read_text(encoding="utf-8"))
        windows = data.get("windows") if isinstance(data, dict) else None
        if isinstance(windows, list) and windows:
            windows = [_current(w) for w in windows]
            partial = any(w.get("used_percent") is None for w in windows) or len(windows) < 2
            return _snapshot(
                "claude",
                "partial" if partial else "ok",
                windows,
                str(data.get("source") or "claude stream"),
                "Observed from DLNet's own Claude sessions; some windows may be absent."
                if partial
                else "",
                _as_int(data.get("updated_at")),
            )
    return _unknown(
        "claude", "Unknown until a Claude turn runs in DLNet (numbers may be incomplete)."
    )


# --- tracker -----------------------------------------------------------------------------------
class UsageTracker:
    """Usage of every agent with a short TTL cache (Claude is a local file: always re-read)."""

    def __init__(
        self,
        config_dir: Path,
        *,
        ttl: float = DEFAULT_TTL,
        clock: Callable[[], float] = time.monotonic,
        codex_timeout: float = _CODEX_TIMEOUT,
        agy_timeout: float = _AGY_TIMEOUT,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.ttl = ttl
        self._clock = clock
        self._codex_timeout = codex_timeout
        self._agy_timeout = agy_timeout
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, Snapshot]] = {}

    def record_claude(
        self, windows: list[Window] | list[dict[str, Any]], *, source: str = "claude stream"
    ) -> Snapshot:
        return record_claude_usage(self.config_dir, windows, source=source)

    def _fetch(self, provider: str) -> Snapshot:
        if provider == "claude":
            return read_claude_usage(self.config_dir)
        if provider == "codex":
            return read_codex_usage(self._codex_timeout)
        return read_agy_usage(self._agy_timeout)

    def _cached(self, provider: str) -> Snapshot | None:
        with self._lock:
            hit = self._cache.get(provider)
        if hit is not None and self._clock() - hit[0] < self.ttl:
            return hit[1]
        return None

    def _store(self, provider: str, snap: Snapshot) -> None:
        with self._lock:
            self._cache[provider] = (self._clock(), snap)

    def get(self, provider: str, *, refresh: bool = False) -> Snapshot:
        if not refresh and provider != "claude":
            cached = self._cached(provider)
            if cached is not None:
                return cached
        snap = self._fetch(provider)
        self._store(provider, snap)
        return snap

    def snapshot(
        self, *, providers: tuple[str, ...] = PROVIDERS, refresh: bool = False
    ) -> dict[str, Any]:
        wanted = [p for p in providers if p in PROVIDERS]
        with ThreadPoolExecutor(max_workers=len(wanted) or 1) as pool:
            futures = {p: pool.submit(self.get, p, refresh=refresh) for p in wanted}
            agents = {p: f.result() for p, f in futures.items()}
        return {"agents": agents, "checked_at": int(time.time())}


# --- tokens of a session -----------------------------------------------------------------------
def _int(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _tokens(
    input_tokens: int,
    cache_read: int,
    cache_write: int,
    output_tokens: int,
    context_tokens: int,
    window: int | None,
) -> TokenUsage | None:
    if input_tokens + cache_read + cache_write + output_tokens <= 0:
        return None
    percent = _clamp_percent(context_tokens / window * 100.0) if window else None
    return {
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "output_tokens": output_tokens,
        "context_tokens": context_tokens,
        "context_window": window or None,
        "context_percent": percent,
    }


def context_tokens(provider: str, usage: dict[str, Any]) -> int:
    """What the context holds after a request, from its token counts. Claude counts the cached tokens
    apart from `input_tokens`, codex inside. agy says neither, but its `total_tokens` tells: what is
    left of it without the output (its `input_tokens` when there is no total)."""
    inp = _int(usage.get("input_tokens"))
    if provider == "claude":
        return (
            inp
            + _int(usage.get("cache_read_input_tokens"))
            + _int(usage.get("cache_creation_input_tokens"))
        )
    if provider == "agy":
        made = _int(usage.get("output_tokens")) + _int(usage.get("thinking_tokens"))
        return max(inp, _int(usage.get("total_tokens")) - made)
    return inp


def _claude_tokens(events: Iterable[Any], window: int | None) -> TokenUsage | None:
    last_usage: dict[str, Any] = {}
    result: dict[str, Any] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "assistant":
            message = event.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            if isinstance(usage, dict) and usage:
                last_usage = usage
        elif event.get("type") == "result":
            result = event
    totals = result.get("usage") if isinstance(result.get("usage"), dict) else last_usage
    if not totals:
        return None
    models = result.get("modelUsage")
    for item in models.values() if isinstance(models, dict) else []:
        found = item.get("contextWindow") if isinstance(item, dict) else None
        if isinstance(found, int) and not isinstance(found, bool):
            window = found
            break
    return _tokens(
        _int(totals.get("input_tokens")),
        _int(totals.get("cache_read_input_tokens")),
        _int(totals.get("cache_creation_input_tokens")),
        _int(totals.get("output_tokens")),
        context_tokens(
            "claude", last_usage or totals
        ),  # the last request is what the context holds now
        window,
    )


def _openai_style_tokens(
    provider: str, events: Iterable[Any], window: int | None
) -> TokenUsage | None:
    """Codex (`turn.completed`) and agy (its one JSON document)."""
    usage: Any = None
    for event in events:
        if isinstance(event, dict) and isinstance(event.get("usage"), dict):
            usage = event["usage"]
    if not isinstance(usage, dict):
        return None
    return _tokens(
        _int(usage.get("input_tokens")),
        _int(usage.get("cached_input_tokens") or usage.get("cache_read_tokens")),
        0,
        _int(usage.get("output_tokens")),
        context_tokens(provider, usage),
        window,
    )


def turn_tokens(
    provider: str, events: Iterable[Any], context_window: int | None = None
) -> TokenUsage | None:
    """Tokens of one turn from its stream events, or None when the agent reported none.

    `context_window` is used when the stream does not state it (Claude states it in the result).
    """
    if provider == "claude":
        return _claude_tokens(events, context_window)
    if provider in ("codex", "agy"):
        return _openai_style_tokens(provider, events, context_window)
    return None


def accumulate_tokens(prev: TokenUsage | None, turn: TokenUsage) -> TokenUsage:
    """Session totals: tokens add up; the context is that of the latest turn."""
    if prev is None:
        return dict(turn)  # type: ignore[return-value]
    window = turn["context_window"] or prev["context_window"]
    context = turn["context_tokens"]
    return {
        "input_tokens": prev["input_tokens"] + turn["input_tokens"],
        "cache_read_tokens": prev["cache_read_tokens"] + turn["cache_read_tokens"],
        "cache_write_tokens": prev["cache_write_tokens"] + turn["cache_write_tokens"],
        "output_tokens": prev["output_tokens"] + turn["output_tokens"],
        "context_tokens": context,
        "context_window": window,
        "context_percent": _clamp_percent(context / window * 100.0) if window else None,
    }
