"""Usage windows of each agent and per-session tokens; anything unreported is None, never 0%."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from chat_fakes_mu import fake_cli, fixture_json, fixture_text, only_path

from dlnet.chat import usage


@pytest.fixture
def bin_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "bin"
    d.mkdir()
    only_path(monkeypatch, d)
    return d


def by_id(windows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {w["id"]: w for w in windows}


# --- Claude ------------------------------------------------------------------------------------
def test_claude_rate_limit_event_from_a_real_stream() -> None:
    wins = by_id(usage.parse_claude_rate_limit_event(fixture_json("claude_rate_limit_event.json")))
    assert set(wins) == {"five_hour", "seven_day"}
    assert wins["five_hour"]["used_percent"] == 22.0
    assert wins["five_hour"]["label"] == "5-hour"
    assert wins["five_hour"]["resets_at"] == 1797405600
    assert wins["seven_day"]["used_percent"] == 67.0
    assert wins["seven_day"]["label"] == "7-day"


def test_claude_rate_limit_event_edge_cases() -> None:
    parse = usage.parse_claude_rate_limit_event
    assert parse({"type": "assistant"}) == []
    assert parse({"type": "rate_limit_event", "rate_limit_info": "x"}) == []
    # no unified windows: the top-level type is the window; 50 is already a percent
    top = parse(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {
                "rateLimitType": "five_hour",
                "utilization": 50,
                "resetsAt": 7,
                "status": "allowed",
            },
        }
    )
    assert top == [
        {
            "id": "five_hour",
            "label": "5-hour",
            "used_percent": 50.0,
            "resets_at": 7,
            "disabled": False,
            "status": "allowed",
        }
    ]
    # a top-level type without numbers adds nothing; a unified entry without numbers is skipped
    assert (
        parse(
            {
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "rateLimitType": "seven_day",
                    "unifiedWindows": {"a": "x", "b": {"status": "allowed"}},
                },
            }
        )
        == []
    )
    # utilization missing but a reset time is known: percent stays unknown (None, not 0)
    [w] = parse(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"unifiedWindows": {"weekly": {"resetsAt": 9}}},
        }
    )
    assert w["used_percent"] is None and w["resets_at"] == 9 and w["label"] == "Weekly"
    # an unknown key keeps its own name as label; percent above 100 is clamped
    [x] = parse(
        {
            "type": "rate_limit_event",
            "rate_limit_info": {"unifiedWindows": {"odd_key": {"utilization": 250}}},
        }
    )
    assert x["label"] == "odd key" and x["used_percent"] == 100.0


def test_claude_statusline_payload() -> None:
    parse = usage.parse_claude_statusline_payload
    assert parse({}) == []
    wins = by_id(
        parse(
            {
                "rate_limits": {
                    "five_hour": {"used_percentage": 12.34, "resets_at": 5},
                    "seven_day": {"used_percentage": 140},
                    "odd": {"x": 1},
                    "bad": 3,
                }
            }
        )
    )
    assert wins["five_hour"]["used_percent"] == 12.3
    assert wins["seven_day"]["used_percent"] == 100.0
    assert wins["seven_day"]["resets_at"] is None
    assert set(wins) == {"five_hour", "seven_day"}
    [only_reset] = parse({"rate_limits": {"seven_day": {"resets_at": 4}}})
    assert only_reset["used_percent"] is None and only_reset["resets_at"] == 4


def test_claude_statusline_script_is_session_only(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    settings_file = home / ".claude" / "settings.json"
    settings_file.write_text("{}", encoding="utf-8")
    raw = usage.claude_statusline_settings(cfg)
    settings = json.loads(raw)
    cmd = Path(settings["statusLine"]["command"])
    assert settings["statusLine"]["type"] == "command"
    assert cmd.parent == cfg / "status" and os.access(cmd, os.X_OK)
    assert cmd.read_text(encoding="utf-8").startswith(f"#!{sys.executable}")

    def feed(payload: str) -> None:
        subprocess.run([str(cmd)], input=payload, text=True, check=True, env={"HOME": str(home)})

    out = usage.claude_usage_path(cfg)
    feed("")
    feed("not json")
    feed(json.dumps({"rate_limits": {}}))
    feed(json.dumps({"rate_limits": {"five_hour": 3, "x": {}}}))
    assert not out.exists()
    feed(json.dumps({"rate_limits": {"five_hour": {"used_percentage": 40, "resets_at": 11}}}))
    feed(json.dumps({"rate_limits": {"seven_day": {"used_percentage": 5.55, "resets_at": 12}}}))
    wins = by_id(json.loads(out.read_text(encoding="utf-8"))["windows"])
    assert wins["five_hour"]["used_percent"] == 40.0 and wins["five_hour"]["label"] == "5-hour"
    assert wins["seven_day"]["used_percent"] == 5.5 or wins["seven_day"]["used_percent"] == 5.6
    assert settings_file.read_text(encoding="utf-8") == "{}"  # the user's settings are untouched
    assert not (home / ".claude" / "settings.local.json").exists()
    # a corrupt earlier file is replaced, not fatal
    out.write_text("{broken", encoding="utf-8")
    feed(json.dumps({"rate_limits": {"five_hour": {"used_percentage": 1}}}))
    assert json.loads(out.read_text(encoding="utf-8"))["windows"][0]["used_percent"] == 1.0


def test_claude_record_and_read(
    tmp_path: Path, bin_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        usage.time, "time", lambda: 1797400000.0
    )  # before the windows of the fixture end
    cfg = tmp_path / "cfg"
    snap = usage.read_claude_usage(cfg)
    assert snap["status"] == "unavailable" and snap["windows"] == []
    fake_cli(bin_dir, "claude", "pass")
    snap = usage.read_claude_usage(cfg)
    assert snap["status"] == "unknown" and snap["windows"] == [] and "Unknown until" in snap["note"]
    wins = usage.parse_claude_rate_limit_event(fixture_json("claude_rate_limit_event.json"))
    snap = usage.record_claude_usage(cfg, wins)
    assert snap["status"] == "ok" and snap["source"] == "claude stream" and snap["note"] == ""
    assert isinstance(snap["updated_at"], int)
    # a later event that does not know the percent keeps the earlier numbers
    sparse = [
        {"id": "five_hour", "label": "", "used_percent": None, "resets_at": None},
        {"id": "", "used_percent": 1.0},
    ]
    snap = usage.record_claude_usage(cfg, sparse, source="x")
    got = by_id(snap["windows"])
    assert got["five_hour"]["used_percent"] == 22.0 and got["five_hour"]["resets_at"] == 1797405600
    assert got["five_hour"]["label"] == "5-hour" and snap["source"] == "x"
    # one window only (or an unknown percent) is partial
    path = usage.claude_usage_path(cfg)
    path.write_text(
        json.dumps({"windows": [{"id": "five_hour", "used_percent": None}], "updated_at": 3}),
        encoding="utf-8",
    )
    snap = usage.read_claude_usage(cfg)
    assert snap["status"] == "partial" and "may be absent" in snap["note"]
    assert snap["windows"][0]["used_percent"] is None
    for bad in ("{broken", json.dumps({"windows": []}), json.dumps([1])):
        path.write_text(bad, encoding="utf-8")
        assert usage.read_claude_usage(cfg)["status"] == "unknown"


# --- Codex -------------------------------------------------------------------------------------
def codex_script(mode: str) -> str:
    """A fake `codex app-server`: JSON-RPC lines on stdin/stdout."""
    read = fixture_text("codex_rate_limits_read.json").strip()
    err = fixture_text("codex_app_server_auth_error.json").strip()
    return f"""
MODE = {mode!r}
READ = {read!r}
ERR = {err!r}
assert sys.argv[1:] == ['app-server'], sys.argv
def out(obj):
    sys.stdout.write(json.dumps(obj) + "\\n"); sys.stdout.flush()
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        if MODE == "init_error":
            out({{"id": msg["id"], "error": {{"message": "nope"}}}}); continue
        if MODE == "init_error_nomsg":
            out({{"id": msg["id"], "error": {{}}}}); continue
        if MODE == "eof":
            sys.exit(0)
        sys.stdout.write("garbage line\\n[1, 2]\\n\\n")
        out({{"id": msg["id"], "result": {{"userAgent": "x"}}}})
    elif method == "account/rateLimits/read":
        assert msg["params"] == {{"excludeResetCreditDetails": True}}
        if MODE == "silent":
            continue
        if MODE == "auth_error":
            e = json.loads(ERR); e["id"] = msg["id"]; out(e); continue
        if MODE == "error_nomsg":
            out({{"id": msg["id"], "error": {{}}}}); continue
        if MODE == "empty":
            out({{"id": msg["id"], "result": {{}}}}); continue
        if MODE == "bad_result":
            out({{"id": msg["id"], "result": 5}}); continue
        res = json.loads(READ)["result"]
        if MODE == "multi":
            snap = res["rateLimits"]
            res = {{"rateLimitsByLimitId": {{"codex": snap, "spark": dict(snap, limitName="Spark")}}}}
        if MODE == "partial":
            res["rateLimits"]["primary"].pop("usedPercent")
            res["rateLimitsByLimitId"]["codex"]["primary"].pop("usedPercent")
        if MODE == "bad_update":
            out({{"method": "account/rateLimits/updated", "params": 5}})
        if MODE == "with_update":
            out({{"method": "account/rateLimits/updated", "params": {{"rateLimits": {{
                "primary": {{"usedPercent": 55, "windowDurationMins": 300}},
                "secondary": {{"windowDurationMins": 10080, "resetsAt": 1}}}}}}}})
        out({{"id": msg["id"], "result": res}})
        if MODE != "eof_after":
            continue
        sys.exit(0)
"""


def test_codex_not_installed(bin_dir: Path) -> None:
    snap = usage.read_codex_usage()
    assert snap["status"] == "unavailable" and snap["windows"] == []


def test_codex_windows_from_app_server(bin_dir: Path) -> None:
    fake_cli(bin_dir, "codex", codex_script("ok"))
    snap = usage.read_codex_usage(timeout=10)
    assert snap["status"] == "ok" and snap["source"] == "codex app-server"
    wins = by_id(snap["windows"])
    assert wins["primary"]["label"] == "5-hour" and wins["primary"]["used_percent"] == 31.0
    assert wins["primary"]["resets_at"] == 1797405600
    assert wins["secondary"]["label"] == "7-day" and wins["secondary"]["used_percent"] == 12.0


def test_codex_sparse_update_is_merged(bin_dir: Path) -> None:
    fake_cli(bin_dir, "codex", codex_script("with_update"))
    wins = by_id(usage.read_codex_usage(timeout=10)["windows"])
    assert wins["primary"]["used_percent"] == 55.0
    assert wins["primary"]["resets_at"] == 1797405600  # kept from the read
    assert wins["secondary"]["used_percent"] == 12.0  # update had no percent: not zeroed
    assert wins["secondary"]["resets_at"] == 1


def test_codex_ignores_a_malformed_update(bin_dir: Path) -> None:
    fake_cli(bin_dir, "codex", codex_script("bad_update"))
    snap = usage.read_codex_usage(timeout=10)
    assert snap["status"] == "ok" and by_id(snap["windows"])["primary"]["used_percent"] == 31.0


def test_failed_atomic_write_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(src: str, dst: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(usage.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        usage._atomic_write(tmp_path / "x" / "u.json", "{}")
    assert list((tmp_path / "x").iterdir()) == []


def test_codex_partial_and_multi(bin_dir: Path) -> None:
    fake_cli(bin_dir, "codex", codex_script("partial"))
    snap = usage.read_codex_usage(timeout=10)
    assert snap["status"] == "partial"
    assert by_id(snap["windows"])["primary"]["used_percent"] is None
    fake_cli(bin_dir, "codex", codex_script("multi"))
    snap = usage.read_codex_usage(timeout=10)
    labels = sorted(w["label"] for w in snap["windows"])
    assert "Spark · 5-hour" in labels and "codex · 5-hour" in labels
    assert "spark:primary" in by_id(snap["windows"])


@pytest.mark.parametrize(
    ("mode", "note"),
    [
        ("init_error", "nope"),
        ("init_error_nomsg", "did not initialize"),
        ("eof", "did not initialize"),
        ("silent", "timed out"),
        ("auth_error", "authentication required"),
        ("error_nomsg", "could not read rate limits"),
        ("empty", "no rate-limit windows"),
        ("bad_result", "no rate-limit windows"),
    ],
)
def test_codex_failures_are_unknown_with_a_note(bin_dir: Path, mode: str, note: str) -> None:
    fake_cli(bin_dir, "codex", codex_script(mode))
    snap = usage.read_codex_usage(timeout=1.5)
    assert snap["status"] == "unknown" and snap["windows"] == []
    assert note in snap["note"]


def test_codex_cannot_start(bin_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cli(bin_dir, "codex", "pass")

    def boom(*a: Any, **k: Any) -> Any:
        raise OSError("no exec")

    monkeypatch.setattr(usage.subprocess, "Popen", boom)
    assert "Could not start" in usage.read_codex_usage()["note"]


def test_codex_pipe_breaks(bin_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cli(bin_dir, "codex", "pass")

    class Pipe:
        def write(self, text: str) -> None:
            raise BrokenPipeError("closed")

        def flush(self) -> None:
            return None

    class Proc:
        stdin = Pipe()
        stdout = iter(())

        def kill(self) -> None:
            return None

        def communicate(self, timeout: float) -> None:
            return None

    monkeypatch.setattr(usage.subprocess, "Popen", lambda *a, **k: Proc())
    snap = usage.read_codex_usage(timeout=1)
    assert snap["status"] == "unknown" and "communication failed" in snap["note"]


def test_codex_parse_variants() -> None:
    assert usage.parse_codex_rate_limits({}) == []
    assert usage.parse_codex_rate_limits({"rateLimits": "x"}) == []
    assert usage.parse_codex_rate_limits({"rateLimitsByLimitId": {"a": "x"}}) == []
    snap = {"primary": {"usedPercent": 10}, "secondary": "x", "rateLimitReachedType": "primary"}
    [w] = usage.parse_codex_rate_limits({"rateLimits": snap})
    assert (w["label"], w["status"], w["resets_at"]) == ("Primary", "primary", None)
    # one named limit keeps plain labels; durations that are not 5 h / 7 d are spelled out
    one = {
        "rateLimitsByLimitId": {
            "codex": {"primary": {"usedPercent": 1, "windowDurationMins": 1440}}
        }
    }
    assert usage.parse_codex_rate_limits(one)[0]["label"] == "1-day"
    odd = usage.parse_codex_rate_limits(
        {"rateLimits": {"primary": {"usedPercent": 1, "windowDurationMins": 90}}}
    )
    assert odd[0]["label"] == "90m"
    hours = usage.parse_codex_rate_limits(
        {"rateLimits": {"primary": {"usedPercent": 1, "windowDurationMins": 120}}}
    )
    assert hours[0]["label"] == "2-hour"
    zero = usage.parse_codex_rate_limits(
        {"rateLimits": {"primary": {"usedPercent": 1, "windowDurationMins": 0}}}
    )
    assert zero[0]["label"] == "Primary"


def test_codex_merge_windows() -> None:
    merged = usage.merge_codex_windows(
        [{"id": "a", "label": "A", "used_percent": 5.0, "resets_at": 1, "status": "s"}],
        [{"id": "a", "label": "", "used_percent": None, "resets_at": None, "status": ""}, {}],
    )
    assert merged == [{"id": "a", "label": "A", "used_percent": 5.0, "resets_at": 1, "status": "s"}]
    added = usage.merge_codex_windows([{"label": "no id"}], [{"id": "b", "used_percent": 1.0}])
    assert [w["id"] for w in added] == ["b"]


# --- agy ---------------------------------------------------------------------------------------
def test_agy_json_fixture() -> None:
    wins = by_id(usage.parse_agy_usage(fixture_text("agy_usage.json")))
    assert wins["gemini-5h"]["used_percent"] == 25.0
    assert wins["gemini-5h"]["label"] == "5-hour"
    assert wins["gemini-5h"]["resets_at"] == 1797415200
    assert wins["gemini-7d"]["used_percent"] is None and wins["gemini-7d"]["disabled"] is True
    assert wins["gemini-7d"]["status"] == "disabled"


def test_agy_parse_variants() -> None:
    parse = usage.parse_agy_usage
    assert parse("[1]") == []
    assert parse(json.dumps({"command": {"data": {"groups": []}}})) == []
    groups = {
        "command": {
            "data": {
                "groups": [
                    "bad",
                    {
                        "name": "A",
                        "buckets": ["bad", {"window": "weekly", "remaining_fraction": 1}],
                    },
                    {"name": "B", "buckets": [{"id": "b1", "name": "Custom"}]},
                    {"buckets": None},
                ]
            }
        }
    }
    got = parse(json.dumps(groups))
    assert [w["label"] for w in got] == ["A · Weekly", "B · Custom"]
    assert got[0]["used_percent"] == 0.0  # fully remaining is 0% used, reported by agy
    assert got[1]["used_percent"] is None and got[1]["id"] == "b1"
    assert got[0]["id"] == "A:weekly" and got[0]["resets_at"] is None
    text = "G1\tfive\t80%\t2026-12-16T10:00:00Z\nG2\tseven\tdisabled\nshort\n\tname\tx"
    wins = parse(json.dumps({"response": text}))
    assert [w["used_percent"] for w in wins] == [20.0, None, None]
    assert wins[1]["disabled"] is True and wins[0]["resets_at"] == 1797415200
    assert wins[2]["label"] == "name"
    assert parse(text)[0]["label"] == "G1 · five"
    assert parse("G\tn\tabc%")[0]["used_percent"] is None
    assert parse(json.dumps({"response": "  "})) == []
    assert parse("G\tn\t10%\tnot-a-date")[0]["resets_at"] is None
    assert parse("G\tn\t10%\t")[0]["resets_at"] is None


def test_read_agy_usage(bin_dir: Path) -> None:
    assert usage.read_agy_usage()["status"] == "unavailable"
    body = f"assert sys.argv[1:] == ['usage', '--json']\nprint({fixture_text('agy_usage.json')!r})"
    fake_cli(bin_dir, "agy", body)
    snap = usage.read_agy_usage(timeout=10)
    assert snap["status"] == "ok" and snap["source"] == "agy usage"
    assert len(snap["windows"]) == 2


def test_read_agy_usage_failures(bin_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cli(
        bin_dir,
        "agy",
        "print('Error: Please sign in to view account usage.', file=sys.stderr)\nsys.exit(1)",
    )
    snap = usage.read_agy_usage(timeout=10)
    assert snap["status"] == "unknown" and "Please sign in" in snap["note"]
    fake_cli(bin_dir, "agy", "sys.exit(2)")
    assert "exit 2" in usage.read_agy_usage(timeout=10)["note"]
    fake_cli(bin_dir, "agy", "print('{}')")
    assert "no usage windows" in usage.read_agy_usage(timeout=10)["note"]
    fake_cli(bin_dir, "agy", "import time\ntime.sleep(30)")
    assert "timed out" in usage.read_agy_usage(timeout=0.3)["note"]

    def boom(*a: Any, **k: Any) -> Any:
        raise OSError("no exec")

    monkeypatch.setattr(usage.subprocess, "Popen", boom)
    assert "Could not start agy" in usage.read_agy_usage()["note"]


def test_read_agy_usage_partial(bin_dir: Path) -> None:
    payload = {"command": {"data": {"groups": [{"buckets": [{"id": "x", "window": "weekly"}]}]}}}
    fake_cli(bin_dir, "agy", f"print({json.dumps(payload)!r})")
    snap = usage.read_agy_usage(timeout=10)
    assert snap["status"] == "partial" and snap["windows"][0]["used_percent"] is None


# --- tracker -----------------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_tracker_ttl_refresh_and_order(tmp_path: Path, bin_dir: Path) -> None:
    fake_cli(bin_dir, "claude", "pass")
    fake_cli(bin_dir, "codex", codex_script("ok"))
    agy_count = tmp_path / "agy.count"
    agy_count.write_text("0")
    body = (
        f"p = {str(agy_count)!r}\nn = int(open(p).read()) + 1\nopen(p, 'w').write(str(n))\n"
        f"print({fixture_text('agy_usage.json')!r})"
    )
    fake_cli(bin_dir, "agy", body)
    clock = Clock()
    tracker = usage.UsageTracker(
        tmp_path / "cfg", ttl=30, clock=clock, codex_timeout=10, agy_timeout=10
    )
    snap = tracker.snapshot()
    assert list(snap["agents"]) == ["claude", "codex", "agy"]
    assert snap["agents"]["claude"]["status"] == "unknown"
    assert snap["agents"]["codex"]["status"] == "ok" and snap["agents"]["agy"]["status"] == "ok"
    assert isinstance(snap["checked_at"], int)
    clock.t = 10
    tracker.snapshot(providers=("agy", "bogus"))
    tracker.get("agy")
    assert int(agy_count.read_text()) == 1  # inside the TTL: cached
    tracker.snapshot(refresh=True, providers=("agy",))
    assert int(agy_count.read_text()) == 2
    clock.t = 100
    tracker.get("agy")
    assert int(agy_count.read_text()) == 3  # past the TTL
    tracker.get("agy", refresh=True)
    assert int(agy_count.read_text()) == 4


def test_tracker_claude_is_always_read_from_disk(
    tmp_path: Path, bin_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        usage.time, "time", lambda: 1797400000.0
    )  # before the windows of the fixture end
    fake_cli(bin_dir, "claude", "pass")
    tracker = usage.UsageTracker(tmp_path / "cfg", clock=Clock())
    assert tracker.get("claude")["windows"] == []
    wins = usage.parse_claude_rate_limit_event(fixture_json("claude_rate_limit_event.json"))
    snap = tracker.record_claude(wins)
    assert snap["status"] == "ok"
    assert tracker.snapshot(providers=("claude",))["agents"]["claude"]["status"] == "ok"
    assert tracker.get("claude")["windows"] == snap["windows"]


# --- tokens ------------------------------------------------------------------------------------
def test_claude_tokens_from_a_real_stream() -> None:
    events = [fixture_json("claude_assistant.json"), fixture_json("claude_result.json")]
    t = usage.turn_tokens("claude", events)
    assert t is not None
    assert t["input_tokens"] == 2 and t["output_tokens"] == 30
    assert t["cache_read_tokens"] == 9444 and t["cache_write_tokens"] == 19305
    assert t["context_tokens"] == 2 + 9444 + 19305
    assert t["context_window"] == 1000000
    assert t["context_percent"] == 2.9


def test_claude_tokens_without_result_or_window() -> None:
    assistant = fixture_json("claude_assistant.json")
    t = usage.turn_tokens("claude", [assistant])
    assert t is not None and t["output_tokens"] == 8
    assert t["context_window"] is None and t["context_percent"] is None
    assert usage.turn_tokens("claude", [fixture_json("claude_rate_limit_event.json")]) is None
    result = fixture_json("claude_result.json")
    result["modelUsage"] = {"a": {"contextWindow": "x"}, "b": {"contextWindow": 200000}, "c": 1}
    t2 = usage.turn_tokens("claude", [result])
    assert t2 is not None and t2["context_window"] == 200000
    # a result with usage but no model usage: the window argument fills in
    del result["modelUsage"]
    t3 = usage.turn_tokens("claude", [result], context_window=100000)
    assert t3 is not None and t3["context_window"] == 100000
    # a stream whose assistant message has no usage uses the result's numbers for context
    noassist = {"type": "assistant", "message": {"content": []}}
    t4 = usage.turn_tokens("claude", [noassist, result])
    assert t4 is not None and t4["context_tokens"] == 2 + 9444 + 19305
    assert usage.turn_tokens("claude", [{"type": "result", "usage": {}}]) is None
    assert usage.turn_tokens("claude", ["x", {"type": "assistant", "message": "x"}]) is None


def test_codex_tokens_do_not_double_count_cache() -> None:
    t = usage.turn_tokens(
        "codex", [fixture_json("codex_turn_completed.json")], context_window=500000
    )
    assert t is not None
    assert t["input_tokens"] == 12000 and t["cache_read_tokens"] == 9000
    assert t["output_tokens"] == 150
    assert t["context_tokens"] == 12000  # codex counts cached tokens inside input_tokens
    assert t["context_percent"] == 2.4
    no_window = usage.turn_tokens("codex", [fixture_json("codex_turn_completed.json")])
    assert no_window is not None and no_window["context_percent"] is None
    assert usage.turn_tokens("codex", [{"type": "turn.started"}]) is None
    assert usage.turn_tokens("codex", [{"type": "turn.completed", "usage": 5}]) is None


def test_agy_tokens_use_a_usage_object_when_present() -> None:
    assert usage.turn_tokens("agy", [{"type": "result"}]) is None
    t = usage.turn_tokens("agy", [{"usage": {"input_tokens": 7, "output_tokens": 2}}], 1000)
    assert t is not None and t["context_tokens"] == 7 and t["context_percent"] == 0.7
    assert usage.turn_tokens("nope", [{"usage": {"input_tokens": 7}}]) is None
    zero = usage.turn_tokens("agy", [{"usage": {"input_tokens": 0, "output_tokens": 0}}])
    assert zero is None


def test_accumulate_tokens() -> None:
    first = usage.turn_tokens("codex", [fixture_json("codex_turn_completed.json")], 500000)
    assert first is not None
    assert usage.accumulate_tokens(None, first) == first
    second = dict(first, input_tokens=20000, context_tokens=20000, output_tokens=50)
    total = usage.accumulate_tokens(first, second)  # type: ignore[arg-type]
    assert total["input_tokens"] == 32000 and total["output_tokens"] == 200
    assert total["cache_read_tokens"] == 18000
    assert total["context_tokens"] == 20000  # the context is the latest turn's, not a sum
    assert total["context_percent"] == 4.0
    nowin = dict(second, context_window=None, context_percent=None)
    again = usage.accumulate_tokens(first, nowin)  # type: ignore[arg-type]
    assert again["context_window"] == 500000
