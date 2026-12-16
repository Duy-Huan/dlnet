"""Live model pool: per provider API -> CLI -> config -> offline, labelled, cached 300 s."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from chat_fakes_mu import DATA, fake_cli, fixture_text, only_path

from dlnet.chat import models


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No provider key, no CLI on PATH, no network: every provider is offline."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    only_path(monkeypatch, bin_dir)
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    def no_network(url: str, headers: dict[str, str], timeout: float) -> Any:
        raise AssertionError(f"unexpected network call {url}")

    monkeypatch.setattr(models, "_http_json", no_network)
    return bin_dir


def pool(tmp_path: Path, clock: Clock | None = None, **kw: Any) -> models.ModelPool:
    return models.ModelPool(tmp_path / "cfg", clock=clock or Clock(), **kw)


def by_provider(payload: dict[str, Any], provider: str) -> list[dict[str, Any]]:
    return [m for m in payload["models"] if m["provider"] == provider]


def test_offline_everywhere_is_labelled(tmp_path: Path, env: Path) -> None:
    payload = pool(tmp_path).get_models()
    for provider in ("claude", "codex", "agy"):
        info = payload["providers"][provider]
        assert info["source"] == "offline"
        assert info["count"] == len(by_provider(payload, provider)) > 0
        assert "offline" in info["note"]
        for m in by_provider(payload, provider):
            assert m["source"] == "offline"
            for key in ("id", "label", "provider", "tier", "best_for", "source"):
                assert m[key]
    assert payload["cached"] is False
    assert isinstance(payload["fetched_at"], int)


def test_claude_api_is_live(tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-test")
    seen: dict[str, Any] = {}

    def http(url: str, headers: dict[str, str], timeout: float) -> Any:
        seen.update(url=url, headers=headers)
        return {"data": [{"id": "claude-opus-5-5", "display_name": "Claude Opus 5.5"}, {"x": 1}]}

    monkeypatch.setattr(models, "_http_json", http)
    payload = pool(tmp_path).get_models()
    assert seen["url"] == "https://api.anthropic.com/v1/models"
    assert seen["headers"]["x-api-key"] == "k-test"
    assert payload["providers"]["claude"] == {"source": "live", "count": 1, "note": ""}
    [m] = by_provider(payload, "claude")
    assert (m["id"], m["label"], m["source"]) == ("claude-opus-5-5", "Claude Opus 5.5", "live")
    assert m["tier"] == "Deep reasoning"


def test_claude_api_failure_falls_through_with_note(
    tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-test")

    def http(url: str, headers: dict[str, str], timeout: float) -> Any:
        raise OSError("HTTP 401")

    monkeypatch.setattr(models, "_http_json", http)
    info = pool(tmp_path).get_models()["providers"]["claude"]
    assert info["source"] == "offline"
    assert "anthropic api failed: HTTP 401" in info["note"]


def test_claude_api_empty_list_falls_through(
    tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k-test")
    monkeypatch.setattr(models, "_http_json", lambda *a, **k: {"data": "nope"})
    info = pool(tmp_path).get_models()["providers"]["claude"]
    assert info["source"] == "offline"
    assert "anthropic api returned no models" in info["note"]


def test_codex_api_filters_and_sorts(
    tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k-test")

    def http(url: str, headers: dict[str, str], timeout: float) -> Any:
        assert headers["Authorization"] == "Bearer k-test"
        assert url == "https://api.openai.com/v1/models"
        return {"data": [{"id": "whisper-1"}, {"id": "gpt-5.5"}, {"id": "o3"}, "bad", {"id": ""}]}

    monkeypatch.setattr(models, "_http_json", http)
    payload = pool(tmp_path).get_models()
    assert payload["providers"]["codex"]["source"] == "live"
    assert [m["id"] for m in by_provider(payload, "codex")] == ["o3", "gpt-5.5"]


def test_codex_api_failure_then_cli(
    tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k-test")
    monkeypatch.setattr(models, "_http_json", lambda *a, **k: {"data": [{"id": "whisper-1"}]})
    fake_cli(env, "codex", f"print(open({str(DATA / 'codex_models.json')!r}).read())")
    info = pool(tmp_path).get_models()["providers"]["codex"]
    assert info["source"] == "cli"
    assert "openai api returned no models" in info["note"]


def test_codex_cli_catalog(tmp_path: Path, env: Path) -> None:
    fake_cli(
        env,
        "codex",
        "assert sys.argv[1:] == ['debug', 'models']\n"
        f"print(open({str(DATA / 'codex_models.json')!r}).read())",
    )
    payload = pool(tmp_path).get_models()
    assert payload["providers"]["codex"]["source"] == "cli"
    got = by_provider(payload, "codex")
    catalog = json.loads(fixture_text("codex_models.json"))["models"]
    listed = [m for m in catalog if m["visibility"] == "list"]
    assert [m["id"] for m in got] == [
        m["slug"] for m in sorted(listed, key=lambda m: m["priority"])
    ]
    first = got[0]
    assert first["label"] == "GPT-6.2-Sol"
    assert first["source"] == "cli"
    assert first["context_window"] == listed[0]["context_window"]
    assert "low" in first["efforts"] and "max" in first["efforts"]
    assert payload["providers"]["codex"]["count"] == len(listed)


@pytest.mark.parametrize(
    "body",
    [
        "sys.exit(3)",
        "print('not json')",
        "print(json.dumps({'models': 5}))",
        "print(json.dumps({'models': [7, {'slug': ''}, {'slug': 'x', 'visibility': 'hide'}]}))",
    ],
)
def test_codex_cli_bad_answers_fall_to_offline(tmp_path: Path, env: Path, body: str) -> None:
    fake_cli(env, "codex", body)
    info = pool(tmp_path).get_models()["providers"]["codex"]
    assert info["source"] == "offline"
    assert "codex debug models" in info["note"]


def test_codex_cli_minimal_entry(tmp_path: Path, env: Path) -> None:
    body = "print(json.dumps({'models': [{'slug': 'gpt-x', 'visibility': 'list'}]}))"
    fake_cli(env, "codex", body)
    [m] = by_provider(pool(tmp_path).get_models(), "codex")
    assert (m["id"], m["label"], m["context_window"], m["efforts"]) == ("gpt-x", "gpt-x", None, [])


def test_cli_timeout_and_missing_binary(tmp_path: Path, env: Path) -> None:
    fake_cli(env, "agy", "import time\ntime.sleep(30)")
    info = pool(tmp_path, timeout=0.3).get_models()["providers"]["agy"]
    assert info["source"] == "offline"
    assert "agy models failed" in info["note"]


def test_agy_cli_lines(tmp_path: Path, env: Path) -> None:
    fake_cli(
        env,
        "agy",
        "assert sys.argv[1:] == ['models']\n"
        "print('Fetching available models...')\n"
        "print('MODEL  NOTE')\n"
        "print('gemini-3-pro  default')\n"
        "print('gemini-3-flash')\n"
        "print('')\n"
        "print('- not a model line!')",
    )
    payload = pool(tmp_path).get_models()
    assert payload["providers"]["agy"]["source"] == "cli"
    assert [m["id"] for m in by_provider(payload, "agy")] == ["gemini-3-pro", "gemini-3-flash"]
    assert by_provider(payload, "agy")[1]["tier"] == "Fast"


def test_agy_signed_out_falls_to_offline_and_says_so(tmp_path: Path, env: Path) -> None:
    fake_cli(
        env,
        "agy",
        "print('Fetching available models...')\n"
        "print('Error: Please sign in to view available models.', file=sys.stderr)\n"
        "sys.exit(1)",
    )
    info = pool(tmp_path).get_models()["providers"]["agy"]
    assert info["source"] == "offline"
    assert "Please sign in" in info["note"]


def test_agy_exit_zero_without_models(tmp_path: Path, env: Path) -> None:
    fake_cli(env, "agy", "print('Fetching available models...')")
    info = pool(tmp_path).get_models()["providers"]["agy"]
    assert info["source"] == "offline"
    assert "no models" in info["note"]


def test_agy_json_output_is_accepted_too(tmp_path: Path, env: Path) -> None:
    body = "print(json.dumps({'models': ['m-1', {'id': 'm-2', 'name': 'Model 2', 'tier': 'T'}]}))"
    fake_cli(env, "agy", body)
    got = by_provider(pool(tmp_path).get_models(), "agy")
    assert [(m["id"], m["label"]) for m in got] == [("m-1", "m-1"), ("m-2", "Model 2")]
    assert got[1]["tier"] == "T"


def test_config_file_beats_offline_and_labels_config(tmp_path: Path, env: Path) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "models.json").write_text(
        json.dumps(
            {
                "claude": ["my-claude", {"id": "other", "label": "Other", "best_for": "x"}, 5],
                "codex": "oops",
            }
        ),
        encoding="utf-8",
    )
    payload = pool(tmp_path).get_models()
    assert payload["providers"]["claude"]["source"] == "config"
    got = by_provider(payload, "claude")
    assert [m["id"] for m in got] == ["my-claude", "other"]
    assert got[1]["best_for"] == "x" and got[0]["source"] == "config"
    # a provider whose entry is unusable stays offline
    assert payload["providers"]["codex"]["source"] == "offline"


@pytest.mark.parametrize("text", ["{broken", "[1, 2]"])
def test_bad_config_file_is_ignored_and_noted(tmp_path: Path, env: Path, text: str) -> None:
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "models.json").write_text(text, encoding="utf-8")
    info = pool(tmp_path).get_models()["providers"]["claude"]
    assert info["source"] == "offline"
    assert "models.json" in info["note"]


def test_ttl_cache_and_refresh(tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Clock()
    p = pool(tmp_path, clock)
    calls: list[int] = []
    real = p._fetch

    def counting(provider: str) -> Any:
        calls.append(1)
        return real(provider)

    monkeypatch.setattr(p, "_fetch", counting)
    first = p.get_models()
    assert len(calls) == 3 and first["cached"] is False
    clock.t += 299
    second = p.get_models()
    assert len(calls) == 3
    assert second["cached"] is True and second["age_seconds"] == 299
    assert second["fetched_at"] == first["fetched_at"]
    p.get_models(refresh=True)
    assert len(calls) == 6
    clock.t += 301
    third = p.get_models()
    assert len(calls) == 9 and third["cached"] is False and third["age_seconds"] == 0


def test_cached_payload_is_a_copy(tmp_path: Path, env: Path) -> None:
    p = pool(tmp_path)
    p.get_models()["models"].clear()
    assert p.get_models()["models"]


def test_default_model_and_find(tmp_path: Path, env: Path) -> None:
    p = pool(tmp_path)
    first = by_provider(p.get_models(), "claude")[0]
    assert p.default_model("claude") == first["id"]
    assert p.find("claude", first["id"]) == first
    assert p.find("claude", "nope") is None
    assert p.default_model("nope") == ""


def test_classify_tiers() -> None:
    assert models.classify("claude-opus-5-5", "claude")[0] == "Deep reasoning"
    assert models.classify("o3", "codex")[0] == "Deep reasoning"
    assert models.classify("claude-haiku-5-5", "claude")[0] == "Fast"
    assert models.classify("gpt-5-mini", "codex")[0] == "Fast"
    assert models.classify("gpt-6-codex", "codex")[0] == "Code"
    assert models.classify("claude-sonnet-5-5", "claude")[0] == "Balanced"
    assert models.classify("whatever", "agy")[0] == "Agentic"
    for mid in ("claude-opus-5-5", "x"):
        assert models.classify(mid, "claude")[1]


def test_http_json_is_https_only_and_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, *a: object) -> None:
            return None

        def read(self) -> bytes:
            return b'{"data": [1]}'

    seen: dict[str, Any] = {}

    def urlopen(req: Any, timeout: float, context: Any) -> Resp:
        seen.update(url=req.full_url, timeout=timeout, accept=req.get_header("Accept"))
        return Resp()

    monkeypatch.setattr(models.urllib.request, "urlopen", urlopen)
    assert models._http_json("https://x.test/m", {"a": "b"}, 2.0) == {"data": [1]}
    assert seen == {"url": "https://x.test/m", "timeout": 2.0, "accept": "application/json"}
    with pytest.raises(OSError, match="only https"):
        models._http_json("http://x.test/m", {}, 1.0)


def test_cli_oserror_is_a_note(tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cli(env, "agy", "print('x')")

    def boom(argv: list[str], timeout: float) -> Any:
        raise OSError("exec format error")

    monkeypatch.setattr(models, "_run_cli", boom)
    assert "exec format error" in pool(tmp_path).get_models()["providers"]["agy"]["note"]


def test_api_invalid_json_is_a_note(
    tmp_path: Path, env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")

    def bad(url: str, headers: dict[str, str], timeout: float) -> Any:
        raise ValueError("Expecting value")

    monkeypatch.setattr(models, "_http_json", bad)
    assert "Expecting value" in pool(tmp_path).get_models()["providers"]["claude"]["note"]


def test_agy_bad_json_gives_nothing(tmp_path: Path, env: Path) -> None:
    fake_cli(env, "agy", "print('{broken')")
    assert pool(tmp_path).get_models()["providers"]["agy"]["source"] == "offline"


def test_codex_catalog_without_priority_keeps_listed_models_last() -> None:
    raw = json.dumps(
        {"models": [{"slug": "b"}, {"slug": "a", "priority": 1}, {"slug": "c", "priority": "x"}]}
    )
    assert [m["id"] for m in models.parse_codex_catalog(raw)] == ["a", "b", "c"]
    assert models.parse_codex_catalog("[]") == []


def test_parse_models_output_top_level_list_and_object() -> None:
    assert [m["id"] for m in models.parse_models_output('["a", "b"]', "agy", "cli")] == ["a", "b"]
    assert [m["id"] for m in models.parse_models_output('{"data": ["c"]}', "agy", "cli")] == ["c"]
