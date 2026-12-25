"""Live model pool of the chat: which models each agent CLI can use, and where the list came from.

Per provider the sources are tried in this order and the first that answers wins:

1. the provider API, when its key is in the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`),
2. the agent CLI (`codex debug models`, `agy models`; Claude Code has no model-list command),
3. a config file `<chat config dir>/models.json` (`{"claude": ["id", {"id": ...}], ...}`),
4. a built-in offline list.

Every entry says which source it came from (`live`, `cli`, `config`, `offline`) and the payload
says per provider which source was used and why a better one was skipped (`note`). The answer is
cached for 300 s; a cached answer is marked (`cached`, `age_seconds`) so it is never silently stale.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from dlnet import netutil
from dlnet.cli_util import child_env

PROVIDERS = ("claude", "codex", "agy")
TTL_SECONDS = 300.0
SOURCES = ("live", "cli", "config", "offline")
_MAX_MODELS = 30


class ModelEntry(TypedDict):
    id: str
    label: str
    provider: str
    tier: str
    best_for: str
    source: str
    context_window: int | None
    efforts: list[str]


class ProviderStatus(TypedDict):
    source: str
    count: int
    note: str


class ModelPayload(TypedDict):
    models: list[ModelEntry]
    providers: dict[str, ProviderStatus]
    fetched_at: int
    age_seconds: float
    cached: bool


_TIER_TEXT = {
    "Deep reasoning": "Hard design questions, reading odd results, multi-step analysis",
    "Fast": "Quick lookups, profiling a dataset, short explanations",
    "Code": "Editing training code and config, scripts and data pipelines",
    "Agentic": "Long tool-driven sessions: profile, design, train, compare",
    "Balanced": "Everyday work: run a design, read the leaderboard, explain a result",
}

_OFFLINE: dict[str, list[tuple[str, str]]] = {
    "claude": [
        ("claude-fable-5-2", "Claude Fable 5.2"),
        ("claude-opus-5-6", "Claude Opus 5.6"),
        ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
        ("claude-haiku-5-5", "Claude Haiku 5.5"),
    ],
    "codex": [("gpt-6.2-sol", "GPT-6.2-Sol"), ("gpt-5.5", "GPT-5.5")],
    "agy": [("default", "agy default model")],
}


def classify(model_id: str, provider: str) -> tuple[str, str]:
    """(tier, best_for) guessed from a model id."""
    tokens = set(re.split(r"[^a-z0-9]+", model_id.lower()))
    if tokens & {"opus", "pro", "o3", "o4"}:
        tier = "Deep reasoning"
    elif tokens & {"haiku", "flash", "mini", "lite", "nano"}:
        tier = "Fast"
    elif "codex" in tokens:
        tier = "Code"
    elif provider == "agy":
        tier = "Agentic"
    else:
        tier = "Balanced"
    return tier, _TIER_TEXT[tier]


def make_entry(
    model_id: str,
    label: str,
    provider: str,
    source: str,
    *,
    tier: str = "",
    best_for: str = "",
    context_window: int | None = None,
    efforts: list[str] | None = None,
) -> ModelEntry:
    auto_tier, auto_best = classify(model_id, provider)
    return {
        "id": model_id,
        "label": label or model_id,
        "provider": provider,
        "tier": tier or auto_tier,
        "best_for": best_for or auto_best,
        "source": source,
        "context_window": context_window,
        "efforts": efforts or [],
    }


def _entries_from_items(items: Any, provider: str, source: str) -> list[ModelEntry]:
    """Entries from a list of ids or `{id, label|display_name|name, tier, best_for}` objects."""
    out: list[ModelEntry] = []
    if not isinstance(items, list):
        return out
    for item in items:
        if isinstance(item, str) and item.strip():
            out.append(make_entry(item.strip(), "", provider, source))
        elif isinstance(item, dict) and item.get("id"):
            mid = str(item["id"])
            label = str(item.get("label") or item.get("display_name") or item.get("name") or mid)
            out.append(
                make_entry(
                    mid,
                    label,
                    provider,
                    source,
                    tier=str(item.get("tier") or ""),
                    best_for=str(item.get("best_for") or ""),
                )
            )
    return out[:_MAX_MODELS]


_LINE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_HEADERS = {"model", "models", "id", "name"}


def parse_models_output(raw: str, provider: str, source: str) -> list[ModelEntry]:
    """Parse a CLI answer: a JSON list/object (`models` or `data`) or one model id per line."""
    text = raw.strip()
    if text[:1] in ("{", "["):
        try:
            parsed = json.loads(text)
        except ValueError:
            return []
        if isinstance(parsed, dict):
            parsed = parsed.get("models") or parsed.get("data")
        return _entries_from_items(parsed, provider, source)
    ids: list[str] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts or "..." in line:
            continue
        first = parts[0]
        if first.lower() in _HEADERS or not _LINE_ID.match(first):
            continue
        ids.append(first)
    return [make_entry(mid, "", provider, source) for mid in ids[:_MAX_MODELS]]


def _priority(row: dict[str, Any]) -> int:
    value = row.get("priority")
    return value if isinstance(value, int) else 10**6


def parse_codex_catalog(raw: str) -> list[ModelEntry]:
    """Entries from `codex debug models`: the listed models, best priority first."""
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    items = data.get("models") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    rows = [m for m in items if isinstance(m, dict) and m.get("slug")]
    rows = [m for m in rows if m.get("visibility", "list") == "list"]
    rows.sort(key=_priority)
    out: list[ModelEntry] = []
    for m in rows:
        levels = m.get("supported_reasoning_levels")
        efforts = [
            str(lv["effort"]) for lv in levels or [] if isinstance(lv, dict) and lv.get("effort")
        ]
        window = m.get("context_window")
        out.append(
            make_entry(
                str(m["slug"]),
                str(m.get("display_name") or ""),
                "codex",
                "cli",
                context_window=window if isinstance(window, int) else None,
                efforts=efforts,
            )
        )
    return out[:_MAX_MODELS]


def _http_json(url: str, headers: dict[str, str], timeout: float) -> Any:
    """GET a JSON document (https only)."""
    if not url.startswith("https://"):
        raise OSError(f"only https URLs are fetched: {url}")
    req = urllib.request.Request(url, headers={**headers, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout, context=netutil.tls_context()) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _run_cli(argv: list[str], timeout: float) -> tuple[int, str, str]:
    """(returncode, stdout, stderr) of an agent CLI; raises OSError or TimeoutExpired."""
    proc = subprocess.run(
        argv,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=child_env(),
        stdin=subprocess.DEVNULL,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _offline(provider: str) -> list[ModelEntry]:
    return [make_entry(mid, label, provider, "offline") for mid, label in _OFFLINE[provider]]


Fetched = tuple[list[ModelEntry], str, list[str]]  # entries, source, notes


class ModelPool:
    """Models per provider, cached for `ttl` seconds."""

    def __init__(
        self,
        config_dir: Path,
        *,
        ttl: float = TTL_SECONDS,
        timeout: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config_dir = Path(config_dir)
        self.ttl = ttl
        self.timeout = timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._payload: ModelPayload | None = None
        self._at = 0.0

    # --- sources -----------------------------------------------------------------------------
    def _api(self, provider: str) -> tuple[list[ModelEntry], str]:
        """(entries, note): the provider API; ([], "") when no key is set."""
        if provider == "claude":
            key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            name, url = "anthropic api", "https://api.anthropic.com/v1/models"
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        elif provider == "codex":
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            name, url = "openai api", "https://api.openai.com/v1/models"
            headers = {"Authorization": f"Bearer {key}"}
        else:
            return [], ""
        if not key:
            return [], ""
        try:
            data = _http_json(url, headers, self.timeout)
        except (OSError, ValueError) as exc:
            return [], f"{name} failed: {exc}"
        rows = data.get("data") if isinstance(data, dict) else None
        ids = [m for m in rows or [] if isinstance(m, dict) and m.get("id")]
        entries: list[ModelEntry] = []
        for m in ids:
            mid = str(m["id"])
            if provider == "codex" and not any(
                k in mid.lower() for k in ("codex", "gpt-5", "gpt-6", "gpt-4.1", "o3", "o4")
            ):
                continue
            entries.append(make_entry(mid, str(m.get("display_name") or ""), provider, "live"))
        if provider == "codex":
            entries.sort(key=lambda e: e["id"], reverse=True)
        if not entries:
            return [], f"{name} returned no models"
        return entries[:_MAX_MODELS], ""

    def _cli(self, provider: str) -> tuple[list[ModelEntry], str]:
        """(entries, note): the agent CLI's own model list; ([], "") when it has none."""
        if provider == "codex":
            argv = ["codex", "debug", "models"]
        elif provider == "agy":
            argv = ["agy", "models"]
        else:
            return [], ""
        exe = shutil.which(argv[0])
        if exe is None:
            return [], ""
        label = " ".join(argv[:3] if provider == "codex" else argv)
        try:
            code, out, err = _run_cli([exe, *argv[1:]], self.timeout)
        except subprocess.TimeoutExpired:
            return [], f"{label} failed: timed out after {self.timeout:g}s"
        except OSError as exc:
            return [], f"{label} failed: {exc}"
        if code != 0:
            detail = (err or out).strip()[-200:] or f"exit {code}"
            return [], f"{label} failed: {detail}"
        if provider == "codex":
            entries = parse_codex_catalog(out)
        else:
            entries = parse_models_output(out, "agy", "cli")
        if not entries:
            return [], f"{label} returned no models"
        return entries, ""

    def _config(self, provider: str) -> tuple[list[ModelEntry], str]:
        path = self.config_dir / "models.json"
        if not path.is_file():
            return [], ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return [], f"{path.name} unreadable: {exc}"
        if not isinstance(data, dict):
            return [], f"{path.name} must be an object with one list per provider"
        return _entries_from_items(data.get(provider), provider, "config"), ""

    def _fetch(self, provider: str) -> Fetched:
        notes: list[str] = []
        for fn in (self._api, self._cli, self._config):
            entries, note = fn(provider)
            if note:
                notes.append(note)
            if entries:
                return entries, entries[0]["source"], notes
        notes.append("using the offline list")
        return _offline(provider), "offline", notes

    # --- public ------------------------------------------------------------------------------
    def get_models(self, refresh: bool = False) -> ModelPayload:
        """All providers' models; `refresh=True` skips the cache."""
        with self._lock:
            now = self._clock()
            if not refresh and self._payload is not None and now - self._at < self.ttl:
                cached = copy.deepcopy(self._payload)
                cached["cached"] = True
                cached["age_seconds"] = now - self._at
                return cached
            models: list[ModelEntry] = []
            providers: dict[str, ProviderStatus] = {}
            for provider in PROVIDERS:
                entries, source, notes = self._fetch(provider)
                models.extend(entries)
                providers[provider] = {
                    "source": source,
                    "count": len(entries),
                    "note": "; ".join(notes),
                }
            payload: ModelPayload = {
                "models": models,
                "providers": providers,
                "fetched_at": int(time.time()),
                "age_seconds": 0.0,
                "cached": False,
            }
            self._payload, self._at = payload, now
            return copy.deepcopy(payload)

    def find(self, provider: str, model_id: str) -> ModelEntry | None:
        for m in self.get_models()["models"]:
            if m["provider"] == provider and m["id"] == model_id:
                return m
        return None

    def default_model(self, provider: str) -> str:
        """The first model of a provider ("" for an unknown provider)."""
        for m in self.get_models()["models"]:
            if m["provider"] == provider:
                return m["id"]
        return ""
