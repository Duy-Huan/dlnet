"""Tests for dlnet.toolbox registry, entry-point discovery, CLI, and doc generation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_registry_register_list_get_search_describe():
    from dlnet.toolbox.registry import Registry

    reg = Registry()

    @reg.register(
        "demo.scale",
        domain="demo",
        summary="Scale an array by a constant factor.",
        example="scale([1, 2], 3.0)",
        citation="Demo (2020)",
        topic="demo/basic",
    )
    def scale(x: list[float], factor: float = 2.0) -> list[float]:
        """Scale values by factor.

        Parameters
        ----------
        x : list of float
            Input values.
        factor : float
            Multiplicative factor.
        """
        return [v * factor for v in x]

    @reg.register(
        "other.shift",
        domain="other",
        summary="Shift an array by an offset.",
    )
    def shift(x: list[float], offset: float = 1.0) -> list[float]:
        """Shift values."""
        return [v + offset for v in x]

    # Direct call still works
    assert scale([1.0, 2.0], 3.0) == [3.0, 6.0]

    # Listing & domain filter
    all_entries = reg.list_entries()
    assert [e.name for e in all_entries] == ["demo.scale", "other.shift"]
    assert [e.name for e in reg.list_entries(domain="demo")] == ["demo.scale"]
    assert reg.list_entries(domain="missing") == []

    # Exact lookup and unique short-name lookup
    entry = reg.get("demo.scale")
    assert entry.domain == "demo"
    assert entry.summary == "Scale an array by a constant factor."
    assert entry.example == "scale([1, 2], 3.0)"
    assert entry.citation == "Demo (2020)"
    assert entry.topic == "demo/basic"
    assert "factor" in entry.signature and "2.0" in entry.signature
    assert "Scale values by factor." in entry.doc
    assert reg.get("scale") is entry

    # Missing lookup raises KeyError
    with pytest.raises(KeyError, match="no toolbox function"):
        reg.get("does_not_exist")

    # Search across name, domain, summary, doc, example
    assert [e.name for e in reg.search("constant")] == ["demo.scale"]
    assert [e.name for e in reg.search("SHIFT")] == ["other.shift"]
    assert [e.name for e in reg.search("values", domain="demo")] == ["demo.scale"]
    assert reg.search("nonexistent_token") == []

    # Describe formatting (with and without optional fields)
    desc = reg.describe("demo.scale")
    assert "demo.scale" in desc
    assert "Domain: demo" in desc
    assert "Summary: Scale an array by a constant factor." in desc
    assert "Citation: Demo (2020)" in desc
    assert "Example topic: demo/basic" in desc
    assert "scale([1, 2], 3.0)" in desc

    desc2 = reg.describe("other.shift")
    assert "other.shift" in desc2
    assert "Citation:" not in desc2
    assert "Example:" not in desc2

    @reg.register("other.nodoc", domain="other", summary="No docstring.")
    def nodoc(x):
        return x

    desc3 = reg.describe("other.nodoc")
    assert "other.nodoc" in desc3
    assert "Summary: No docstring." in desc3

    # Markdown rendering
    md = reg.toolbox_md()
    assert "## `demo`" in md
    assert "`demo.scale`" in md
    assert "`other.shift`" in md
    assert "Demo (2020)" in md


def test_registry_ambiguous_short_name_and_validation():
    from dlnet.toolbox.registry import Registry

    reg = Registry()

    @reg.register("a.norm", domain="a", summary="Norm A.")
    def norm_a(x):
        return x

    @reg.register("b.norm", domain="b", summary="Norm B.")
    def norm_b(x):
        return x

    assert reg.get("a.norm").fn is norm_a
    assert reg.get("b.norm").fn is norm_b
    with pytest.raises(KeyError, match="ambiguous"):
        reg.get("norm")

    with pytest.raises(ValueError, match="non-empty"):
        reg.register("", domain="a", summary="Bad.")(norm_a)
    with pytest.raises(ValueError, match="non-empty"):
        reg.register("a.bad", domain="", summary="Bad.")(norm_a)
    with pytest.raises(ValueError, match="non-empty"):
        reg.register("a.bad", domain="a", summary="")(norm_a)


def test_registry_entry_point_discovery(monkeypatch):
    from importlib import metadata

    from dlnet.toolbox.registry import Registry

    reg = Registry()
    called: list[str] = []

    def register_callable(target_registry):
        called.append("callable")

        @target_registry.register("ext.ping", domain="ext", summary="Ping from callable EP.")
        def ping() -> str:
            return "pong"

    def register_noarg():
        called.append("noarg")

    fake_module = SimpleNamespace(__name__="fake_toolbox_mod")

    class FakeEP:
        def __init__(self, name, obj):
            self.name = name
            self._obj = obj

        def load(self):
            return self._obj

    eps = [
        FakeEP("ext_call", register_callable),
        FakeEP("ext_noarg", register_noarg),
        FakeEP("ext_mod", fake_module),
    ]
    monkeypatch.setattr(
        metadata, "entry_points", lambda *, group: eps if group == "dlnet.toolboxes" else []
    )

    count = reg.discover()
    assert count == 3
    assert called == ["callable", "noarg"]
    assert reg.get("ext.ping").fn() == "pong"


def test_default_registry_loads_hsi_and_module_helpers():
    from dlnet import toolbox

    entries = toolbox.list_entries(domain="hsi")
    names = {e.name for e in entries}
    expected = {
        "hsi.read_cube",
        "hsi.colorize",
        "hsi.select_bands",
        "hsi.resample_bands",
        "hsi.pca",
        "hsi.mnf",
        "hsi.sam",
        "hsi.sid",
        "hsi.spectral_index",
        "hsi.nfindr",
        "hsi.fcls",
        "hsi.rx_detector",
        "hsi.isodata",
    }
    assert expected <= names
    assert toolbox.get("hsi.sam").domain == "hsi"
    assert len(toolbox.search("spectral angle")) >= 1
    assert "Kruse" in toolbox.describe("hsi.sam")
    assert "## `hsi`" in toolbox.toolbox_md()

    # Module-level register() and discover() helpers
    @toolbox.register("test_tmp.id", domain="test_tmp", summary="Temporary identity.")
    def _id(x):
        return x

    try:
        assert toolbox.get("test_tmp.id").fn(42) == 42
        assert isinstance(toolbox.discover("dlnet.toolboxes.nonexistent_test_group"), int)
    finally:
        toolbox.DEFAULT_REGISTRY._entries.pop("test_tmp.id", None)


def test_toolbox_cli_list_doc_search_and_errors(capsys):
    from dlnet import cli, cli_schema
    from dlnet.cli_util import CliError

    # Registered in cli.build_parser() and visible to cli_schema (dashboard forms)
    row = next(c for c in cli_schema.commands() if c["name"] == "toolbox")
    assert row["name"] == "toolbox"
    assert cli_schema.argv("toolbox", {"action": "list", "domain": "hsi", "json": True}) == [
        "toolbox",
        "list",
        "--domain=hsi",
        "--json",
    ]

    # list (text)
    assert cli.main(["toolbox", "list"]) == 0
    out = capsys.readouterr().out
    assert "hsi.sam" in out
    assert "hsi.pca" in out

    # list (json + domain)
    assert cli.main(["toolbox", "list", "--domain", "hsi", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert any(r["name"] == "hsi.read_cube" for r in rows)

    # list (empty domain)
    assert cli.main(["toolbox", "list", "--domain", "no_such_domain"]) == 0
    assert "no toolbox functions" in capsys.readouterr().out.lower()

    # doc (text)
    assert cli.main(["toolbox", "doc", "hsi.sam"]) == 0
    doc_out = capsys.readouterr().out
    assert "hsi.sam" in doc_out
    assert "Domain: hsi" in doc_out

    # doc (json)
    assert cli.main(["toolbox", "doc", "hsi.sam", "--json"]) == 0
    doc_json = json.loads(capsys.readouterr().out)
    assert doc_json["name"] == "hsi.sam"
    assert doc_json["domain"] == "hsi"

    # doc missing argument / unknown name
    with pytest.raises(CliError) as exc_missing:
        cli.main(["toolbox", "doc"])
    assert exc_missing.value.error_id == "E-ARGS-INVALID"

    with pytest.raises(CliError) as exc_notfound:
        cli.main(["toolbox", "doc", "hsi.does_not_exist"])
    assert exc_notfound.value.error_id == "E-NOT-FOUND"

    # search (text)
    assert cli.main(["toolbox", "search", "anomaly"]) == 0
    assert "hsi.rx_detector" in capsys.readouterr().out

    # search (json)
    assert cli.main(["toolbox", "search", "unmixing", "--json"]) == 0
    srows = json.loads(capsys.readouterr().out)
    assert isinstance(srows, list)

    # search (no match)
    assert cli.main(["toolbox", "search", "zz_no_match_zz"]) == 0
    assert "no toolbox functions" in capsys.readouterr().out.lower()

    # search missing query
    with pytest.raises(CliError) as exc_q:
        cli.main(["toolbox", "search"])
    assert exc_q.value.error_id == "E-ARGS-INVALID"


def test_toolbox_doc_is_generated_and_up_to_date():
    doc_path = ROOT / "doc" / "toolbox.md"
    assert doc_path.exists(), "doc/toolbox.md is missing; run python scripts/gen_docs.py"
    text = doc_path.read_text(encoding="utf-8")
    assert text.startswith("<!-- generated by scripts/gen_docs.py: do not edit by hand -->")
    assert "`hsi.sam`" in text
    assert "`hsi.fcls`" in text
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
