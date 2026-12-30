"""The DLNet user skills (`dlnet/skills/<name>/SKILL.md`): lint of the shipped files, the loader,
`context_for`, the MCP tool `dlnet_skills`, the MCP resources `dlnet://skills/<name>` and the
`dlnet skills` command.

The lint ties every skill to the code: a tool name must exist in `mcp_schema.TOOLS`, a `--option`
must exist in `cli.build_parser()`, a `dlnet <command>` must be a command, an `E-...` id must be in
the error catalog. A skill that names something that was renamed fails here, not in front of a user.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mcp_fixtures
import pytest
from test_english_only import VIETNAMESE

from dlnet import cli, errors, mcp_schema, mcp_server, mcp_tools, skills
from dlnet.cli_util import CliError
from dlnet.service import ServiceError

svc = mcp_fixtures.svc
ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "dlnet-quickstart",
    "dlnet-design-workflow",
    "dlnet-pick-data-and-plugin",
    "dlnet-read-results-honestly",
    "dlnet-compose-architecture",
    "dlnet-train-export-predict",
    "dlnet-hsi-super-resolution",
    "dlnet-image-restoration",
    "dlnet-hsi-classification",
    "dlnet-troubleshoot",
    "dlnet-research-study",
    "dlnet-toolbox",
    "dlnet-research-project",
}
SIZE_LIMIT = 7000  # characters of one skill: a model reads it whole


def all_options(parser, seen=None):
    """Every option string of the parser and of all its sub-commands."""
    seen = set() if seen is None else seen
    for act in parser._actions:
        seen.update(o for o in act.option_strings if o.startswith("--"))
        if isinstance(act, argparse._SubParsersAction):
            for sp in act.choices.values():
                all_options(sp, seen)
    return seen


def commands(parser):
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            return set(act.choices)
    return set()


def write_skill(
    root: Path, name: str, triggers: str, body: str = "Body.\n", tools: str = "dlnet_info"
):
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: about {name}\ntriggers: {triggers}\ntools: {tools}\n---\n{body}",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------------- shipped files


def test_the_skills_are_shipped():
    assert {s.name for s in skills.load_all()} == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_skill_lint(name):
    path = ROOT / "dlnet" / "skills" / name / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    s = skills.parse(text, name)
    assert s.name == name and 20 <= len(s.description) <= 400
    assert len(s.triggers) >= 4 and len(s.tools) >= 1
    assert len(text) <= SIZE_LIMIT, f"{name} is {len(text)} characters: split it or cut it"
    assert not VIETNAMESE.search(text)
    assert not any(ord(c) > 0x2FFF for c in text), "no emoji or CJK"
    known = {t["name"] for t in mcp_schema.TOOLS}
    assert set(s.tools) <= known, set(s.tools) - known
    mentioned = set(re.findall(r"\bdlnet_[a-z_]+\b", text))
    assert mentioned <= known, f"not tools: {sorted(mentioned - known)}"
    parser = cli.build_parser()
    options = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", text))
    assert options <= all_options(parser), f"not options: {sorted(options - all_options(parser))}"
    named = set(re.findall(r"`dlnet ([a-z][a-z-]*)", text))
    assert named <= commands(parser), f"not commands: {sorted(named - commands(parser))}"
    ids = set(re.findall(r"\bE-[A-Z][A-Z-]*[A-Z]\b", text))
    assert ids <= set(errors.CATALOG), f"not error ids: {sorted(ids - set(errors.CATALOG))}"


def test_every_skill_is_listed_in_the_server_instructions_and_tool_exists():
    assert "dlnet_skills" in mcp_schema.INSTRUCTIONS
    assert "dlnet_skills" in {t["name"] for t in mcp_schema.TOOLS}


def test_skills_are_packaged():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "skills/*/SKILL.md" in text


def test_total_size_is_bounded():
    assert sum(len(s.body) for s in skills.load_all()) <= 10 * SIZE_LIMIT


# ---------------------------------------------------------------------------------- loader


def test_parse_reads_frontmatter_and_body():
    s = skills.parse(
        "---\nname: a-b\ndescription: Does a thing.\ntriggers: one, two words ,three\n"
        "tools: dlnet_info, dlnet_files\n---\n# Title\n\ntext\n",
        "a-b",
    )
    assert (s.name, s.description) == ("a-b", "Does a thing.")
    assert s.triggers == ("one", "two words", "three")
    assert s.tools == ("dlnet_info", "dlnet_files")
    assert s.body.startswith("# Title") and s.text.startswith("---")


@pytest.mark.parametrize(
    "text,why",
    [
        ("no frontmatter\n", "frontmatter"),
        ("---\nname: x\ndescription: d\n", "closed"),
        ("---\nname: x\ntriggers: a\n---\nb", "description"),
        ("---\ndescription: d\n---\nb", "name"),
        ("---\nname: other\ndescription: d\n---\nb", "folder"),
        ("---\nname: x\nbroken line\ndescription: d\n---\nb", "key: value"),
    ],
)
def test_parse_refuses_bad_files(text, why):
    with pytest.raises(ValueError, match=why):
        skills.parse(text, "x")


def test_parse_tolerates_blank_frontmatter_lines_and_missing_optional_keys():
    s = skills.parse("---\nname: x\n\ndescription: d\n---\nb", "x")
    assert s.triggers == () and s.tools == ()


def test_load_all_and_get_use_a_given_root(tmp_path):
    write_skill(tmp_path, "zeta", "z")
    write_skill(tmp_path, "alpha", "a")
    (tmp_path / "not-a-skill").mkdir()  # no SKILL.md: ignored
    (tmp_path / "stray.txt").write_text("x")
    assert [s.name for s in skills.load_all(tmp_path)] == ["alpha", "zeta"]
    assert skills.get("zeta", tmp_path).name == "zeta"
    with pytest.raises(KeyError):
        skills.get("missing", tmp_path)


def test_load_all_of_a_missing_root_is_empty(tmp_path):
    assert skills.load_all(tmp_path / "nope") == []


def test_get_refuses_a_path_as_name(tmp_path):
    with pytest.raises(KeyError):
        skills.get("../x", tmp_path)


# ---------------------------------------------------------------------------------- context_for


def test_context_for_picks_the_skills_whose_triggers_match(tmp_path):
    write_skill(tmp_path, "one", "alpha, beta gamma", body="ONE BODY\n")
    write_skill(tmp_path, "two", "delta", body="TWO BODY\n")
    out = skills.context_for("Please run the beta gamma thing", "claude", root=tmp_path)
    assert "ONE BODY" in out and "TWO BODY" not in out
    assert "claude" in out.splitlines()[0] and "one" in out


def test_context_for_matches_whole_words_only_and_ignores_case(tmp_path):
    write_skill(tmp_path, "one", "ux")
    assert skills.context_for("a luxury item", "codex", root=tmp_path) == ""
    assert "Body." in skills.context_for("The UX is bad", "codex", root=tmp_path)


def test_context_for_ranks_by_matches_then_name_and_keeps_three(tmp_path):
    for n in ("a", "b", "c", "d"):
        write_skill(tmp_path, n, "word")
    write_skill(tmp_path, "z", "word, other", body="Z BODY\n")
    out = skills.context_for("word other", "agy", root=tmp_path)
    assert out.index("Z BODY") < out.index("## Skill: a")
    assert "## Skill: b" in out and "## Skill: c" not in out and "## Skill: d" not in out


def test_context_for_nothing_matches_or_empty_prompt(tmp_path):
    write_skill(tmp_path, "one", "alpha")
    assert skills.context_for("unrelated", "claude", root=tmp_path) == ""
    assert skills.context_for("", "claude", root=tmp_path) == ""
    assert skills.context_for("   ", "claude", root=tmp_path) == ""


def test_context_for_is_bounded(tmp_path):
    write_skill(tmp_path, "one", "alpha", body="x" * (skills.CONTEXT_LIMIT * 2))
    write_skill(tmp_path, "two", "alpha", body="y\n")
    out = skills.context_for("alpha", "claude", root=tmp_path)
    assert len(out) <= skills.CONTEXT_LIMIT + 200
    assert "cut" in out
    assert "## Skill: two" not in out  # no room left for the second one


def test_context_for_refuses_an_unknown_provider(tmp_path):
    with pytest.raises(ValueError, match="provider"):
        skills.context_for("x", "gpt", root=tmp_path)


def test_context_for_on_the_shipped_skills():
    cases = {
        "design a model for my CSV with a 10 minute budget": "dlnet-design-workflow",
        "is the verdict reliable, what does the noise mean": "dlnet-read-results-honestly",
        "hyperspectral super-resolution of a cube": "dlnet-hsi-super-resolution",
        "remove noise: denoising of my photos": "dlnet-image-restoration",
        "50 train per class on Indian Pines without spatial leakage": "dlnet-hsi-classification",
        "I get an error, dlnet doctor says warn": "dlnet-troubleshoot",
        "write my own architecture as a zoo spec": "dlnet-compose-architecture",
        "which plugin reads my file format": "dlnet-pick-data-and-plugin",
        "predict on new data and export to onnx": "dlnet-train-export-predict",
        "how do I get started with dlnet": "dlnet-quickstart",
        "compare with baselines for my paper, reproducible seeds": "dlnet-research-study",
        "which toolbox function computes a matched filter for hyperspectral target detection": "dlnet-toolbox",
    }
    for prompt, name in cases.items():
        assert f"## Skill: {name}" in skills.context_for(prompt, "claude"), prompt


# ---------------------------------------------------------------------------------- MCP


def test_tool_lists_and_reads(svc):
    listing = svc.call("dlnet_skills", {})
    assert {s["name"] for s in listing["skills"]} == EXPECTED
    assert all({"name", "description", "triggers", "tools"} <= set(s) for s in listing["skills"])
    one = svc.call("dlnet_skills", {"name": "dlnet-quickstart"})
    assert one["skill"]["name"] == "dlnet-quickstart" and one["text"].startswith("---")
    assert one["skill"]["uri"] == "dlnet://skills/dlnet-quickstart"
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_skills", {"name": "nope"})
    assert e.value.error_id == "E-NOT-FOUND" and "dlnet-quickstart" in str(e.value)


def test_tool_is_read_only_with_an_output_schema():
    t = next(t for t in mcp_tools.TOOLS if t["name"] == "dlnet_skills")
    assert t["annotations"]["readOnlyHint"] is True and t["annotations"]["destructiveHint"] is False
    assert "skills" in t["outputSchema"]["properties"]


def rpc(proto, method, params=None):
    return proto.handle({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})


def test_resources_serve_the_skills(svc):
    proto = mcp_server.Protocol(svc)
    res = rpc(proto, "resources/list")["result"]["resources"]
    mine = {r["uri"]: r for r in res if r["uri"].startswith("dlnet://skills/")}
    assert set(mine) == {f"dlnet://skills/{n}" for n in EXPECTED}
    assert mine["dlnet://skills/dlnet-quickstart"]["mimeType"] == "text/markdown"
    got = rpc(proto, "resources/read", {"uri": "dlnet://skills/dlnet-quickstart"})["result"]
    assert got["contents"][0]["text"].startswith("---")
    assert got["contents"][0]["mimeType"] == "text/markdown"
    for uri in ("dlnet://skills/nope", "dlnet://skills/../x", "dlnet://skills/"):
        assert rpc(proto, "resources/read", {"uri": uri})["error"]["code"] == -32002, uri


def test_skills_come_after_the_runs_in_the_resource_list(svc):
    run = svc.ws.root / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "leaderboard.md").write_text("# lb")
    uris = [r["uri"] for r in svc.resource_list()["resources"]]
    assert uris[0] == "dlnet://runs/r1/leaderboard.md"
    assert all(u.startswith("dlnet://skills/") for u in uris[1:])


# ---------------------------------------------------------------------------------- CLI


def run_cli(*argv):
    return cli.main(["skills", *argv])


def test_cli_list_and_show(capsys):
    assert run_cli("list") == 0
    out = capsys.readouterr().out
    assert all(n in out for n in EXPECTED)
    assert run_cli("list", "--json") == 0
    assert {s["name"] for s in json.loads(capsys.readouterr().out)} == EXPECTED
    assert run_cli("show", "dlnet-quickstart") == 0
    assert capsys.readouterr().out.startswith("---")
    with pytest.raises(CliError) as e:
        run_cli("show", "nope")
    assert e.value.error_id == "E-NOT-FOUND"


def test_default_folders_per_client(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    assert skills.client_dir("claude") == tmp_path / ".claude" / "skills"
    assert skills.client_dir("codex") == tmp_path / ".agents" / "skills"
    assert skills.client_dir("agy") == tmp_path / ".gemini" / "config" / "skills"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cc"))
    assert skills.client_dir("claude") == tmp_path / "cc" / "skills"
    with pytest.raises(ValueError, match="client"):
        skills.client_dir("vim")


def test_install_copies_marks_and_is_repeatable(tmp_path, capsys):
    dest = tmp_path / "skills"
    assert run_cli("install", "claude", "--dest", str(dest)) == 0
    out = capsys.readouterr().out
    assert str(dest) in out and "13 skills" in out
    for n in EXPECTED:
        f = dest / n / "SKILL.md"
        assert f.read_text(encoding="utf-8") == skills.get(n).text
        assert (dest / n / skills.MARKER).is_file()
    assert run_cli("install", "claude", "--dest", str(dest)) == 0  # again: updates our own copies
    (dest / "dlnet-quickstart" / "SKILL.md").write_text("edited")
    assert run_cli("install", "codex", "--dest", str(dest)) == 0
    assert (dest / "dlnet-quickstart" / "SKILL.md").read_text(encoding="utf-8") == skills.get(
        "dlnet-quickstart"
    ).text


def test_install_to_the_default_folder_of_the_client(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert run_cli("install", "agy") == 0
    assert (tmp_path / ".gemini" / "config" / "skills" / "dlnet-quickstart" / "SKILL.md").is_file()


def test_install_never_overwrites_a_folder_it_does_not_own(tmp_path, capsys):
    dest = tmp_path / "skills"
    (dest / "dlnet-quickstart").mkdir(parents=True)
    (dest / "dlnet-quickstart" / "SKILL.md").write_text("mine")
    with pytest.raises(CliError) as e:
        run_cli("install", "claude", "--dest", str(dest))
    assert e.value.error_id == "E-EXISTS" and "--force" in str(e.value)
    assert (dest / "dlnet-quickstart" / "SKILL.md").read_text() == "mine"
    assert not (dest / "dlnet-design-workflow").exists()  # nothing half installed
    assert run_cli("install", "claude", "--dest", str(dest), "--force") == 0
    assert (dest / "dlnet-quickstart" / "SKILL.md").read_text(encoding="utf-8") == skills.get(
        "dlnet-quickstart"
    ).text


def test_install_refuses_a_file_in_place_of_the_folder(tmp_path):
    dest = tmp_path / "skills"
    dest.write_text("x")
    with pytest.raises(CliError) as e:
        run_cli("install", "claude", "--dest", str(dest))
    assert e.value.error_id == "E-PATH-REFUSED"


def test_uninstall_removes_only_what_install_made(tmp_path, capsys):
    dest = tmp_path / "skills"
    run_cli("install", "claude", "--dest", str(dest))
    (dest / "other").mkdir()
    (dest / "other" / "SKILL.md").write_text("keep")
    (dest / "dlnet-troubleshoot" / skills.MARKER).unlink()  # edited by hand: no longer ours
    capsys.readouterr()
    assert run_cli("uninstall", "claude", "--dest", str(dest)) == 0
    out = capsys.readouterr().out
    assert "12 skills" in out and "dlnet-troubleshoot" in out
    assert (dest / "other" / "SKILL.md").read_text() == "keep"
    assert (dest / "dlnet-troubleshoot").is_dir() and not (dest / "dlnet-quickstart").exists()
    assert run_cli("uninstall", "claude", "--dest", str(tmp_path / "empty")) == 0
    assert "0 skills" in capsys.readouterr().out


def test_install_and_uninstall_are_options_of_the_parser():
    assert "--dest" in all_options(cli.build_parser())
    assert "skills" in commands(cli.build_parser())


def test_cli_needs_its_argument(tmp_path):
    for argv in (["show"], ["install"], ["uninstall"]):
        with pytest.raises(CliError) as e:
            run_cli(*argv)
        assert e.value.error_id == "E-ARGS-INVALID"
    with pytest.raises(CliError) as e:
        run_cli("install", "vim", "--dest", str(tmp_path))
    assert e.value.error_id == "E-ARGS-INVALID" and "claude" in str(e.value)
