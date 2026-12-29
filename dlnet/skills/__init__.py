"""DLNet's user skills: short, checked playbooks that tell an AI agent (or a person) how to use DLNet.

Not to be confused with `skills/` at the repository root: those are *developer* playbooks for the
people and agents that change DLNet's code (`agent.md` section 15). The skills here are shipped in the
package (`dlnet/skills/<name>/SKILL.md`, package data) and are for whoever *uses* DLNet.

A skill is a folder with one `SKILL.md`: YAML-like frontmatter (`name`, `description`, `triggers` and
`tools`, the last two comma separated) and a Markdown body. `tests/test_skills.py` lints every file
against the code: each tool name must exist in `mcp_schema.TOOLS`, each `--option` in
`cli.build_parser()`, each `dlnet <command>` in the parser and each `E-...` id in the error catalog.

How a skill reaches an agent
    * MCP tool `dlnet_skills` (list and read) and the resources `dlnet://skills/<name>`;
    * `dlnet skills install <claude|codex|agy>` copies the folders to where that client looks;
    * `context_for(prompt, provider)` returns the text of the skills that fit a prompt, for the chat
      runner to put in front of a turn.

Where each client discovers skills (verified on claude 2.1.337, codex 0.172.0 and agy 1.5.24)
    * claude  `$CLAUDE_CONFIG_DIR/skills/<name>/SKILL.md`, default `~/.claude/skills`; `/<name>` or the
      model loads it by its description.
    * codex   `~/.agents/skills/<name>/SKILL.md` (user scope, also `<repo>/.agents/skills`); checked with
      `codex debug prompt-input`, which lists the skill with its description. `$CODEX_HOME/skills`
      (default `~/.codex/skills`) is read too, but that folder also holds codex's own system skills, so
      DLNet uses the shared `~/.agents/skills`.
    * agy     `~/.gemini/config/skills/<name>/SKILL.md` (global) and `<workspace>/.agents/skills`; agy
      drops a SKILL.md without frontmatter or `name`. `/skills` lists them, `/skills reload` rereads.
    All three accept the extra frontmatter keys (`triggers`, `tools`). Every client has a skill folder,
    so `install` needs no instructions-file fallback.

`install` writes `.dlnet-skill` next to each SKILL.md. Only folders with that marker are replaced or
removed later: a skill of the same name that someone else wrote is never overwritten without `--force`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARKER = ".dlnet-skill"
CLIENTS = ("claude", "codex", "agy")
PROVIDERS = CLIENTS
CONTEXT_LIMIT = 12_000  # characters `context_for` returns at most
MAX_SKILLS = 3  # skills `context_for` returns at most


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    triggers: tuple[str, ...]
    tools: tuple[str, ...]
    body: str
    text: str  # the whole SKILL.md, frontmatter included

    def summary(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "triggers": list(self.triggers),
            "tools": list(self.tools),
            "uri": f"dlnet://skills/{self.name}",
        }


def _split(value: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in value.split(",") if p.strip())


def parse(text: str, folder: str) -> Skill:
    """Parse one SKILL.md; `folder` is the name of its directory, which `name` must equal."""
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[0].strip() != "---":
        raise ValueError(f"{folder}/SKILL.md has no frontmatter (it must start with ---)")
    try:
        end = [line.rstrip() for line in lines].index("---", 1)
    except ValueError:
        raise ValueError(f"{folder}/SKILL.md: the frontmatter is not closed with ---") from None
    meta: dict[str, str] = {}
    for line in lines[1:end]:
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"{folder}/SKILL.md: frontmatter line {line!r} is not key: value")
        meta[key.strip()] = value.strip()
    for key in ("name", "description"):
        if not meta.get(key):
            raise ValueError(f"{folder}/SKILL.md: frontmatter has no {key!r}")
    if meta["name"] != folder:
        raise ValueError(f"{folder}/SKILL.md: name {meta['name']!r} does not match its folder")
    return Skill(
        meta["name"],
        meta["description"],
        _split(meta.get("triggers", "")),
        _split(meta.get("tools", "")),
        "\n".join(lines[end + 1 :]).lstrip("\n"),
        text,
    )


def load_all(root: Path | None = None) -> list[Skill]:
    """Every skill under `root` (default: the shipped ones), sorted by name."""
    base = root or ROOT
    out = []
    for f in sorted(base.glob("*/SKILL.md")):
        out.append(parse(f.read_text(encoding="utf-8"), f.parent.name))
    return out


def get(name: str, root: Path | None = None) -> Skill:
    for s in load_all(root):
        if s.name == name:
            return s
    raise KeyError(name)


def _score(prompt: str, s: Skill) -> int:
    """How many triggers of the skill occur in the prompt as whole words or phrases."""
    return sum(
        1
        for t in s.triggers
        if re.search(rf"(?<![a-z0-9]){re.escape(t.lower())}(?![a-z0-9])", prompt)
    )


def context_for(prompt: str, provider: str, root: Path | None = None) -> str:
    """The text of the skills that fit `prompt`, for the chat runner to inject before a turn.

    Skills are ranked by the number of their triggers found in the prompt (whole words, any case),
    then by name; the best `MAX_SKILLS` are returned, cut at `CONTEXT_LIMIT` characters. Nothing
    matches -> an empty string, so a turn about something else carries no extra text.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"provider {provider!r}: one of {', '.join(PROVIDERS)}")
    low = prompt.lower()
    ranked = sorted(((_score(low, s), s) for s in load_all(root)), key=lambda p: (-p[0], p[1].name))
    picked = [s for n, s in ranked if n > 0][:MAX_SKILLS]
    if not picked:
        return ""
    head = (
        f"DLNet skills for this request ({provider}); follow them when you use the DLNet tools. "
        "Tool names may carry a prefix in your client. Read others with the dlnet_skills tool.\n"
    )
    out = head
    for s in picked:
        block = f"\n## Skill: {s.name}\n\n{s.body.rstrip()}\n"
        room = max(CONTEXT_LIMIT - len(out), 0)
        if len(block) > room:
            out += block[:room] + "\n... (cut: read the whole skill with dlnet_skills)\n"
            break
        out += block
    return out


def client_dir(client: str) -> Path:
    """Where `client` looks for skills (see the module docstring)."""
    if client == "claude":
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "skills"
    if client == "codex":
        return Path.home() / ".agents" / "skills"
    if client == "agy":
        return Path.home() / ".gemini" / "config" / "skills"
    raise ValueError(f"client {client!r}: one of {', '.join(CLIENTS)}")
