# Where the agent CLIs discover skills (checked on this machine)

- codex 0.172.0: `HOME=<tmp> codex debug prompt-input "hi"` lists a skill written to
  `<tmp>/.agents/skills/zz-probe/SKILL.md`, with extra frontmatter keys `triggers` and `tools`:
  `- zz-probe: probe skill with extra keys (file: r0/zz-probe/SKILL.md)` under
  `### Skill roots` `r0 = <tmp>/.agents/skills`. `$CODEX_HOME/skills` is read as well.
- agy 1.5.24: its built-in instructions name `~/.gemini/config/skills/<name>/SKILL.md` (global) and
  `<workspace>/.agents/skills/<name>/`; `/skills` lists, `/skills reload` rereads; a SKILL.md
  without frontmatter or `name` is dropped.
- claude 2.1.337: `~/.claude/skills/<name>/SKILL.md` (`$CLAUDE_CONFIG_DIR/skills`); `--disable-slash-commands`
  disables skills.
