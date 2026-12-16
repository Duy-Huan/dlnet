"""The skills tool of the MCP server and the `dlnet://skills/<name>` resources. Mixin of `mcp_tools.Service`.

The skills are the files of `dlnet/skills/` (see its docstring); a call reads them from the package, so
the answer needs no workspace and no job.
"""

from __future__ import annotations

from . import skills
from .service import ServiceError

SKILL_URI = "dlnet://skills/"


class SkillTools:
    """`dlnet_skills`: list the skills, or read one."""

    def tool_skills(self, a, progress, cancelled):
        name = a.get("name")
        if not name:
            return {"skills": [s.summary() for s in skills.load_all()]}
        try:
            s = skills.get(name)
        except KeyError:
            names = ", ".join(x.name for x in skills.load_all())
            raise ServiceError(
                f"no skill {name!r}; the skills are: {names}", error_id="E-NOT-FOUND"
            ) from None
        return {"skill": s.summary(), "text": s.text}

    def skill_resources(self) -> list[dict]:
        return [
            {"uri": SKILL_URI + s.name, "name": f"skill {s.name}", "description": s.description,
             "mimeType": "text/markdown", "size": len(s.text.encode("utf-8"))}
            for s in skills.load_all()
        ]  # fmt: skip

    def skill_resource_read(self, uri: str) -> dict:
        """The contents of `dlnet://skills/<name>`; an unknown name raises `KeyError` (not found)."""
        s = skills.get(uri.removeprefix(SKILL_URI))
        return {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": s.text}]}
