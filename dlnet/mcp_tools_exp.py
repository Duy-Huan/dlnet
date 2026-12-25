"""The `dlnet_experiment` MCP tool handler. Mixin of `mcp_tools.Service`.

Actions: `list`, `status`, `start`, `update`, `commit`, `train`, `validate`, `merge`, `close`. The rules (the gate, the
verdict, `protect_main`) are `dlnet.exp`; the project, the jobs and the approvals are
`dlnet.exp_service`. What this file decides is who may change `main`:

- the call arrives with a caller (`guard.acting_as`, set by the transport): an agent over HTTP has
  no permission level, an agent over stdio has the level of its chat turn;
- `merge` and `close` need level `full`; anything lower is refused with a request the user can
  allow in the dashboard, after which the same call goes through once;
- a person (the dashboard's own `/api/tool` route, tests) is never asked.
"""

from __future__ import annotations

from typing import Any

from . import exp_service
from .gitops import guard
from .service import ServiceError

# what a call is approved for: these arguments, exactly
_MERGE_ARGS = ("baseline", "metric", "mode", "accept", "reason", "tag")
_CLOSE_ARGS = ("reason", "delete_branch", "discard_runs", "discard_uncommitted")


class ExpTools:
    """`dlnet_experiment`: the experiment cycle for an AI agent."""

    ws: Any
    jobs: Any
    _wait: Any

    def tool_experiment(self, a: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
        action = str(a.get("action") or "list")
        path = exp_service.resolve_project(a.get("project"))
        if action == "list":
            return {"action": action, **exp_service.table(path)}
        if action == "start":
            return {"action": action, **exp_service.start(path, a)}
        exp_id = str(a.get("id") or "").strip()
        if not exp_id:
            raise ServiceError(
                f"{action} needs `id` (the experiment, E012)", error_id="E-ARGS-INVALID"
            )
        if action == "status":
            return {"action": action, **exp_service.status(path, exp_id)}
        if action == "update":
            return {"action": action, **exp_service.update(path, exp_id)}
        if action == "commit":
            return {"action": action, **exp_service.commit(path, a)}
        if action in ("check", "train", "validate"):
            return self._exp_job(path, action, a, progress, cancelled)
        if action == "merge":
            approved = self._authorize(path, exp_id, "merge", _picked(a, _MERGE_ARGS))
            body = {**a}
            if approved:  # what the user saw is what must still be there when the job starts
                body.update(expect_head=approved["head"], expect_target=approved["target_tip"])
            return self._exp_job(path, action, body, progress, cancelled, allowed=bool(approved))
        if action == "close":
            self._authorize(path, exp_id, "close", _picked(a, _CLOSE_ARGS))
            # allowed (level `full`, or the user's Allow): carried explicitly, whatever the
            # environment of this process says about an agent session
            return {"action": action, **exp_service.close(path, {**a, "id": exp_id}, level="full")}
        raise ServiceError(f"unknown action {action!r}", error_id="E-ARGS-INVALID")

    def _authorize(
        self, path: Any, exp_id: str, action: str, args: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Let the call through when the caller is a person or has `full` (returns None), or when
        the user allowed this very call (returns that approval); otherwise write the request and
        refuse."""
        why = guard.agent_denied(f"{action} an experiment")
        if why is None:
            return None
        approved = exp_service.consume(path, exp_id, action, args)
        if approved:
            return approved
        request = exp_service.request_approval(path, exp_id, action, args)
        raise ServiceError(
            f"{why}. A request ({request['id']}) was sent to the user: they allow or deny it on the "
            "Projects page of the dashboard (`dlnet ui`, experiments table); after they allow it, "
            f"call again with exactly the same arguments, once. Or they run `dlnet exp {action} "
            f"{exp_id}` in the project themselves",
            error_id="E-CONFIRM",
        )

    def _exp_job(self, path: Any, action: str, a: dict[str, Any], progress: Any, cancelled: Any,
                 *, allowed: bool = False) -> dict[str, Any]:  # fmt: skip
        level = guard.agent_level() if guard.in_agent_session() else None
        job = exp_service.submit(self.jobs, path, action, {**a, "id": a["id"]},
                                 agent_level=level, allowed=allowed)  # fmt: skip
        out: dict[str, Any] = self._wait(job, a, progress, cancelled)
        return {"action": action, **out}


def _picked(a: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """The arguments an approval is bound to, with their defaults filled so that `accept: []` and
    no `accept` are the same call."""
    out: dict[str, Any] = {}
    for name in names:
        value = a.get(name)
        if name == "accept":
            value = sorted(value or [])
        elif name in ("tag", "delete_branch", "discard_runs", "discard_uncommitted"):
            value = bool(value)
        else:
            value = value or None
        out[name] = value
    return out
