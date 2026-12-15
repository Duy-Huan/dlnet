"""Small pure helpers shared by the MCP tool modules."""

from __future__ import annotations

from .mcp_schema import BUDGET
from .service import ServiceError


def _bound(x, items: int = 200, text: int = 5000):
    """A JSON value with long lists and strings cut (marked), so one tool result stays small."""
    if isinstance(x, dict):
        return {k: _bound(v, items, text) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        out = [_bound(v, items, text) for v in x[:items]]
        return out + [f"... {len(x) - items} more"] if len(x) > items else out
    if isinstance(x, str) and len(x) > text:
        return x[:text] + f"... ({len(x) - text} more characters)"
    return x


def _seconds(budget: str) -> float | None:
    """Seconds of a wall-clock budget; None for an epoch budget."""
    m = BUDGET.match(str(budget).strip().lower())
    if not m:
        raise ServiceError(f"budget {budget!r}: use 90s, 10m, 2h or 400ep", error_id="E-BUDGET-BAD")
    v, unit = float(m.group(1)), m.group(2)
    return None if unit == "ep" else v * {"s": 1, "m": 60, "h": 3600}[unit]


def _pm(mean, noise, n_runs, source=None) -> str:
    """`mean ± noise`, or the mean alone for a single run (a spread of 0 would read as exact)."""
    if mean is None:
        return "-"
    if (n_runs or 0) <= 1:
        return f"{mean} (single run{', noise ' + str(noise) + ' from ' + str(source) if noise else ''})"
    return f"{mean} ± {noise}"
