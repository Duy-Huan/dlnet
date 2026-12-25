"""Small pure helpers shared by the MCP tool modules."""

from __future__ import annotations

from .cli_util import CliError, parse_budget_mode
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


def _budget(text) -> tuple[float, str]:
    """(value, "time" | "work"): seconds or epochs, read as `dlnet design --budget` reads it."""
    try:
        return parse_budget_mode(text)
    except CliError as e:
        raise ServiceError(str(e), error_id=e.error_id) from None


def _seconds(budget) -> float | None:
    """The wall clock of a budget; None for a number of epochs."""
    value, mode = _budget(budget)
    return value if mode == "time" else None


def _pm(mean, noise, n_runs, source=None) -> str:
    """`mean ± noise`, or the mean alone for a single run (a spread of 0 would read as exact)."""
    if mean is None:
        return "-"
    if (n_runs or 0) <= 1:
        return f"{mean} (single run{', noise ' + str(noise) + ' from ' + str(source) if noise else ''})"
    return f"{mean} ± {noise}"
