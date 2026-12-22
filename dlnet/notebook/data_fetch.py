"""Prepare or fetch dataset for an example topic (`dlnet example data <field>/<topic>`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import samples
from .catalog import get_example


def fetch_example_data(
    example_id: str,
    *,
    dest: str | Path,
    pkg_root: str | Path | None = None,
) -> dict[str, Any]:
    """Materialize local sample data (or report source metadata) for `example_id`."""
    entry = get_example(example_id, pkg_root=pkg_root)
    out_dir = Path(dest).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_plugin = entry.meta.get("sample_plugin")
    if sample_plugin:
        sample = samples.make(str(sample_plugin), out_dir)
        return {
            "ok": True,
            "example_id": entry.id,
            "mode": "sample",
            "plugin": sample.plugin,
            "path": str(sample.path),
            "target": sample.target,
            "what": sample.what,
        }
    return {
        "ok": True,
        "example_id": entry.id,
        "mode": "external",
        "data_source": str(entry.meta.get("data_source") or "unconfigured"),
        "dest": str(out_dir),
    }
