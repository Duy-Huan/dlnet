"""Checks of the project itself: the log parses, the data matches its manifest, the split is set."""

from __future__ import annotations

import json
from pathlib import Path

from __PKG__.lib import explog, manifest

ROOT = Path(__file__).resolve().parent.parent


def test_the_log_parses_and_ids_are_unique():
    rows = explog.read_rows(ROOT / "experiments" / "LOG.md")
    ids = [r["ID"] for r in rows]
    assert len(ids) == len(set(ids))
    for row in rows:
        assert (ROOT / row["config"]).is_file()


def test_data_matches_the_manifest():
    assert manifest.verify(ROOT) == []


def test_every_split_file_is_complete():
    for path in (ROOT / "splits").glob("*.json"):
        protocol = json.loads(path.read_text(encoding="utf-8"))
        assert protocol["kind"] == "hsi_sr" and protocol["scenes"], path
        for spec in protocol["scenes"].values():
            assert spec["test_region"] != spec["val_region"]
