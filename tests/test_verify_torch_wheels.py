"""scripts/verify_torch_wheels.py: only its parser and its table walk are tested (no real index)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import verify_torch_wheels as v

HTML = (
    '<a href="/whl/cu134/torch-2.15.0%2Bcu134-cp311-cp311-manylinux_2_28_x86_64.whl">x</a>\n'
    '<a href="/whl/cu134/torch-2.15.0%2Bcu134-cp313-cp313-win_amd64.whl">x</a>\n'
    '<a href="/whl/cu134/torch-2.14.1%2Bcu134-cp312-cp312-win_amd64.whl">x</a>\n'
    '<a href="/whl/cu134/torch-2.15.0%2Bcu132-cp312-cp312-win_amd64.whl">x</a>\n'
)


def test_parser_lists_pythons_and_platforms_of_one_version_and_tag():
    got = v.parse_index(HTML, "cu134", "2.15.0")
    assert got == {"python": ["cp311", "cp313"], "platform": ["manylinux_2_28_x86_64", "win_amd64"]}
    assert v.parse_index(HTML, "cu134", "9.9.9") == {"python": [], "platform": []}


def test_check_rows_asks_the_index_and_reports_missing_rows(fake_http):
    fake_http.route("GET", "/cu134/torch/", HTML)
    rows = (("cu134", "2.15.0"), ("cu134", "9.9.9"), ("cu132", "2.15.0"))
    res = v.check_rows(rows, fake_http.url + "/")
    assert [r["ok"] for r in res] == [True, False, False]
    assert res[0]["python"] == ["cp311", "cp313"] and "not on the index" in res[1]["error"]
    assert "404" in res[2]["error"]


def test_main_exit_code(fake_http, monkeypatch, capsys):
    fake_http.route("GET", "/cu134/torch/", HTML)
    monkeypatch.setattr(v, "rows", lambda: (("cu134", "2.15.0"),))
    assert v.main(["--index", fake_http.url + "/"]) == 0
    monkeypatch.setattr(v, "rows", lambda: (("cu134", "2.15.0"), ("cu999", "2.15.0")))
    assert v.main(["--index", fake_http.url + "/"]) == 1
    assert "MISSING" in capsys.readouterr().out
