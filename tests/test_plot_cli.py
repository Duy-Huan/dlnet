"""Tests for `dlnet plot` CLI, run-folder loading, and `scripts/gen_docs.py::render_plot_docs`."""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from dlnet import cli
from dlnet.cli_util import CliError
from dlnet.toolbox.plot import PLOTS, list_plots


def _make_run_dir(tmp_path: Path, *, with_metrics: bool = True) -> Path:
    run = tmp_path / "run_demo"
    run.mkdir(parents=True)
    board = {
        "task": "classification",
        "metric": "accuracy",
        "verdict": {
            "best_reference": "random_forest",
            "val_margin": 0.08,
            "val_noise": 0.02,
            "test_margin": 0.07,
            "test_noise": 0.02,
            "beats_reference": True,
            "single_seed": False,
            "indicative_win": False,
            "leaky_split": False,
            "test_optimistic": False,
        },
        "top_k": [
            {
                "rank": 1,
                "name": "top1_afno",
                "params": 42000,
                "val_mean": 0.86,
                "val_std": 0.01,
                "val_noise": 0.015,
                "epochs": 30,
                "n_runs": 3,
                "runs": {"val": [0.85, 0.86, 0.87]},
            },
            {
                "rank": 2,
                "name": "top2_mlp",
                "params": 18000,
                "val_mean": 0.80,
                "val_std": 0.02,
                "val_noise": 0.02,
                "epochs": 30,
                "n_runs": 3,
                "runs": {"val": [0.78, 0.80, 0.82]},
            },
        ],
        "reference": [
            {"name": "random_forest", "val": 0.78, "test": {"accuracy": 0.77}},
        ],
    }
    (run / "leaderboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8")
    (run / "profile.json").write_text(
        json.dumps({"plugin": "tabular", "n_samples": 200, "n_classes": 3}, indent=2),
        encoding="utf-8",
    )
    if with_metrics:
        t1 = run / "trials" / "top1_afno"
        t1.mkdir(parents=True)
        lines = [
            json.dumps({"epoch": 1, "val": 0.60, "elapsed_s": 2.0}),
            json.dumps({"epoch": 2, "val": 0.75, "elapsed_s": 4.0}),
            json.dumps({"epoch": 3, "val": 0.86, "elapsed_s": 6.0}),
        ]
        (t1 / "metrics.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_cli_plot_list_text_and_json(capsys):
    rc = cli.main(["plot", "list"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "ranking_bars" in out
    assert "confusion_matrix" in out

    rc2 = cli.main(["plot", "list", "--json"])
    assert rc2 == 0
    rows = json.loads(capsys.readouterr().out)
    names = {r["name"] for r in rows}
    assert names == set(PLOTS.keys())
    assert len(list_plots()) == len(PLOTS)


@pytest.mark.parametrize(
    "plot_name",
    [
        "ranking_bars",
        "paired_difference",
        "verdict_strip",
        "seed_variance",
        "pareto_front",
        "learning_curves",
        "budget_vs_score",
    ],
)
def test_cli_plot_show_from_run_folder(tmp_path: Path, plot_name: str, capsys):
    run = _make_run_dir(tmp_path)
    out_svg = tmp_path / f"{plot_name}.svg"
    rc = cli.main(["plot", "show", plot_name, "--run", str(run), "--out", str(out_svg)])
    assert rc == 0
    assert out_svg.is_file()
    root = ET.fromstring(out_svg.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg")
    stdout = capsys.readouterr().out
    assert str(out_svg) in stdout


def test_cli_plot_show_stdout_and_json(tmp_path: Path, capsys):
    run = _make_run_dir(tmp_path)
    # Without --out: writes SVG directly to stdout
    rc = cli.main(["plot", "show", "verdict_strip", "--run", str(run)])
    assert rc == 0
    svg_out = capsys.readouterr().out
    assert ET.fromstring(svg_out).tag.endswith("svg")

    # With --out and --json
    out_svg = tmp_path / "v.svg"
    rc2 = cli.main(
        ["plot", "show", "verdict_strip", "--run", str(run), "--out", str(out_svg), "--json"]
    )
    assert rc2 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "verdict_strip"
    assert payload["out"] == str(out_svg)
    assert payload["data"]["status"] == "beats"

    # Top-level metrics.jsonl fallback (with blank line and closing summary row)
    run_top = _make_run_dir(tmp_path / "topm", with_metrics=False)
    (run_top / "metrics.jsonl").write_text(
        "\n"
        + json.dumps({"epoch": 1, "val_score": 0.5, "seconds": 1.5})
        + "\n"
        + json.dumps({"epoch": 2, "val_score": 0.7, "seconds": 3.0})
        + "\n"
        + json.dumps({"summary": True})
        + "\n",
        encoding="utf-8",
    )
    rc3 = cli.main(["plot", "show", "learning_curves", "--run", str(run_top)])
    assert rc3 == 0
    assert ET.fromstring(capsys.readouterr().out).tag.endswith("svg")

    # Empty metrics.jsonl files (no epoch rows) + row without per-run scores fallback
    run_empty_m = _make_run_dir(tmp_path / "emptym", with_metrics=False)
    board = json.loads((run_empty_m / "leaderboard.json").read_text(encoding="utf-8"))
    for row in board["top_k"]:
        row.pop("runs", None)
    (run_empty_m / "leaderboard.json").write_text(json.dumps(board), encoding="utf-8")
    (run_empty_m / "metrics.jsonl").write_text(
        json.dumps({"summary": True}) + "\n", encoding="utf-8"
    )
    t_empty = run_empty_m / "trials" / "t0"
    t_empty.mkdir(parents=True)
    (t_empty / "metrics.jsonl").write_text("\n", encoding="utf-8")
    rc4 = cli.main(["plot", "show", "seed_variance", "--run", str(run_empty_m)])
    assert rc4 == 0
    assert ET.fromstring(capsys.readouterr().out).tag.endswith("svg")


def test_cli_plot_show_errors(tmp_path: Path):
    run = _make_run_dir(tmp_path, with_metrics=False)

    with pytest.raises(CliError, match="needs a plot name"):
        cli.main(["plot", "show", "--run", str(run)])

    with pytest.raises(CliError, match="needs --run"):
        cli.main(["plot", "show", "ranking_bars"])

    with pytest.raises(CliError, match="unknown plot"):
        cli.main(["plot", "show", "not_a_plot", "--run", str(run)])

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(CliError, match="leaderboard.json"):
        cli.main(["plot", "show", "ranking_bars", "--run", str(empty_dir)])

    with pytest.raises(CliError, match="metrics.jsonl"):
        cli.main(["plot", "show", "learning_curves", "--run", str(run)])

    with pytest.raises(CliError, match="metrics.jsonl"):
        cli.main(["plot", "show", "budget_vs_score", "--run", str(run)])

    with pytest.raises(CliError, match="cannot be rendered"):
        cli.main(["plot", "show", "confusion_matrix", "--run", str(run)])


def test_gen_docs_render_plot_docs():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "scripts"))
    import gen_docs

    md = gen_docs.render_plot_docs()
    assert "## Plots" in md
    assert md.isascii()
    for name in PLOTS:
        assert f"`{name}`" in md
