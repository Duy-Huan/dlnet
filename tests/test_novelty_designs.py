"""`dlnet design` writes the novelty block of every exported design, and `dlnet novelty` agrees.

Each case goes through the real CLI (in-process): a tabular design, a design made with
`--dse motifs`, a diffusion design, an HSI fusion design (two inputs) and a design that comes from a
paper card. Bugs of 2.14 came from packages that were only tested alone.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dlnet import cli, novelty
from dlnet.plugins.hsi_sr import HSISuperResolutionPlugin

ROOT = Path(__file__).resolve().parent.parent
BANNED = re.compile(
    r"\b(new|novel|first|original|originality|unique|breakthrough)\b", re.IGNORECASE
)
FAST = ["--budget", "150ep", "--topk", "2", "--zoo", "4", "--per-family", "1", "--evolve", "1",
        "--evolve-pop", "2", "--no-cache", "--no-builtin-meta"]  # fmt: skip


def scene(h=32, w=32, bands=4, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    pats = np.stack(
        [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
    )
    cube = np.einsum("khw,kb->hwb", pats, rng.random((3, bands))) + 0.05 * rng.random((h, w, bands))
    return (cube - cube.min()).astype(np.float32)


def csv_file(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
    p = tmp_path / "a.csv"
    pd.DataFrame({**{f"x{i}": X[:, i] for i in range(5)}, "y": y}).to_csv(p, index=False)
    return p


def sr_argv(tmp_path, out, *extra):
    np.savez(tmp_path / "scene.npz", hr=scene())
    return ["design", "--data", str(tmp_path / "scene.npz"), "--plugin", "hsi_sr", "--scale", "2",
            "--sr-patch", "16", "--budget", "8ep", "--rungs", "1,2", "--topk", "2", "--zoo", "0",
            "--evolve", "0", "--no-proxies", "--seed", "0", "--out", str(out), *extra]  # fmt: skip


def design(argv, out: Path) -> dict:
    assert cli.main(argv) == 0
    return json.loads((out / "leaderboard.json").read_text())


def check_run(ws: Path, out: Path, board: dict, capsys=None) -> list[dict]:
    """What every design of every kind must satisfy; returns the novelty blocks."""
    blocks = [r["novelty"] for r in board["top_k"]]
    rel = out.relative_to(ws).as_posix()
    assert len(blocks) == len(board["top_k"]) >= 1
    for r, b in zip(board["top_k"], blocks, strict=True):
        assert b["status"] == "checked" and b["nearest"], r["name"]
        assert not any(n["name"].startswith(f"{rel}/") for n in b["nearest"]), (
            "a run is its own neighbour"
        )
        assert {n["name"] for n in b["same_run"]} <= {x["name"] for x in board["top_k"]} - {
            r["name"]
        }
        assert b["literature"] == novelty.LITERATURE and b["reading"] == novelty.READING
        text = (out / r["name"] / "report.md").read_text()
        section = text[text.index("## Nearest known designs") :]
        assert section.count(novelty.LITERATURE) == 1 and section.count(novelty.READING) == 1
        assert not BANNED.search(section) and not BANNED.search(json.dumps(b)), r["name"]
        assert {s["source"] for s in b["checked"]} >= {"preset", "family", "paper", "run"}
    # the index is in the workspace, never in a package
    assert (ws / "novelty" / "index.json").exists()
    assert not list(out.rglob("index.json"))
    # `dlnet novelty` on the finished run says the same about what the design is nearest to
    res = novelty.check_target(ws, out)
    for r, d in zip(board["top_k"], res["designs"], strict=True):
        a, b = r["novelty"], d["novelty"]
        for key in ("design", "nearest", "same_run", "unseen_ops", "unseen_pairs", "identical_to"):
            assert a[key] == b[key], (r["name"], key)
    return blocks


def test_a_tabular_design_and_the_cli_agree(tmp_path, capsys):
    ws = tmp_path / "ws"
    out = ws / "runs" / "a"
    board = design(
        ["design", "--data", str(csv_file(tmp_path)), "--target", "y", *FAST, "--out", str(out)],
        out,
    )
    blocks = check_run(ws, out, board)
    err = capsys.readouterr().err
    assert re.search(
        r"\[novelty\] index of known designs: \d+\.\d s \(rebuilt: preset, family, paper, run\)",
        err,
    )
    assert "outside the budget" in err
    # the text of the command
    assert cli.main(["novelty", str(out), "--workspace", str(ws), "--rank", "1"]) == 0
    text = capsys.readouterr().out
    assert f"# {board['top_k'][0]['name']}" in text and blocks[0]["statement"] in text


def test_a_second_run_sees_the_first_as_an_earlier_run_and_a_rerun_does_not_see_itself(tmp_path):
    ws = tmp_path / "ws"
    data = ["--data", str(csv_file(tmp_path)), "--target", "y"]
    a, b = ws / "runs" / "a", ws / "runs" / "b"
    design(["design", *data, *FAST, "--out", str(a)], a)
    board = design(["design", *data, *FAST, "--out", str(b)], b)
    check_run(ws, b, board)
    assert any(n["name"].startswith("runs/a/") and n["where"] == "earlier run"
               for r in board["top_k"] for n in r["novelty"]["nearest"]), "the earlier run is a source"  # fmt: skip
    again = design(["design", *data, *FAST, "--out", str(b)], b)  # the same folder again
    check_run(ws, b, again)
    assert [r["novelty"]["nearest"] for r in again["top_k"]] == [
        r["novelty"]["nearest"] for r in board["top_k"]
    ]


def test_a_design_made_with_dse_motifs(tmp_path):
    ws = tmp_path / "ws"
    out = ws / "runs" / "m"
    store = tmp_path / "store.jsonl"
    argv = ["design", "--data", str(csv_file(tmp_path)), "--target", "y", "--budget", "100ep", "--topk", "2",
            "--zoo", "8", "--per-family", "1", "--evolve", "1", "--evolve-pop", "4", "--seed", "3",
            "--no-cache", "--no-builtin-meta", "--dse", "motifs", "--meta-store", str(store), "--out", str(out)]  # fmt: skip
    board = design(argv, out)
    assert board["dse"]["report"] == "search_report.json"
    check_run(ws, out, board)
    # the store now holds the candidates of that run: the next run checks them as a source
    out2 = ws / "runs" / "m2"
    board2 = design([*argv[:-1], str(out2)], out2)
    srcs = {s["source"]: s for s in board2["top_k"][0]["novelty"]["checked"]}
    assert srcs["meta"]["entries"] > 0
    assert not any(
        "meta store: none given" in x for x in board2["top_k"][0]["novelty"]["not_checked"]
    )


@pytest.fixture
def diffusion_only(monkeypatch):
    real = HSISuperResolutionPlugin.generate

    def generate(self, prof, *a, **k):
        return [c for c in real(self, prof, *a, **k) if c["family"] == "ddpm_resnet"][:1]

    monkeypatch.setattr(HSISuperResolutionPlugin, "generate", generate)


def test_a_diffusion_design(tmp_path, diffusion_only):
    ws = tmp_path / "ws"
    out = ws / "runs" / "d"
    board = design(sr_argv(tmp_path, out, "--diffusion-steps", "2"), out)
    cfg = json.loads((out / board["top_k"][0]["name"] / "config.yaml").read_text())
    assert cfg["arch"].get("diffusion"), "the package is a diffusion package"
    blocks = check_run(ws, out, board)
    assert blocks[0]["nearest"][0]["name"].startswith("hsi_diffusion/") or any(
        n["name"].startswith("hsi_diffusion/") for n in blocks[0]["nearest"])  # fmt: skip


def test_an_hsi_fusion_design_with_two_inputs(tmp_path):
    ws = tmp_path / "ws"
    out = ws / "runs" / "f"
    board = design(sr_argv(tmp_path, out, "--task", "fusion", "--msi-bands", "3"), out)
    cfg = json.loads((out / board["top_k"][0]["name"] / "config.yaml").read_text())
    assert cfg["arch"]["head"] == "fuse"
    blocks = check_run(ws, out, board)
    assert any(n["name"].startswith("hsi_fusion/") for b in blocks for n in b["nearest"])


CARD = """\
paper:
  name: Toy Net
  title: A toy
  venue: nowhere
  url: https://example.org/toy
input: {kind: map, dims: [3, 8, 8]}
classes: 4
blocks:
  res8:
    - {id: c1, module: conv_bn_act, args: {out: 8, k: 3}}
    - {id: c2, module: conv_bn_act, args: {out: 8, k: 3, act: identity}}
    - {id: sum, from: [c2, input], module: add}
architecture:
  - {id: stem, module: conv_bn_act, args: {out: 8}}
  - {id: body, module: res8, repeats: 2}
  - {id: side, from: stem, module: conv_bn_act, args: {out: 4, k: 1}}
  - {id: cat, from: [body, side], module: concat}
  - {id: pool, module: gap}
training: {optimizer: adam, lr: 0.002, batch: 16, epochs: 5}
"""


def test_a_design_from_a_paper_card_is_its_own_card(tmp_path, capsys):
    """The package of a card is compared with the cards of the workspace: it equals its own card, and
    the report names it. A card without `architecture` is skipped and listed."""
    ws = tmp_path / "ws"
    (ws / "papers").mkdir(parents=True)
    card = ws / "papers" / "toy.yaml"
    card.write_text(CARD)
    (ws / "papers" / "level_a.yaml").write_text(
        "paper: {name: A, title: t, venue: v, url: u}\ninput: {kind: map, dims: [3, 8, 8]}\nclasses: 2\n"
    )
    pkgs = ws / "runs" / "pkgs"
    assert cli.main(["paper", "build", str(card), "--out", str(pkgs)]) == 0
    pkg = pkgs / "paper_toy_net"
    capsys.readouterr()
    assert cli.main(["novelty", str(pkg), "--workspace", str(ws), "--json"]) == 0
    d = json.loads(capsys.readouterr().out)["designs"][0]["novelty"]
    assert d["identical_to"] == "Toy Net (toy.yaml)" and d["nearest"][0]["where"] == "paper card"
    assert any("level_a.yaml" in x for x in d["not_checked"])
    assert d["design"]["size"] > 5 and "conv_bn_act" in d["design"]["ops"]
    text = novelty.markdown(d)
    assert "Toy Net (toy.yaml)" in text and not BANNED.search(text)


def test_a_design_run_with_papers_checks_the_cards_too(tmp_path):
    ws = tmp_path / "ws"
    cards = ws / "papers"
    cards.mkdir(parents=True)
    shutil.copy(ROOT / "papers" / "resnet20_cifar.yaml", cards / "resnet20_cifar.yaml")
    out = ws / "runs" / "p"
    board = design(
        ["design", "--data", str(csv_file(tmp_path)), "--target", "y", *FAST, "--out", str(out)],
        out,
    )
    srcs = {s["source"]: s for s in board["top_k"][0]["novelty"]["checked"]}
    assert srcs["paper"]["entries"] == 1


def test_a_run_that_cannot_write_the_index_still_finishes(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    out = ws / "runs" / "x"
    monkeypatch.setattr(
        novelty,
        "get_index",
        lambda *a, **k: (_ for _ in ()).throw(OSError("read-only file system")),
    )
    board = design(
        ["design", "--data", str(csv_file(tmp_path)), "--target", "y", *FAST, "--out", str(out)],
        out,
    )
    b = board["top_k"][0]["novelty"]
    assert b["status"] == "not_checked" and "read-only file system" in b["reason"]
    assert "Not checked:" in (out / board["top_k"][0]["name"] / "report.md").read_text()
