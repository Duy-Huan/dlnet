"""`dlnet novelty`: the index of known designs, the nearest neighbours, what is unseen, the words.

Runs and packages here are the real exported examples of `examples/` (their `config.yaml` and
`leaderboard.json` are what `dlnet design` writes), not hand-made stand-ins.
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import re
import shutil
from pathlib import Path

import pytest

from dlnet import cli, novelty
from dlnet import novelty_form as nf
from dlnet.zoo import presets

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples" / "hsi"
N = lambda op, **p: {"op": op, **p}
S = lambda *b: {"op": "seq", "body": list(b)}
BANNED = re.compile(
    r"\b(new|novel|first|original|originality|unique|breakthrough)\b", re.IGNORECASE
)


def make_ws(tmp_path, runs=("indian_pines", "ksc"), cards=True) -> Path:
    """A workspace with the real example runs under runs/ and the shipped paper cards."""
    ws = tmp_path / "ws"
    (ws / "runs").mkdir(parents=True)
    for r in runs:
        shutil.copytree(
            EXAMPLES / r / "output", ws / "runs" / r, ignore=shutil.ignore_patterns("reference")
        )
    if cards:
        shutil.copytree(ROOT / "papers", ws / "papers")
    return ws


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return make_ws(tmp_path_factory.mktemp("nws"))


@pytest.fixture(scope="module")
def idx(ws):
    return novelty.get_index(ws)


def preset(name, kind="map", dims=(3, 32, 32)):
    return copy.deepcopy(presets.presets(kind, dims, "cls", 16)[name])


# ------------------------------------------------------------------------------ the index


def test_index_has_every_source_with_a_size_and_a_date(idx):
    rows = {s["source"]: s for s in idx.sources()}
    assert list(rows) == ["preset", "family", "paper", "run"]  # no meta store was given
    assert rows["preset"]["entries"] > 50 and rows["family"]["entries"] > 50
    assert rows["paper"]["entries"] >= 5 and rows["run"]["entries"] == 6
    for r in rows.values():
        assert r["bytes"] > 0 and re.fullmatch(r"\d{4}-\d\d-\d\d", r["date"]), r
    assert not rows["family"]["skipped"], rows["family"]["skipped"]


def test_a_family_recipe_that_does_not_fit_is_listed_not_dropped(monkeypatch):
    from dlnet.zoo import families

    def broken(cfg, dims):
        raise ValueError("does not fit")

    names, _, kind, head = families.DOMAINS["tabular"]
    monkeypatch.setitem(families.DOMAINS, "tabular", (names, broken, kind, head))
    entries, more = novelty._family_entries()
    assert len(more["skipped"]) == len(names) and more["skipped"][0]["reason"].startswith(
        "ValueError"
    )
    assert not any(e["name"].startswith("tabular/") for e in entries)


def test_index_is_kept_in_the_workspace_and_rebuilt_only_when_a_source_changes(tmp_path):
    ws = make_ws(tmp_path)
    first = novelty.get_index(ws)
    assert first.rebuilt == ["preset", "family", "paper", "run"]
    path = ws / "novelty" / "index.json"
    assert path.exists()
    before = path.read_bytes()
    again = novelty.get_index(ws)
    assert again.rebuilt == [] and path.read_bytes() == before  # nothing changed: nothing written
    # a paper card changes: only the cards are read again
    card = ws / "papers" / "ssftt.yaml"
    card.write_text(card.read_text() + "\n# a comment\n")
    assert novelty.get_index(ws).rebuilt == ["paper"]
    # a run appears: only the runs are read again
    shutil.copytree(
        EXAMPLES / "botswana" / "output",
        ws / "runs" / "botswana",
        ignore=shutil.ignore_patterns("reference"),
    )
    assert novelty.get_index(ws).rebuilt == ["run"]
    assert novelty.get_index(ws).rebuilt == []


def test_index_is_the_same_bytes_for_the_same_inputs(tmp_path):
    a, b = make_ws(tmp_path / "a"), make_ws(tmp_path / "b")
    novelty.get_index(a)
    novelty.get_index(b)
    ja = json.loads((a / "novelty" / "index.json").read_text())
    jb = json.loads((b / "novelty" / "index.json").read_text())
    for sec in (
        "preset",
        "family",
    ):  # the file dates differ between the two copies, the entries not
        assert ja["sections"][sec]["entries"] == jb["sections"][sec]["entries"]
    assert ja["sections"]["run"]["hash"] == jb["sections"]["run"]["hash"]


def test_a_changed_registry_or_form_rebuilds_everything(tmp_path, monkeypatch):
    ws = make_ws(tmp_path, runs=("ksc",), cards=False)
    novelty.get_index(ws)
    monkeypatch.setattr(novelty, "FORM", novelty.FORM + 1)
    assert set(novelty.get_index(ws).rebuilt) >= {"preset", "family", "run"}


def test_a_damaged_index_file_is_rebuilt(tmp_path):
    ws = make_ws(tmp_path, runs=("ksc",), cards=False)
    novelty.get_index(ws)
    (ws / "novelty" / "index.json").write_text("{not json")
    assert "preset" in novelty.get_index(ws).rebuilt


def test_write_false_leaves_no_file(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    novelty.get_index(ws, write=False)
    assert not (ws / "novelty").exists()


def test_a_card_that_cannot_be_read_is_listed_as_skipped(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    (ws / "papers").mkdir()
    (ws / "papers" / "level_a.yaml").write_text(
        "paper: {name: A, title: t, venue: v, url: u}\ninput: {kind: map, dims: [3, 8, 8]}\nclasses: 2\n"
    )
    (ws / "papers" / "broken.yaml").write_text("paper: [unclosed")
    (ws / "papers" / "x.fidelity.json").write_text("{}")  # not a card
    p = novelty.get_index(ws).sections["paper"]
    names = {s["name"] for s in p["info"]["skipped"]}
    assert names == {"level_a.yaml", "broken.yaml"} and p["info"]["entries"] == 0


def test_a_run_that_cannot_be_read_is_listed_as_skipped(tmp_path):
    ws = make_ws(tmp_path, runs=("ksc",), cards=False)
    (ws / "runs" / "bad").mkdir()
    (ws / "runs" / "bad" / "leaderboard.json").write_text(
        json.dumps({"top_k": [{"name": "gone", "rank": 1}]})
    )
    info = novelty.get_index(ws).sections["run"]["info"]
    assert [s["name"] for s in info["skipped"]] == ["runs/bad"] and info["entries"] == 3


def test_meta_store_candidates_are_a_source(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    store = tmp_path / "store.jsonl"
    spec = S(N("linear_act", out=24), N("se"))
    recs = [{"plugin": "tabular", "name": "d1", "features": [1], "family_scores": {"a": 1},
             "dse": [{"cfg": {"spec": spec, "family": "zoo_x"}, "fidelity": 1, "val": 0.5}]},
            {"plugin": "tabular", "name": "d2", "features": [1], "family_scores": {"a": 1}, "dse": [{"cfg": {"family": "f"}}]}]  # fmt: skip
    store.write_text("\n".join(json.dumps(r) for r in recs) + "\nnot json\n")
    i = novelty.get_index(ws, meta_store=store)
    assert i.sections["meta"]["info"]["entries"] == 1
    block = novelty.check(spec, i)
    assert block["nearest"][0]["source"] == "meta" and block["nearest"][0]["ted_ops"] == 0
    assert block["identical_to"] == "d1: zoo_x"
    # a store that is not there is an empty source, said so
    j = novelty.get_index(ws, meta_store=tmp_path / "none.jsonl")
    assert j.sections["meta"]["info"]["entries"] == 0
    assert any("meta store" in x for x in novelty.check(spec, j)["not_checked"])
    # no store given: said so
    assert any("none given" in x for x in novelty.check(spec, novelty.get_index(ws))["not_checked"])


# ------------------------------------------------------------------------------ the check


def test_a_copy_written_differently_is_at_distance_zero(idx):
    spec = preset("resnet")
    twisted = S(
        S(spec) if spec.get("op") != "seq" else S(*spec["body"][:1]),
        *(spec["body"][1:] if spec.get("op") == "seq" else []),
    )
    b = novelty.check(twisted, idx)
    n = b["nearest"][0]
    assert (n["ted_ops"], n["ted_full"]) == (0, 0) and b["identical_to"]
    assert b["identical_to"] == n["name"] and "equal" in b["statement"]


def test_a_preset_with_one_op_swapped_is_nearest_to_that_preset(idx):
    name = "resnet"
    spec = preset(name)
    leaves = [
        n
        for _, n in __import__("dlnet.zoo.space", fromlist=["walk"]).walk(spec)
        if n["op"] == "basic_block"
    ]
    assert leaves, "the preset has a basic_block to swap"
    swapped = copy.deepcopy(spec)
    for _, n in __import__("dlnet.zoo.space", fromlist=["walk"]).walk(swapped):
        if n["op"] == "basic_block":
            n["op"] = "bottleneck"
            n.clear()
            n["op"] = "bottleneck"
            break
    b = novelty.check(swapped, idx, top=5)
    got = [(n["name"], n["ted_ops"]) for n in b["nearest"]]
    assert (name, 1) in got and b["nearest"][0]["ted_ops"] == 1, got
    hit = next(n for n in b["nearest"] if n["name"] == name and n["ted_ops"] == 1)
    assert any("`basic_block`" in w and "`bottleneck`" in w for w in hit["edits"]), hit["edits"]
    assert hit["where"].startswith("library preset, for map ")


def all_distances(idx, spec):
    mine = nf.tree(nf.canonical(spec))
    return sorted(
        nf.ted(mine, idx.tree(e)) for e in {e["digest"]: e for e in idx.entries()}.values()
    )


def test_nearest_is_exact_against_every_entry(idx):
    from dlnet.zoo import space

    base = preset("resnet")
    specs = [preset("convnext"), S(N("conv_bn_act", out=8), N("se"), N("gap")), preset("vit")]
    mutated = copy.deepcopy(base)
    for _, n in space.walk(mutated):
        if n["op"] == "conv_bn_act":
            n["out"] = 99
            break
    specs.append(mutated)
    for spec in specs:
        b = novelty.check(spec, idx, top=4)
        assert [n["ted_ops"] for n in b["nearest"]] == all_distances(idx, spec)[:4]


def test_unseen_op_and_pair_are_listed_and_the_sentence_says_not_seen_in_the_checked_sources(idx):
    known_ops = set().union(*(idx.sets(e)[0] for e in idx.entries()))
    known_pairs = set().union(*(idx.sets(e)[1] for e in idx.entries()))
    a, b = next(
        (a, b)
        for a, b in itertools.permutations(sorted(known_ops), 2)
        if f"{a} -> {b}" not in known_pairs
    )
    spec = S(N(a), N(b), N("op_nobody_has_written"))
    out = novelty.check(spec, idx)
    assert out["unseen_ops"] == ["op_nobody_has_written"]
    assert (
        f"{a} -> {b}" in out["unseen_pairs"]
        and f"{b} -> op_nobody_has_written" in out["unseen_pairs"]
    )
    assert out["statement"].startswith("Not seen in the checked sources: 1 of 3 ops")
    assert f"`{a} -> {b}`" in out["statement"]


def test_a_design_of_known_ops_in_a_known_order_has_nothing_unseen(idx):
    out = novelty.check(preset("resnet"), idx)
    assert out["unseen_ops"] == [] and out["unseen_pairs"] == []
    assert out["statement"].endswith(novelty.ALL_SEEN) or novelty.ALL_SEEN in out["statement"]


def test_many_unseen_pairs_are_cut_in_the_sentence_but_not_in_the_list(idx):
    spec = S(*[N(f"op_{i}") for i in range(12)])
    out = novelty.check(spec, idx)
    assert len(out["unseen_pairs"]) == 11 and "and 5 more" in out["statement"]


def test_the_same_network_in_two_sources_is_one_neighbour_with_an_also(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=True)
    i = novelty.get_index(ws)
    card = next(e for e in i.sections["paper"]["entries"] if e["name"].startswith("ResNet-20"))
    out = novelty.check(card["canon"], i, top=2)
    assert out["nearest"][0]["ted_ops"] == 0
    assert out["identical_to"] and out["nearest"][0]["source"] in ("preset", "family", "paper")


def test_a_run_is_not_its_own_neighbour_and_its_siblings_are_named_apart(ws):
    res = novelty.check_target(ws, "runs/indian_pines")
    assert [d["name"] for d in res["designs"]] == [
        d["name"] for d in novelty.read_designs(ws / "runs" / "indian_pines")
    ]
    for d in res["designs"]:
        b = d["novelty"]
        assert not any(n["name"].startswith("runs/indian_pines/") for n in b["nearest"])
        assert {n["name"] for n in b["same_run"]} <= {x["name"] for x in res["designs"]} - {
            d["name"]
        }
        assert len(b["same_run"]) == 2 and all(n["where"] == "same run" for n in b["same_run"])
        assert d["name"] not in [n["name"] for n in b["same_run"]]


def test_ops_found_only_in_the_same_run_are_not_counted_as_seen(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    spec = S(N("op_only_in_this_run_a"), N("op_only_in_this_run_b"))
    other = S(N("op_only_in_this_run_a"), N("linear_act"))
    i = novelty.get_index(ws, write=False)
    out = novelty.check(
        spec,
        i,
        siblings=[{"name": "top2", "spec": other}, {"name": "top3", "spec": None}],
        run="runs/x",
    )
    assert out["unseen_ops"] == ["op_only_in_this_run_a", "op_only_in_this_run_b"]
    assert out["same_run"][0]["name"] == "top2" and out["same_run"][0]["ted_ops"] == 1


def test_a_package_inside_a_run_leaves_out_its_own_run(ws):
    res = novelty.check_target(ws, "runs/ksc/top1_mambahsi")
    (d,) = res["designs"]
    assert d["name"] == "top1_mambahsi" and res["run"] == "runs/ksc"
    assert not any(n["name"].startswith("runs/ksc/") for n in d["novelty"]["nearest"])
    assert len(d["novelty"]["same_run"]) == 2


def test_a_package_outside_a_run_may_equal_a_stored_design(ws, tmp_path):
    pkg = tmp_path / "copy"
    shutil.copytree(ws / "runs" / "ksc" / "top1_mambahsi", pkg)
    (d,) = novelty.check_target(ws, pkg)["designs"]
    assert d["novelty"]["same_run"] == []
    stored = next(n for n in d["novelty"]["nearest"] if n["name"] == "runs/ksc/top1_mambahsi")
    assert (stored["ted_ops"], stored["ted_full"], stored["where"]) == (0, 0, "earlier run")
    assert d["novelty"]["identical_to"] == "runs/ksc/top1_mambahsi" or d["novelty"]["identical_to"]


def test_rank_picks_one_design_and_a_missing_rank_is_an_error(ws):
    (d,) = novelty.check_target(ws, "runs/ksc", rank=2)["designs"]
    assert d["rank"] == 2
    with pytest.raises(ValueError, match="no design of rank 9"):
        novelty.check_target(ws, "runs/ksc", rank=9)


def test_a_design_without_a_zoo_spec_says_why(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "config.yaml").write_text(json.dumps({"arch": None}))
    (d,) = novelty.check_target(ws, pkg)["designs"]
    assert d["novelty"]["status"] == "not_checked" and novelty.NO_SPEC in d["novelty"]["reason"]
    assert "Not checked: " in novelty.markdown(
        d["novelty"]
    ) and novelty.LITERATURE in novelty.markdown(d["novelty"])


def test_a_folder_that_is_no_design_is_an_error(ws, tmp_path):
    with pytest.raises(ValueError, match="neither a package"):
        novelty.check_target(ws, tmp_path)


def test_workspace_of_an_output_folder(tmp_path, monkeypatch):
    assert novelty.workspace_of(tmp_path / "w" / "runs" / "a") == (tmp_path / "w").resolve()
    monkeypatch.setenv("DLNET_NOVELTY_HOME", str(tmp_path / "env"))
    assert novelty.workspace_of(tmp_path / "x") == (tmp_path / "env").resolve()
    monkeypatch.delenv("DLNET_NOVELTY_HOME")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert (
        novelty.workspace_of("dlnet_out")
        == (tmp_path / "cache" / "dlnet" / "novelty-workspace").resolve()
    )
    assert not (tmp_path / "novelty").exists()  # nothing is written into the current folder


def test_blocks_for_run_name_the_siblings_and_leave_the_run_out(tmp_path):
    ws = make_ws(tmp_path, runs=("ksc",), cards=False)
    chosen = [{"cfg": {"family": "a", "spec": preset("resnet")}}, {"cfg": {"family": "b", "spec": preset("vit")}},
              {"cfg": {"family": "legacy"}}]  # fmt: skip
    blocks, info = novelty.blocks_for_run(ws / "runs" / "ksc", chosen)
    assert [b["status"] for b in blocks] == ["checked", "checked", "not_checked"]
    assert [n["name"] for n in blocks[0]["same_run"]] == ["top2_b"]
    assert not any(n["name"].startswith("runs/ksc/") for n in blocks[0]["nearest"])
    assert info["seconds"] >= 0 and "run" in info["rebuilt"]


def test_blocks_for_run_survive_an_index_that_cannot_be_built(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise OSError("disk is full")

    monkeypatch.setattr(novelty, "get_index", broken)
    blocks, info = novelty.blocks_for_run(
        tmp_path / "ws" / "runs" / "a", [{"cfg": {"family": "a", "spec": preset("resnet")}}]
    )
    assert (
        blocks[0]["status"] == "not_checked"
        and "disk is full" in blocks[0]["reason"]
        and info["rebuilt"] == []
    )


# ------------------------------------------------------------------------------ the CLI


def test_cli_text_for_a_run(ws, capsys):
    assert cli.main(["novelty", "runs/ksc", "--workspace", str(ws), "--rank", "1"]) == 0
    cap = capsys.readouterr()
    assert "# top1_mambahsi" in cap.out and "## Nearest known designs" in cap.out
    assert novelty.LITERATURE in cap.out and cap.out.count(novelty.READING) == 1
    assert "[novelty] index of" in cap.err and " s" in cap.err


def test_cli_json_is_the_same_bytes_twice(ws, capsys):
    argv = ["novelty", "runs/ksc", "--workspace", str(ws), "--json"]
    outs = []
    for _ in range(2):
        assert cli.main(argv) == 0
        outs.append(capsys.readouterr().out)
    assert outs[0] == outs[1]
    d = json.loads(outs[0])
    assert set(d) == {"target", "run", "designs", "sources"} and "_seconds" not in d
    assert d["designs"][0]["novelty"]["status"] == "checked"


def test_cli_errors_are_one_line_and_exit_2(ws, tmp_path, capsys):
    assert cli.main(["novelty", str(tmp_path), "--workspace", str(ws)]) == 2
    assert "dlnet novelty: " in capsys.readouterr().err
    assert cli.main(["novelty", "runs/ksc", "--workspace", str(ws), "--rank", "7"]) == 2


def test_cli_top_and_meta_store_and_papers_options(ws, tmp_path, capsys):
    (tmp_path / "cards").mkdir()
    assert cli.main(["novelty", "runs/ksc", "--rank", "1", "--workspace", str(ws), "--top", "1", "--json",
                     "--papers", str(tmp_path / "cards"), "--meta-store", str(tmp_path / "m.jsonl")]) == 0  # fmt: skip
    d = json.loads(capsys.readouterr().out)["designs"][0]["novelty"]
    assert len(d["nearest"]) == 1
    assert any(x.startswith("paper cards: no folder") for x in d["not_checked"])
    assert any("meta store: it holds no stored candidates" in x for x in d["not_checked"])


# ------------------------------------------------------------------------------ the words


def _strings(path: Path):
    """Every string constant of a module that can be printed: docstrings left out."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and ast.get_docstring(node, clean=False) is not None
        ):
            doc.add(id(node.body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc:
            yield node.value


@pytest.mark.parametrize("name", ["novelty.py", "novelty_cli.py", "novelty_form.py"])
def test_no_sentence_the_code_can_print_claims_new_or_first(name):
    for s in _strings(ROOT / "dlnet" / name):
        assert not BANNED.search(s), f"{name}: {s!r}"


def test_the_rendered_reports_do_not_either(ws):
    res = novelty.check_target(ws, "runs/indian_pines", top=5)
    texts = [novelty.markdown(d["novelty"]) for d in res["designs"]]
    texts.append(novelty.markdown(novelty.not_checked_block("x")))
    texts.append(json.dumps(res))
    for t in texts:
        assert not BANNED.search(t), BANNED.search(t)


def test_every_report_says_the_literature_was_not_searched_and_the_reading_once(ws):
    for d in novelty.check_target(ws, "runs/indian_pines")["designs"]:
        t = novelty.markdown(d["novelty"])
        assert t.count(novelty.LITERATURE) == 1 and t.count(novelty.READING) == 1
        assert "Checked sources:" in t and "| preset |" in t
        assert d["novelty"]["literature"] == novelty.LITERATURE


def test_a_statement_names_the_exact_match_and_what_is_unseen():
    near = {"name": "resnet", "where": "library preset"}
    s = novelty.statement(["a"], ["a -> b"], near, 3, 2)
    assert s.startswith("The structure and the parameters equal `resnet` (library preset).")
    assert "Not seen in the checked sources: 1 of 3 ops (`a`) and 1 of 2 op pairs (`a -> b`)." in s
    assert (
        novelty.statement([], ["x -> y"], None, 2, 1)
        == "Not seen in the checked sources: 1 of 1 op pairs (`x -> y`)."
    )


def test_what_differs_covers_every_kind_of_edit(idx):
    spec = S(N("conv_bn_act", out=8), N("se"), N("cbam"), N("gap"))
    b = novelty.check(S(N("conv_bn_act", out=12), N("eca"), N("gap"), N("op_x")), idx, top=3)
    text = novelty.markdown(b)
    assert "What differs from" in text
    words = novelty.edit_words(
        [("replace", "a", "b", "body.1"), ("remove", "c", None, ""), ("add", None, "d", "body.2")]
    )
    assert words[0] == "the neighbour has `a` where this design has `b`, at `body.1`"
    assert words[1] == "`c` is in the neighbour only, at the top of the design of the neighbour"
    assert words[2] == "`d` is in this design only, at `body.2`"
    assert spec


def test_an_identical_neighbour_says_no_difference_and_a_long_script_is_cut(idx):
    same = novelty.markdown(novelty.check(preset("resnet"), idx))
    assert "no difference in the ops or the parameters" in same
    long = novelty.check(S(*[N(f"zz_{i}") for i in range(30)]), idx, top=1)
    assert long["nearest"][0]["edits_total"] > novelty.EDITS_SHOWN
    assert len(long["nearest"][0]["edits"]) == novelty.EDITS_SHOWN and "more" in novelty.markdown(
        long
    )


def test_family_recipe_note_and_empty_index(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    i = novelty.get_index(ws, write=False)
    assert "reference configuration" in novelty.markdown(novelty.check(preset("resnet"), i))
    i.sections.clear()
    i.sections.update(
        {"run": {"info": {"entries": 0, "bytes": 0, "date": None, "skipped": []}, "entries": []}}
    )
    out = novelty.check(preset("resnet"), i)
    assert out["nearest"] == [] and "No design in the checked sources" in novelty.markdown(out)
    assert any("workspace has no exported design" in x for x in out["not_checked"])
    assert out["unseen_ops"]  # with nothing to compare with, everything is unseen


def test_the_distances_are_reported_apart_and_no_score_is_made_up(ws):
    (d,) = novelty.check_target(ws, "runs/ksc", rank=1)["designs"]
    n = d["novelty"]["nearest"][0]
    assert {"ted_ops", "ted_full", "ops", "pairs", "size"} <= set(n)
    assert not any("score" in k for k in n) and "score" not in json.dumps(d["novelty"]).replace(
        "seed_score", ""
    )


def test_no_card_folder_and_a_run_outside_the_workspace(tmp_path):
    ws = make_ws(tmp_path, runs=(), cards=False)
    i = novelty.get_index(ws, papers=tmp_path / "no_such_folder", write=False)
    assert i.sections["paper"]["info"]["files"] == 0
    assert any(
        x.startswith("paper cards: no folder")
        for x in novelty.check(preset("resnet"), i)["not_checked"]
    )
    outside = tmp_path / "elsewhere" / "ksc"
    shutil.copytree(
        EXAMPLES / "ksc" / "output", outside, ignore=shutil.ignore_patterns("reference")
    )
    res = novelty.check_target(ws, outside, rank=1)
    assert res["run"] == outside.resolve().as_posix()
    assert len(res["designs"][0]["novelty"]["same_run"]) == 2


def test_a_stored_design_without_a_spec_is_left_out_of_the_index(tmp_path):
    ws = make_ws(tmp_path, runs=("ksc",), cards=False)
    cfg = ws / "runs" / "ksc" / "top1_mambahsi" / "config.yaml"
    data = json.loads(cfg.read_text())
    data["arch"]["spec"] = None
    cfg.write_text(json.dumps(data))
    assert novelty.get_index(ws, write=False).sections["run"]["info"]["entries"] == 2


def test_the_sentence_with_unseen_ops_only():
    assert (
        novelty.statement(["a", "b"], [], None, 4, 3)
        == "Not seen in the checked sources: 2 of 4 ops (`a`, `b`)."
    )
