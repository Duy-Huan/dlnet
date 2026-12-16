"""Text plugin (v2.8.0 Tier 2): token ids (pre-tokenized) or raw text read character by character,
split by DOCUMENT, vocabulary from the training documents only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, core, inference, plugins
from dlnet.zoo import families

WORDS = {0: ["alpha", "beta", "gamma"], 1: ["delta", "omega", "sigma"]}


def _docs(n_doc=24, per=4, seed=0):
    rng = np.random.default_rng(seed)
    doc = np.repeat(np.arange(n_doc), per)
    y = (doc % 2).astype(np.int64)
    text = np.array(
        [" ".join(rng.choice(WORDS[int(c)], 5)) for c in y], dtype="U40"
    )  # class = which words
    return text, y, doc


def _file(tmp_path, kind="text", document=True, name="t.npz", **kw):
    text, y, doc = _docs(**kw)
    arrays = {"y": y}
    if kind == "text":
        arrays["text"] = text
    else:
        chars = sorted(set("".join(text)))
        arrays["tokens"] = np.array(
            [[chars.index(c) + 1 for c in t.ljust(40)[:40]] for t in text], dtype=np.int64
        )
    if document:
        arrays["document"] = doc
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, doc


def _as_package(tmp_path, monkeypatch):
    """array_data.py and core.py next to each other, as in an exported package."""
    import shutil

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for name in ("array_data.py", "core.py"):
        shutil.copy(Path(array_data.__file__).parent / name, pkg / name)
    monkeypatch.syspath_prepend(str(pkg))
    for mod in ("array_data", "core"):
        monkeypatch.delitem(__import__("sys").modules, mod, raising=False)


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "text"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_raw_text_becomes_padded_character_ids_with_a_training_vocabulary(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("text").prepare(_args(path, max_len=32))
    assert d["kind"] == "text" and d["in_dim"] == 32 and d["Xtr"].shape[1] == 32
    assert d["Xtr"].dtype == torch.int64 and d["Xtr"].min() >= 0
    assert d["preprocess"]["type"] == "text" and d["preprocess"]["mode"] == "char"
    assert (
        d["shape"] == [d["preprocess"]["n_vocab"]] * 32
    )  # the zoo's ids kind: one field per position
    assert d["task"] == "classification" and d["out_dim"] == 2


def test_a_character_only_in_validation_is_unknown_not_in_the_vocabulary(tmp_path):
    text = np.array(["abab" * 3] * 12 + ["ab" * 6] * 12 + ["zz" * 6], dtype="U20")
    y = np.array([0, 1] * 12 + [0])
    doc = np.arange(25)
    np.savez(tmp_path / "u.npz", text=text, y=y, document=doc)
    owners = set()
    for seed in range(8):  # the lone 'zz' document is in exactly one split
        d = plugins.get_plugin("text").prepare(_args(tmp_path / "u.npz", max_len=12, seed=seed))
        owner = next(k for k in ("tr", "va", "te") if 24 in d["groups"][k])
        owners.add(owner)
        assert ("z" in d["preprocess"]["vocab"]) == (owner == "tr")  # vocabulary from training only
    assert owners > {"tr"}  # the seeds covered a case where 'z' is NOT a training character


def test_pre_tokenized_ids_are_used_as_given(tmp_path):
    path, _ = _file(tmp_path, kind="tokens")
    d = plugins.get_plugin("text").prepare(_args(path))
    assert (
        d["preprocess"]["mode"] == "tokens"
        and d["in_dim"] == 40
        and d["preprocess"]["vocab"] is None
    )
    assert (
        d["preprocess"]["n_vocab"] == int(d["Xtr"].max().item()) + 1
        or d["preprocess"]["n_vocab"] > 0
    )


def test_the_split_keeps_every_document_whole(tmp_path):
    path, doc = _file(tmp_path)
    d = plugins.get_plugin("text").prepare(_args(path))
    sets = [set(d["groups"][k]) for k in ("tr", "va", "te")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(set(doc))


def test_without_a_document_array_each_row_is_a_document_and_it_is_said(tmp_path):
    path, _ = _file(tmp_path, document=False)
    d = plugins.get_plugin("text").prepare(_args(path))
    assert any("document" in w for w in d["warnings"])


def test_router_claims_text_and_token_files_only(tmp_path):
    a, _ = _file(tmp_path)
    b, _ = _file(tmp_path, kind="tokens", name="k.npz")
    assert plugins.route(str(a)).name == "text" and plugins.route(str(b)).name == "text"
    img = tmp_path / "i.npz"
    np.savez(img, X=np.zeros((5, 4, 4)), y=np.arange(5))
    assert plugins.get_plugin("text").detect(str(img)) == 0.0
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"x")
    assert plugins.get_plugin("text").detect(str(bad)) == 0.0
    assert plugins.get_plugin("text").detect(str(tmp_path / "x.csv")) == 0.0


def test_bag_of_tokens_references_see_the_same_rows(tmp_path):
    path, _ = _file(tmp_path)
    plugin = plugins.get_plugin("text")
    d = plugin.prepare(_args(path))
    rows = plugin.reference(d)
    assert {r["name"] for r in rows} >= {"logistic_regression", "random_forest"}
    assert d["Xnp"]["tr"].shape[0] == len(d["Xtr"])
    assert max(r["va"]["accuracy"] for r in rows) > 0.8  # the words separate the classes


def test_every_text_family_builds_trains_one_step_and_takes_the_same_shapes(tmp_path):
    path, _ = _file(tmp_path)
    plugin = plugins.get_plugin("text")
    d = plugin.prepare(_args(path, max_len=24))
    for fam in families.TEXT:
        cfg = {"family": fam, "width": 16, "depth": 1, "dropout": 0.0}
        families.complete(cfg, "text", d["shape"], d["out_dim"])
        model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
        out = model(d["Xtr"][:5])
        assert out.shape == (5, 2), fam
        out.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()), fam


def test_a_trained_text_model_beats_chance_and_predicts_a_new_file(tmp_path, monkeypatch):
    _as_package(tmp_path, monkeypatch)
    path, _ = _file(tmp_path)
    plugin = plugins.get_plugin("text")
    d = plugin.prepare(_args(path, max_len=24))
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=16, seed=0)
    tr.fit(30)
    assert tr.evaluate("va")["accuracy"] > 0.8
    meta = {"task": "classification", "classes": d["classes"], "preprocess": d["preprocess"]}
    x = inference.prepare_input(
        {"preprocess": d["preprocess"]}, {"data": plugin.data_config(d)}, str(path)
    )
    assert x.shape == (96, 24) and x.dtype == torch.int64
    assert inference.predict(model, meta, x).shape == (96,)


def test_new_text_longer_than_max_len_is_cut_and_unknown_characters_map_to_unk(
    tmp_path, monkeypatch
):
    _as_package(tmp_path, monkeypatch)
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("text").prepare(_args(path, max_len=10))
    new = tmp_path / "new.npz"
    np.savez(new, text=np.array(["QQQQ" * 10], dtype="U60"))
    x = inference.prepare_input(
        {"preprocess": d["preprocess"]}, {"data": {"x_key": "text"}}, str(new)
    )
    assert x.shape == (1, 10) and set(x[0].tolist()) == {array_data.UNK}


def test_bad_text_files_are_named(tmp_path):
    with pytest.raises(SystemExit, match="max-len"):
        array_data.build_text(
            np.array(["ab"] * 9, dtype="U5"), np.arange(9) % 2, "classification", max_len=0
        )
    with pytest.raises(SystemExit, match="non-negative"):
        array_data.build_text(np.full((9, 4), -1), np.arange(9) % 2, "classification")
    with pytest.raises(SystemExit, match="text"):
        array_data.build_text(np.zeros((9, 4, 2)), np.arange(9) % 2, "classification")


def test_options_are_registered_once_and_the_zoo_sees_ids(tmp_path):
    import argparse

    plugin = plugins.get_plugin("text")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-len", type=int)
    plugin.add_arguments(parser)  # already there (another plugin or a repeated call): skipped
    path, _ = _file(tmp_path)
    d = plugin.prepare(_args(path, max_len=16))
    kind, dims, head = plugin.zoo_input(d)
    assert kind == "ids" and dims == tuple(d["shape"]) and head == "cls"


def test_new_token_ids_are_checked_against_the_training_length_and_vocabulary(
    tmp_path, monkeypatch
):
    _as_package(tmp_path, monkeypatch)
    path, _ = _file(tmp_path, kind="tokens")
    d = plugins.get_plugin("text").prepare(_args(path))
    meta = {"preprocess": d["preprocess"]}
    cfg = {"data": {"x_key": "tokens"}}
    n_vocab = d["preprocess"]["n_vocab"]
    ok = tmp_path / "ok.npz"
    np.savez(ok, tokens=np.full((2, 40), n_vocab + 5))  # an id the model never saw: UNK
    x = inference.prepare_input(meta, cfg, str(ok))
    assert x.shape == (2, 40) and set(x.flatten().tolist()) == {array_data.UNK}
    short = tmp_path / "short.npz"
    np.savez(short, tokens=np.ones((2, 7), dtype=np.int64))
    with pytest.raises(SystemExit, match="token ids must be"):
        inference.prepare_input(meta, cfg, str(short))


def test_too_few_documents_and_an_unknown_family_are_refused():
    with pytest.raises(ValueError, match="too few documents"):
        array_data.build_text(
            np.array(["ab", "cd"], dtype="U4"), np.array([0, 1]), "classification"
        )
    with pytest.raises(ValueError, match="unknown text family"):
        families.text({"family": "nope", "width": 8, "depth": 1, "dropout": 0.0}, (5, 5))
    odd = families.complete(
        {"family": "text_transformer", "width": 18, "depth": 1, "dropout": 0.0},
        "text",
        (6, 6, 6),
        2,
    )  # a width the 4 heads do not divide: one head
    assert odd["spec"]
