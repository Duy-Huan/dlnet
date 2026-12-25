"""v2.17.0 `dlnet pack`: the parts that need no training (names, zip, private text, rules, documents,
the hooks in core.py). The packs of real runs are in tests/test_pack_e2e.py."""

from __future__ import annotations

import json
import os
import stat
import sys
import zipfile
from pathlib import Path

import pytest

from dlnet import core, manifest, pack, pack_private, pack_verify
from dlnet.service import ServiceError

# ------------------------------------------------------------------------------ names and zip


@pytest.mark.parametrize(
    ("rel", "word"),
    [("a/b:c.txt", "character"), ("run/x.", "dot or a space"), ("run/nul.txt", "reserved"),
     ("run/COM1", "reserved"), ("a//b", "empty"), ("a/../b", "empty"), ("run/a|b", "character"),
     ("x/" + "y" * 220, "characters long")],
)  # fmt: skip
def test_names_that_windows_cannot_hold_are_named(rel, word):
    assert word in pack.portable(rel)


def test_ordinary_names_are_portable():
    assert pack.portable("run/top1_mlp/model.py") is None
    assert pack.portable("units/u0001/model.pt") is None


def test_a_folder_with_a_link_or_a_case_clash_or_a_bad_name_is_refused(tmp_path):
    (tmp_path / "ok.txt").write_text("x")
    pack.check_portable(tmp_path)  # fine
    os.symlink(tmp_path / "ok.txt", tmp_path / "link")
    with pytest.raises(ServiceError, match="symbolic link"):
        pack.check_portable(tmp_path)
    (tmp_path / "link").unlink()
    (tmp_path / "a:b").write_text("x")
    with pytest.raises(ServiceError, match="Windows"):
        pack.check_portable(tmp_path)
    (tmp_path / "a:b").unlink()
    (tmp_path / "Data.txt").write_text("1")
    (tmp_path / "data.txt").write_text("2")
    with pytest.raises(ServiceError, match="upper/lower case"):
        pack.check_portable(tmp_path)


def _folder(tmp_path):
    f = tmp_path / "pk"
    (f / "sub").mkdir(parents=True)
    (f / "a.txt").write_text("a")
    (f / "sub" / "run.py").write_text("print(1)")
    return f


def test_the_zip_is_the_same_bytes_every_time_and_has_no_links(tmp_path):
    f = _folder(tmp_path)
    one = pack.make_zip(f, tmp_path / "one.zip").read_bytes()
    two = pack.make_zip(f, tmp_path / "two.zip").read_bytes()
    assert one == two
    with zipfile.ZipFile(tmp_path / "one.zip") as zf:
        assert zf.namelist() == ["pk/a.txt", "pk/sub/run.py"]
        modes = {i.filename: i.external_attr >> 16 for i in zf.infolist()}
    assert not any(stat.S_ISLNK(m) for m in modes.values())
    assert modes["pk/sub/run.py"] & 0o111 and not modes["pk/a.txt"] & 0o111


def test_a_zip_extracts_into_its_one_folder(tmp_path):
    f = _folder(tmp_path)
    pack.make_zip(f, tmp_path / "pk.zip")
    got = pack.safe_extract(tmp_path / "pk.zip", tmp_path / "out")
    assert got == (tmp_path / "out" / "pk").resolve() and (got / "sub" / "run.py").is_file()


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data, attr in members:
            info = zipfile.ZipInfo(name)
            info.external_attr = attr << 16
            zf.writestr(info, data)
    return path


@pytest.mark.parametrize("name", ["../evil.txt", "pk/../../evil.txt", "/abs/evil.txt",
                                  "C:/evil.txt", "\\\\share\\evil.txt"])  # fmt: skip
def test_extraction_refuses_a_name_that_leaves_the_folder(tmp_path, name):
    z = _zip(tmp_path / "bad.zip", [(name, b"x", stat.S_IFREG | 0o644)])
    with pytest.raises(ServiceError, match="leave the folder"):
        pack.safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_extraction_refuses_links_and_more_than_one_top_folder(tmp_path):
    z = _zip(tmp_path / "link.zip", [("pk/l", b"/etc/passwd", stat.S_IFLNK | 0o777)])
    with pytest.raises(ServiceError, match="symbolic link"):
        pack.safe_extract(z, tmp_path / "out")
    z = _zip(tmp_path / "two.zip", [("a/x", b"1", stat.S_IFREG | 0o644),
                                    ("b/y", b"2", stat.S_IFREG | 0o644)])  # fmt: skip
    with pytest.raises(ServiceError, match="one top-level folder"):
        pack.safe_extract(z, tmp_path / "out")


def test_a_target_that_is_missing_is_named(tmp_path):
    with pytest.raises(ServiceError, match="does not exist"):
        pack.verify(tmp_path / "nothing.zip")


# ------------------------------------------------------------------------------ private text


def test_known_values_urls_and_emails_are_taken_out_and_code_is_kept(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    (home / ".dlnet").mkdir(parents=True)
    ws.mkdir()
    state = home / ".dlnet" / "ui.json"
    state.write_text(json.dumps({"mcp": {"token": "tok-9f8e7d6c5b4a"}}))
    (ws / "mlflow.json").write_text(
        json.dumps({"uri": "http://10.1.2.3:5000", "token": "mlf-abcdef"})
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USER", "alexandra")
    monkeypatch.setenv("MY_API_KEY", "key-0123456789")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.lab.example:5000")
    monkeypatch.setenv("EMAIL", "alexandra@lab.example")
    monkeypatch.delenv("DLNET_UI_STATE", raising=False)
    me = pack_private.Private.collect([ws], ws)
    text = "\n".join(
        [
            f"data {ws}/runs/a and {home}/data.csv",
            "user alexandra",
            "tok-9f8e7d6c5b4a",
            "http://10.1.2.3:5000/api mlf-abcdef",
            "key-0123456789",
            "http://mlflow.lab.example:5000/#/experiments/3/runs/ab",
            "mail alexandra@lab.example or other@elsewhere.org",
            "git clone https://user:secret@github.com/x/y.git",
            "win and window stay",
        ]
    )
    out = me.clean(text)
    for gone in (str(ws), str(home), "alexandra", "tok-9f8e7d6c5b4a", "10.1.2.3", "mlf-abcdef",
                 "key-0123456789", "mlflow.lab.example", "other@elsewhere.org", "secret@"):  # fmt: skip
        assert gone not in out, gone
    assert "<folder>" in out and "<home>" in out and "<user>" in out and "<token>" in out
    assert "<mlflow>" in out and "<email>" in out and "win and window stay" in out
    # a Python source keeps what looks like an address: `a@b.mT` is a matrix product
    assert me.clean("y = a@b.mT", ".py") == "y = a@b.mT"
    assert me.clean("x = 1  # alexandra@lab.example", ".py") == "x = 1  # <email>"


def test_a_short_value_is_a_word_only_and_nothing_under_five_letters(monkeypatch):
    me = pack_private.Private()
    me.add("win", "<x>")  # too short: ignored
    me.add("  ", "<x>")
    me.add(None, "<x>")
    assert me.pairs == []
    me.add("alexa", "<user>")
    assert me.clean("alexa wrote alexandra") == "<user> wrote alexandra"


def test_copy_cleans_text_and_leaves_other_files_alone(tmp_path):
    me = pack_private.Private()
    me.add("alexandra", "<user>")
    src = tmp_path / "a.json"
    src.write_text('{"by": "alexandra"}')
    me.copy(src, tmp_path / "out" / "a.json")
    assert (tmp_path / "out" / "a.json").read_text() == '{"by": "<user>"}'
    blob = tmp_path / "w.pt"
    blob.write_bytes(b"\x80alexandra\x00")
    me.copy(blob, tmp_path / "out" / "w.pt")
    assert (tmp_path / "out" / "w.pt").read_bytes() == blob.read_bytes()  # not text: copied as is
    odd = tmp_path / "x.lock"  # a text suffix, but not text
    odd.write_bytes(b"\xff\xfe\x00alexandra")
    me.copy(odd, tmp_path / "out" / "x.lock")
    assert (tmp_path / "out" / "x.lock").read_bytes() == odd.read_bytes()


def test_leaks_finds_a_value_in_text_and_in_binary_files(tmp_path):
    me = pack_private.Private()
    me.add("alexandra", "<user>")
    me.add("win-short", "<user>")
    (tmp_path / "ok.md").write_text("nothing here")
    assert me.leaks(tmp_path) == []
    (tmp_path / "a.md").write_text("by alexandra")
    (tmp_path / "w.pt").write_bytes(b"\x00\x01alexandra\x02")
    (tmp_path / "sub").mkdir()
    (tmp_path / "short.bin").write_bytes(b"\x00win-short\x00")  # long enough to look for
    assert me.leaks(tmp_path) == [
        "a.md (<user>)",
        "short.bin (<user>)",
        "w.pt (<user>)",
    ]  # the kind, not the value


def test_a_value_shorter_than_eight_is_not_looked_for_in_weights(tmp_path):
    me = pack_private.Private()
    me.add("alexa", "<user>")
    (tmp_path / "w.pt").write_bytes(b"\x00alexa\x00")  # five bytes could be anything in a tensor
    (tmp_path / "t.md").write_text("alexa")
    assert me.leaks(tmp_path) == ["t.md (<user>)"]


# ------------------------------------------------------------------------------ the rules


def test_one_standard_deviation_is_the_spread_and_one_value_has_none():
    assert pack_verify.spread_of([1.0]) is None
    assert pack_verify.spread_of([1.0, 3.0]) == pytest.approx(2**0.5)
    assert pack_verify.spread_of([2.0, 2.0, 2.0]) == 0.0


ENV = {"device": "cpu", "threads": 1, "torch": "2.9", "cuda": None, "gpu": None}


def test_exact_needs_the_same_kind_of_machine():
    exact = pack_verify.same_machine
    assert exact(ENV, ENV)
    assert not exact(ENV, {**ENV, "threads": 4})
    assert not exact({**ENV, "threads": 4}, {**ENV, "threads": 4})
    assert not exact(ENV, {**ENV, "torch": "2.10"})
    assert not exact(ENV, {**ENV, "device": "cuda"})
    assert not exact(ENV, {**ENV, "cuda": "12.1"})
    assert not exact(None, ENV) and not exact(ENV, {})
    gpu = {"device": "cuda", "threads": 8, "torch": "2.9", "cuda": "12.1", "gpu": "RTX 3060"}
    assert exact(gpu, gpu)  # one GPU: the thread count does not matter
    assert not exact(gpu, {**gpu, "gpu": "RTX 4090"})
    assert not exact({**gpu, "gpu": None}, {**gpu, "gpu": None})
    # training does not repeat bit for bit on a GPU, on one CPU thread it does
    assert not exact(gpu, gpu, training=True) and exact(ENV, ENV, training=True)


def test_judge_is_bit_for_bit_or_within_the_allowed_difference():
    assert pack_verify.judge([("a", 0.5, 0.5, None)])[0] == "pass"
    st, text = pack_verify.judge([("a", 0.5, 0.5000001, None)])
    assert st == "fail" and "stored 0.5, now 0.5000001" in text and "allowed" not in text
    assert pack_verify.judge([("a", 0.5, 0.52, 0.03)]) == ("pass", "1 number(s)")
    st, text = pack_verify.judge([("a", 0.5, 0.54, 0.03), ("b", 1.0, 1.0, None)])
    assert st == "fail" and "allowed +-0.03" in text and "b:" not in text


def test_what_rounding_on_another_machine_may_change():
    """`close`: the same weights on another kind of machine. Measured on Indian Pines (3806 test, 148
    validation pixels), CUDA with bfloat16 against a CPU: test accuracy up to 0.0021, validation
    accuracy up to 0.0068 (one pixel), kappa up to 0.0075."""
    allowed = pack_verify.rounding
    stored = {"test.accuracy": 0.45, "test.score": 0.45, "test.kappa": 0.35, "val.accuracy": 0.23,
              "test.balanced_accuracy": 0.32}  # fmt: skip
    rows = {"val": 148, "test": 3806}
    assert allowed("test.accuracy", stored, rows) == allowed("test.score", stored, rows) == 0.005
    assert allowed("val.accuracy", stored, rows) == pytest.approx(2 / 148, rel=1e-2)
    assert allowed("val.accuracy", stored, rows) > 36 / 148 - 34 / 148  # never less than two rows
    assert allowed("test.kappa", stored, rows) == 0.02  # an average over classes moves more
    assert allowed("test.balanced_accuracy", stored, None) == 0.02  # the split is not stored
    # a segmentation: a row is an image with many labels, so one row says nothing about the share
    seg = {"val.accuracy": 0.9, "val.miou": 0.8, "val.score": 0.8}
    assert allowed("val.accuracy", seg, {"val": 10}) == 0.005
    assert allowed("val.score", seg, {"val": 10}) == 0.02
    # the score is judged as the number it repeats
    assert allowed("score", {"score": 0.3, "accuracy": 0.4, "balanced_accuracy": 0.3}, None) == 0.02
    # a number with a unit: 1 % of itself, so an error of 0.001 is not judged with 0.005
    size = {"test.rmse": 0.001, "test.score": -0.001, "test.r2": 0.9}
    assert allowed("test.rmse", size, None) == allowed("test.score", size, None) == 0.00001
    assert allowed("test.r2", size, None) == 0.005
    assert allowed("metrics.test_acc", {"metrics.test_acc": 0.9}, None) == 0.005


def _unit(seed, stored, group="g", env=ENV):
    return {"group": group, "label": f"{group} seed {seed}", "stored": stored, "env": env}


def _got(env=ENV, **kw):
    return {**kw, "env": env}


OTHER = {**ENV, "torch": "2.10"}


def test_two_seeds_that_agree_by_chance_do_not_fail_the_third_one():
    """The first real pack: seeds 1 and 2 had almost the same balanced accuracy, so the old rule (the
    standard deviation of the other seeds) allowed 0.0003 and called one changed pixel a failure."""
    units = [
        _unit(i, {"test": {"balanced_accuracy": v}})
        for i, v in enumerate((0.324357, 0.32361, 0.32319))
    ]
    got = [_got(OTHER, test={"balanced_accuracy": v}) for v in (0.323937, 0.324, 0.32329)]
    lines = pack_verify.compare_units(units, got, "re-evaluate", None)
    assert [(c["status"], c["rule"]) for c in lines] == [("pass", "close")] * 3


def test_the_same_weights_must_give_the_same_score_however_far_the_seeds_are_apart():
    """The other side of the old rule: seeds 0.2 apart let a score forged by 0.09 pass."""
    units = [_unit(i, {"test": {"accuracy": v}}) for i, v in enumerate((0.3, 0.5, 0.7))]
    got = [_got(OTHER, test={"accuracy": v}) for v in (0.3, 0.41, 0.7)]
    lines = pack_verify.compare_units(units, got, "re-evaluate", None)
    assert [c["status"] for c in lines] == ["pass", "fail", "pass"]
    assert "test.accuracy: stored 0.5, now 0.41, allowed +-0.005" in lines[1]["detail"]
    one = pack_verify.compare_units(units[:1], got[:1], "re-evaluate", None)
    assert one[0]["status"] == "pass"  # one seed is enough here: the rule needs no spread


def test_the_t_distribution_is_the_one_of_scipy():
    stats = pytest.importorskip("scipy.stats")
    for t, dof in ((0.0, 4), (0.5, 2), (2.776, 4), (4.604, 4), (12.0, 8), (3.0, 1), (40.0, 18)):
        want = 2 * stats.t.sf(t, dof)
        assert pack_verify.t_two_sided(t, dof) == pytest.approx(want, rel=1e-6), (t, dof)


def test_training_again_on_another_machine_is_judged_by_the_mean_over_the_seeds():
    """Two trainings on different machines are two draws: seed by seed they differ by more than one
    standard deviation about every second time, so only the mean over the seeds is judged."""
    a, b = (0.44, 0.47, 0.50), (0.49, 0.45, 0.46)
    units = [_unit(i, {"test": {"score": v}, "val": {"score": 0.5}}) for i, v in enumerate(a)]
    got = [_got(OTHER, test={"score": v}, val={"score": 0.5}) for v in b]
    [line] = pack_verify.compare_units(units, got, "retrain", None)
    assert line["status"] == "pass" and line["rule"] == "mean" and line["subject"] == "g, 3 seeds"
    assert "test.score mean 0.4700 stored, 0.4667 now (p = 0.8" in line["detail"]
    worse = [_got(OTHER, test={"score": v - 0.3}, val={"score": 0.5}) for v in b]
    [line] = pack_verify.compare_units(units, worse, "retrain", None)
    assert line["status"] == "fail" and "test.score" in line["detail"]
    assert "val.score" not in line["detail"]


def test_a_mean_without_any_spread_is_still_judged():
    units = [_unit(i, {"test": {"accuracy": 1.0}}) for i in range(3)]
    near = [_got(OTHER, test={"accuracy": 0.9999}) for _ in units]  # less than rounding
    far = [_got(OTHER, test={"accuracy": 0.9}) for _ in units]
    assert pack_verify.compare_units(units, near, "retrain", None)[0]["status"] == "pass"
    [line] = pack_verify.compare_units(units, far, "retrain", None)
    assert line["status"] == "fail" and "p = 0" in line["detail"]


def test_training_again_on_the_same_gpu_is_not_asked_to_be_bit_for_bit():
    """`scripts/verify_gpu_repeat.py`: 57 of 337 (block, kind) pairs of the library, a plain 1-d
    convolution among them, end with other weights when they are trained twice with one seed on one
    RTX 3060. Scoring stored weights was the same bit for bit for all of them."""
    gpu = {"device": "cuda", "threads": 8, "torch": "2.9", "cuda": "12.1", "gpu": "RTX 3060"}
    units = [_unit(i, {"test": {"accuracy": v}}, env=gpu) for i, v in enumerate((0.44, 0.47, 0.5))]
    got = [_got(gpu, test={"accuracy": v}) for v in (0.44, 0.48, 0.47)]
    [line] = pack_verify.compare_units(units, got, "retrain", None)
    assert (line["status"], line["rule"]) == ("pass", "mean")
    lines = pack_verify.compare_units(units, got, "re-evaluate", None)
    assert [(c["status"], c["rule"]) for c in lines] == [
        ("pass", "exact"), ("fail", "exact"), ("fail", "exact")]  # fmt: skip
    # when it does repeat, the report says so, and one seed is enough
    for n in (1, 3):
        same = [_got(gpu, test=u["stored"]["test"]) for u in units[:n]]
        [line] = pack_verify.compare_units(units[:n], same, "retrain", None)
        assert line["status"] == "pass" and "every seed equal bit for bit" in line["detail"]


def test_a_number_that_a_training_did_not_report_is_a_failure():
    """`min(1.0, nan)` is 1.0, so a missing number had p = 1 and passed."""
    nan = float("nan")
    runs = [({"val": 0.5, "test": 0.4}, {"val": 0.5, "test": nan}),
            ({"val": 0.6, "test": 0.5}, {"val": 0.6, "test": 0.5})]  # fmt: skip
    status, text = pack_verify.judge_means(runs, 2)
    assert status == "fail" and text == "test: not reported for every seed"
    assert pack_verify.judge_means(runs[:1], 2) == ("fail", "test: not reported for every seed")


def test_one_seed_trained_on_another_machine_cannot_be_judged():
    [line] = pack_verify.compare_units(
        [_unit(0, {"test": {"score": 0.5}})], [_got(OTHER, test={"score": 0.1})], "retrain", None
    )
    assert line["status"] == "unchecked" and "one seed" in line["detail"]


def test_exact_runs_and_broken_runs_keep_their_own_line():
    s = {"test": {"score": 0.5}}
    units = [_unit(0, s), _unit(1, s), _unit(2, s), _unit(3, s), _unit(0, s, "h")]
    got = [_got(test={"score": 0.5}), {"error": "train.py exited 1: boom"},
           _got(OTHER, val={"score": 1}), _got(OTHER, test={"score": 0.52}),
           _got(test={"score": 0.51})]  # fmt: skip
    lines = pack_verify.compare_units(units, got, "retrain", None)
    said = {c["subject"]: (c["status"], c["rule"]) for c in lines}
    assert said == {"g seed 0": ("pass", "exact"), "g seed 1": ("fail", ""),
                    "g seed 2": ("fail", ""), "g, 1 seed": ("unchecked", "mean"),
                    "h seed 0": ("fail", "exact")}  # fmt: skip
    assert "did not report test.score" in next(
        c["detail"] for c in lines if c["subject"] == "g seed 2"
    )
    assert all(c["check"] == "retrain" for c in lines)


def _replay(names, runs, env=ENV):
    rows = [{"name": n, "val_mean": sum(r) / len(r), "test": {"score": r[0]},
             "runs": {"val": list(r), "test": list(r)}} for n, r in zip(names, runs, strict=True)]  # fmt: skip
    return {"top_k": rows, "budget": {"env": env}}


def test_a_design_run_again_on_another_machine(tmp_path):
    first = _replay(("top1_a", "top2_b"), ((0.80, 0.84, 0.82), (0.7,)))
    rep = {"env": ENV, "stored": [{"name": r["name"], "numbers": pack_verify.candidate_numbers(r)}
                                  for r in first["top_k"]]}  # fmt: skip
    lines = pack_verify.compare_replay(rep, first)
    assert [(c["status"], c["rule"]) for c in lines] == [("pass", "exact")] * 2
    again = _replay(("top1_a", "top2_b"), ((0.81, 0.83, 0.84), (0.9,)), OTHER)
    lines = pack_verify.compare_replay(rep, again)
    assert [(c["status"], c["rule"]) for c in lines] == [("pass", "mean"), ("unchecked", "mean")]
    far = _replay(("top1_a", "top2_b"), ((0.31, 0.33, 0.34), (0.9,)), OTHER)
    assert pack_verify.compare_replay(rep, far)[0]["status"] == "fail"
    # another Top-K: a failure on the same kind of machine, and nothing to judge on another one
    other = _replay(("top2_b", "top1_a"), ((0.7,), (0.8, 0.84, 0.82)))
    [line] = pack_verify.compare_replay(rep, other)
    assert line["status"] == "fail" and "the Top-K is" in line["detail"]
    other["budget"]["env"] = OTHER
    [line] = pack_verify.compare_replay(rep, other)
    assert line["status"] == "unchecked" and "another kind of machine" in line["detail"]
    # a design made again with fewer seeds
    short = _replay(("top1_a", "top2_b"), ((0.80, 0.84), (0.7,)), OTHER)
    line = pack_verify.compare_replay(rep, short)[0]
    assert line["status"] == "fail" and "not reported for every seed" in line["detail"]


def test_flatten_keeps_finite_numbers_by_dotted_name():
    got = pack_verify.flatten({"val": {"score": 0.5, "n": 3, "bad": float("nan"), "flag": True,
                                       "name": "x"}, "t": 1.5})  # fmt: skip
    assert got == {"val.score": 0.5, "val.n": 3.0, "t": 1.5}


def test_the_text_says_how_long_retraining_takes():
    pk = {"units": [{"weights": "w", "seconds": 30}, {"weights": None, "seconds": 120}],
          "replay": {"seconds": 3600}, "project": None}  # fmt: skip
    assert "1 stored model" in pack_verify.plan_text(pk, False)
    assert "about 1.0 h" in pack_verify.plan_text(
        pk, False
    ) or "about 62 min" in pack_verify.plan_text(pk, False)
    assert "--quick: retraining is not run" in pack_verify.plan_text(pk, True)
    assert pack_verify.seconds_text(45) == "45 s" and pack_verify.seconds_text(600) == "10 min"
    assert pack_verify.seconds_text(7200) == "2.0 h"
    pj = {"units": [], "replay": None, "project": {"seeds": [{"seconds": 5}, {"seconds": 7}]}}
    assert "stored model(s)" in pack_verify.plan_text(
        pj, False
    ) and "12 s" in pack_verify.plan_text(pj, False)


def test_the_report_has_a_verdict_and_an_exit_code():
    c = pack_verify._check
    ok = pack_verify._report("p", "study", [c("hashes", "3 files", "pass", "fine"),
                                            c("retrain", "-", "n/a", "--quick")])  # fmt: skip
    assert ok["ok"] and pack_verify.exit_code(ok) == 0
    assert pack_verify.format_report(ok).splitlines()[-1].startswith("OK: 1 pass, 1 n/a")
    bad = pack_verify._report("p", "study", [c("hashes", "a.txt", "fail", "was modified")])
    assert not bad["ok"] and pack_verify.exit_code(bad) == 1
    assert pack_verify.format_report(bad).splitlines()[-1].startswith("FAILED")
    inc = pack_verify._report("p", "study", [c("data", "d.csv", "skip", "not given"),
                                             c("a", "b", "unchecked", "one seed", "mean")])  # fmt: skip
    assert pack_verify.exit_code(inc) == 3
    text = pack_verify.format_report(inc)
    assert "INCOMPLETE" in text and "????" in text and "[mean]" in text


def test_a_folder_that_is_not_a_pack_is_named(tmp_path):
    with pytest.raises(pack_verify.PackError, match="no readable pack.json"):
        pack_verify.read_pack(tmp_path)
    (tmp_path / "pack.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(pack_verify.PackError, match="not understood"):
        pack_verify.read_pack(tmp_path)


def test_reproduce_py_main_reports_a_folder_that_is_not_a_pack(tmp_path, capsys):
    assert pack_verify.main([str(tmp_path)]) == 2
    assert "is not a pack: it has no MANIFEST.sha256.json" in capsys.readouterr().err
    manifest.seal_tree(tmp_path)  # sealed, but no pack.json
    assert pack_verify.main([str(tmp_path)]) == 2
    assert "no readable pack.json" in capsys.readouterr().err


def test_the_copy_inside_a_pack_needs_nothing_of_dlnet(tmp_path):
    """tools/pack_verify.py runs with Python alone: it imports the standard library and the copy of
    manifest.py that sits next to it, loaded here the way `reproduce.py` does it."""
    import ast
    import importlib.util
    import sys

    imported = set()
    tree = ast.parse(Path(pack_verify.__file__).read_text())
    inside = {  # a lazy import in a function (the table of a benchmark needs DLNet) is not a need
        id(n) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for n in ast.walk(f)
    }
    for node in ast.walk(tree):
        if id(node) in inside:
            continue
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            imported.add((node.module or "").split(".")[0])
    assert "dlnet" not in imported  # the text "import dlnet" in the replay check is a probe
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in pack.TOOLS:
        (tools / name).write_text((Path(pack.__file__).parent / name).read_text())
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(
            "standalone_pack_verify", tools / "pack_verify.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.manifest.__file__ == str(tools / "manifest.py")  # the copy next to it
        assert mod.same_machine(ENV, ENV)
    finally:
        sys.path.remove(str(tools))
        sys.modules.pop("manifest", None)


# ------------------------------------------------------------------------------ the manifest


def test_the_manifest_of_a_tree_names_every_change(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub" / "b.txt").write_text("b")
    assert set(manifest.seal_tree(tmp_path)) == {"a.txt", "sub/b.txt"}  # not the manifest itself
    assert manifest.tree_problems(tmp_path) == []
    (tmp_path / "a.txt").write_text("changed")
    (tmp_path / "sub" / "b.txt").unlink()
    (tmp_path / "c.txt").write_text("new")
    assert sorted(manifest.tree_problems(tmp_path)) == ["a.txt was modified", "c.txt was added",
                                                         "sub/b.txt is missing"]  # fmt: skip
    (tmp_path / manifest.NAME).write_text("not json")
    assert manifest.tree_problems(tmp_path) == [f"{manifest.NAME} is missing or unreadable"]


# ------------------------------------------------------------------------------ licences, BibTeX


def test_licences_are_classified_and_said_at_the_top():
    assert pack.licence_class("NVIDIA Source Code License-NC (non-commercial)") == "non-commercial"
    assert pack.licence_class("none (no licence file in the repository)") == "missing"
    assert pack.licence_class("not recorded yet") == "missing"
    assert pack.licence_class(None) == "missing"
    assert pack.licence_class("Apache-2.0") == "ok"
    rows = [{"op": "a", "licence_class": "ok"}, {"op": "b", "licence_class": "non-commercial"},
            {"op": "c", "licence_class": "missing"}]  # fmt: skip
    notice = pack.licence_notice(rows)
    assert notice.startswith("LICENCE NOTICE: ") and "NON-COMMERCIAL" in notice and "b." in notice
    assert "NO upstream licence" in notice and "c." in notice and "a" not in notice.split(":")[-1]
    assert pack.licence_notice(rows[:1]) == ""
    md = pack.modules_md(
        [{"op": "x", "source": "a/b", "licence": None, "cross_check": "cross-checked"}], notice
    )
    assert md.splitlines()[2].startswith("**LICENCE NOTICE") and "| `x` | a/b | unknown |" in md
    assert "(none: the networks use no zoo module)" in pack.modules_md([], "")


def test_bibtex_has_dlnet_and_one_entry_per_source():
    rows = [{"op": "se", "source": "pytorch/vision SqueezeExcitation"},
            {"op": "bottleneck", "source": "pytorch/vision Bottleneck"},
            {"op": "patchtst", "source": "arXiv:2211.14730 PatchTST"},
            {"op": "own", "source": "DLNet {original}"}, {"op": "none", "source": ""}]  # fmt: skip
    bib = pack.bibtex(rows)
    assert bib.startswith("@software{dlnet,") and "version = {" in bib
    assert "https://github.com/pytorch/vision" in bib and "https://arxiv.org/abs/2211.14730" in bib
    assert bib.count("@misc{") == 3  # the two pytorch/vision ops share one entry; no source, none
    assert "`se`, `bottleneck`" in bib
    assert "DLNet (original)" in bib  # braces would break BibTeX
    assert bib.count("{") == bib.count("}")


# ------------------------------------------------------------------------------ targets


def test_a_target_is_a_run_a_study_or_an_experiment(tmp_path):
    run = tmp_path / "runs" / "a"
    run.mkdir(parents=True)
    (run / "leaderboard.json").write_text("{}")
    st = tmp_path / "studies" / "ab-x"
    st.mkdir(parents=True)
    (st / "state.json").write_text("{}")
    (st / "study.json").write_text("{}")
    assert pack.resolve("runs/a", tmp_path, tmp_path) == ("run", run.resolve())
    assert pack.resolve(str(run), tmp_path, tmp_path) == ("run", run.resolve())
    assert pack.resolve("ab-x", tmp_path, tmp_path) == ("study", st.resolve())
    assert pack.resolve("studies/ab-x", tmp_path, tmp_path) == ("study", st.resolve())
    assert pack.resolve("E012", tmp_path, tmp_path) == ("experiment", "E012")
    with pytest.raises(ServiceError, match="not a run folder"):
        pack.resolve("nothing", tmp_path, tmp_path)


def test_the_output_folder_must_be_new_or_empty(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("1")
    with pytest.raises(ServiceError, match="not empty"):
        pack.build("E001", out, workspace=tmp_path)
    (tmp_path / "file").write_text("1")
    with pytest.raises(ServiceError, match="not empty"):
        pack.build("E001", tmp_path / "file", workspace=tmp_path)


# ------------------------------------------------------------------------------ data files


def test_data_files_are_described_by_hash_shape_and_how_to_load(tmp_path):
    import numpy as np
    from scipy.io import savemat

    (tmp_path / "t.csv").write_text("a,b,y\n1,2,0\n3,4,1\n\n")
    (tmp_path / "t.tsv").write_text("a\ty\n1\t0\n")
    np.savez(tmp_path / "t.npz", X=np.zeros((4, 3), "float32"), y=np.arange(4))
    np.save(tmp_path / "t.npy", np.zeros((2, 5)))
    savemat(tmp_path / "t.mat", {"cube": np.zeros((3, 4, 5))})
    (tmp_path / "t.bin").write_bytes(b"xyz")
    (tmp_path / "bad.npz").write_bytes(b"not an archive")
    csv = pack.describe(tmp_path / "t.csv")
    assert csv["shape"] == {"rows": 2, "columns": ["a", "b", "y"]} and "read_csv" in csv["load"]
    assert len(csv["sha256"]) == 64 and csv["bytes"] == 19
    assert pack.describe(tmp_path / "t.tsv")["shape"]["columns"] == ["a", "y"]
    assert pack.describe(tmp_path / "t.npz")["shape"] == {
        "X": [[4, 3], "float32"],
        "y": [[4], "int64"],
    }
    assert pack.describe(tmp_path / "t.npy")["shape"] == {"array": [[2, 5], "float64"]}
    assert pack.describe(tmp_path / "t.mat")["shape"]["cube"][0] == [3, 4, 5]
    assert "shape" not in pack.describe(tmp_path / "t.bin")  # hashed, nothing more to say
    assert "shape_error" in pack.describe(tmp_path / "bad.npz")


def test_a_data_file_is_found_by_name_and_a_missing_one_is_named(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "cube.mat").write_text("1")
    (tmp_path / "other.csv").write_text("1")
    got = pack.find_files({"data": "cube.mat"}, [], [tmp_path / "nowhere", tmp_path / "a"])
    assert got == {"data": (tmp_path / "a" / "cube.mat").resolve()}
    given = pack.find_files(
        {"data": "cube.mat"}, [tmp_path / "other.csv"], []
    )  # one wanted, one given
    assert given == {"data": (tmp_path / "other.csv").resolve()}
    in_dir = pack.find_files({"data": "cube.mat"}, [tmp_path / "a"], [])
    assert in_dir["data"].name == "cube.mat"
    with pytest.raises(ServiceError, match="cube.mat .*not found") as exc:
        pack.find_files({"data": "cube.mat", "gt": "gt.mat"}, [tmp_path / "other.csv"], [])
    assert exc.value.error_id == "E-DATA-MISSING"


def test_data_goes_into_the_pack_only_on_request(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text("a,y\n1,0\n")
    out = tmp_path / "pk"
    (row,) = pack.data_entries({"data": src}, out, False)
    assert row["included"] is None and row["key"] == "data" and not (out / "data").exists()
    (row,) = pack.data_entries({"data": src}, out, True)
    assert row["included"] == "data/d.csv" and (out / "data" / "d.csv").read_text() == "a,y\n1,0\n"


def test_reviewers_data_is_matched_by_name_folder_or_hash(tmp_path):
    csv = tmp_path / "mine" / "renamed.csv"
    csv.parent.mkdir()
    csv.write_text("a,y\n1,0\n")
    entry = {"name": "d.csv", "key": "data", "role": "data", "sha256": pack_verify._sha256(csv)}
    pk = {"data": [entry]}
    found, checks = pack_verify.find_data(pk, tmp_path, [csv])  # renamed file: found by its hash
    assert found == {"data": csv} and checks[0]["status"] == "pass"
    (csv.parent / "d.csv").write_text("a,y\n1,0\n")
    found, checks = pack_verify.find_data(pk, tmp_path, [csv.parent])
    assert found["data"].name == "d.csv" and checks[0]["status"] == "pass"
    (csv.parent / "d.csv").write_text("a,y\n9,9\n")  # same name, different bytes
    found, checks = pack_verify.find_data(pk, tmp_path, [csv.parent / "d.csv"])
    assert (
        found == {} and checks[0]["status"] == "fail" and "not the same data" in checks[0]["detail"]
    )
    found, checks = pack_verify.find_data(pk, tmp_path, [])
    assert found == {} and checks[0]["status"] == "skip" and "--data" in checks[0]["detail"]
    inc = {**entry, "included": "data/d.csv"}
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "d.csv").write_text("a,y\n1,0\n")
    found, checks = pack_verify.find_data({"data": [inc]}, tmp_path, [])
    assert checks[0]["status"] == "pass"


# ------------------------------------------------------------------------------ hooks in core.py


def test_the_pack_hooks_of_core_are_off_unless_named(monkeypatch):
    monkeypatch.delenv("DLNET_PACK", raising=False)
    assert core.pack_mode() == ("", "")
    monkeypatch.setenv("DLNET_PACK", "splits:/tmp/x.json")
    assert core.pack_mode() == ("splits", "/tmp/x.json")
    monkeypatch.setenv("DLNET_PACK", "eval:/tmp/m.pt")
    assert core.pack_mode() == ("eval", "/tmp/m.pt")
    for junk in ("splits", "splits:", "other:x", "eval"):
        monkeypatch.setenv("DLNET_PACK", junk)
        assert core.pack_mode() == ("", "")


def test_the_split_of_a_dataset_is_written_as_plain_numbers(tmp_path):
    import numpy as np

    x = np.random.default_rng(0).normal(size=(60, 3)).astype("float32")
    y = (x[:, 0] > 0).astype(int)
    data = core.prepare(x, y, "classification", seed=3)
    assert data["split"]["unit"] == "row" and len(data["split"]["train"]) > 30
    core.dump_split(data, tmp_path / "s.json")
    doc = json.loads((tmp_path / "s.json").read_text())
    assert doc["unit"] == "row" and doc["train"] == [int(i) for i in data["split"]["train"]]
    assert sorted(doc["train"] + doc["val"] + doc["test"]) == list(range(60))
    core.dump_split({}, tmp_path / "none.json")  # a data kind that keeps no row numbers
    assert json.loads((tmp_path / "none.json").read_text()) == {"unit": None}


def test_train_full_scores_stored_weights_without_training(tmp_path, monkeypatch):
    import numpy as np
    import torch

    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3)).astype("float32")
    y = (x[:, 0] > 0).astype(int)
    data = core.prepare(x, y, "classification", seed=0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    tr, _ = core.train_full(model, data, 0.01, 0.0, 16, 3, seed=0, device="cpu", amp="off")
    want = tr.evaluate("te")
    torch.save(model.state_dict(), tmp_path / "m.pt")
    fresh = torch.nn.Sequential(torch.nn.Linear(3, 2))  # other weights: the stored ones must win
    monkeypatch.setenv("DLNET_PACK", f"eval:{tmp_path / 'm.pt'}")
    tr2, best = core.train_full(fresh, data, 0.01, 0.0, 16, 3, seed=0, device="cpu", amp="off")
    assert best is None and tr2.evaluate("te") == want and tr2.history == []
    monkeypatch.setenv("DLNET_PACK", f"splits:{tmp_path / 'sp.json'}")
    with pytest.raises(SystemExit) as stop:
        core.train_full(fresh, data, 0.01, 0.0, 16, 3, seed=0, device="cpu", amp="off")
    assert stop.value.code == 0 and (tmp_path / "sp.json").is_file()


def test_the_installed_program_runs_scripts_with_run_script_and_is_itself_dlnet(monkeypatch):
    """The frozen program's sys.executable is `dlnet`: it has no separate python (BUG-025)."""
    exe = sys.executable
    assert pack_verify.python_cmd() == [exe]
    assert pack_verify.dlnet_cmd() == [exe, "-m", "dlnet"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert pack_verify.python_cmd() == [exe, "run-script"]
    assert pack_verify.dlnet_cmd() == [exe]
    assert pack_verify._no_dlnet() is False


def test_found_in_names_the_kind_of_private_text_without_changing_it():
    me = pack_private.Private()
    me.add("alexandra", "<user>")
    me.public = ["https://github.com/alexandra/DLNet"]
    assert me.found_in("by alexandra, write to a@b.example, alexandra again") == [
        "<user>",
        "<email>",
    ]
    assert me.found_in("https://github.com/alexandra/DLNet only") == []


def test_a_git_config_line_without_a_value_is_skipped(monkeypatch):
    class Done:
        stdout = "user.name \nuser.email me@lab.example\n"

    monkeypatch.setattr(pack_private.subprocess, "run", lambda *a, **k: Done())
    assert pack_private._git_identity() == [("me@lab.example", "<email>")]


# ---- the table of a benchmark: numbers within a tolerance, words exactly, text only for one version

STORED = {
    "analysis": {
        "rows": [
            {"name": "b1", "verdict": "worse", "words": "yours is worse than b1", "p_adj": 0.0123456789,
             "delta": -0.5},
            {"name": "b2", "verdict": "better", "words": "yours is better than b2", "p_adj": None,
             "delta": 0.25},
        ],
        "headline": ["a sentence of 1.0"],
    },
    "lr_note": "the same search for every network",
}  # fmt: skip


def _again(**change):
    import copy

    doc = copy.deepcopy(STORED)
    for path, value in change.items():
        rows = doc["analysis"]["rows"]
        row, field = path.split("__")
        rows[int(row[1:])][field] = value
    return doc


def test_a_table_number_is_compared_within_a_relative_tolerance_and_named_when_it_is_not():
    same = pack_verify.compare_tables(STORED, _again(r0__p_adj=0.0123456789 * (1 + 1e-13)), True)
    assert same == []  # a scipy or numpy that differs in the 13th digit
    bad = pack_verify.compare_tables(STORED, _again(r1__delta=0.2501), True)
    assert len(bad) == 1 and "b2" in bad[0] and "delta" in bad[0] and "1e-09" in bad[0]
    assert pack_verify.compare_tables(
        STORED, _again(r0__p_adj=None), False
    )  # a number that went away


def test_the_words_of_a_verdict_and_the_network_meant_are_exact_for_every_version():
    for other in (False, True):
        for field, value in (
            ("verdict", "better"),
            ("words", "yours is better than b1"),
            ("name", "b9"),
        ):
            bad = pack_verify.compare_tables(STORED, _again(**{f"r0__{field}": value}), other)
            assert bad and "b1" in bad[0] and field in bad[0], (field, other)
    only = pack_verify.compare_tables(
        STORED, _again(r0__words="yours is worse than b1 by far"), False
    )
    assert "only the words differ" in only[-1] or "words" in only[0]


def test_a_changed_sentence_of_the_report_is_a_failure_only_for_the_version_that_wrote_it():
    again = _again()
    again["analysis"]["headline"] = ["a sentence of 2.0"]
    again["lr_note"] = "a new sentence"
    assert pack_verify.compare_tables(STORED, again, False) == []  # another DLNet: not compared
    same = pack_verify.compare_tables(STORED, again, True)
    assert any("headline" in p for p in same) and any("lr_note" in p for p in same)


def test_a_field_one_side_lacks_matters_only_for_the_same_version():
    again = _again()
    again["analysis"]["rows"][0]["new_field"] = 1.0
    del again["analysis"]["rows"][1]["delta"]
    assert pack_verify.compare_tables(STORED, again, False) == []
    assert len(pack_verify.compare_tables(STORED, again, True)) == 2
