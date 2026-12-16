"""The dataset-to-method advisor (dlnet/explore.py, upgrade/v2.7.0.md, first slice).

Deterministic rules over the profile and its ProblemSpec block, the module catalog's metadata and
the meta-recommender's vote; no network, no agent. The hypotheses are data: family names of the
plugin, catalog module names, the profile field each reason cites, and a falsifier.
"""

from __future__ import annotations

import json

import pytest

from dlnet import cli, explore, meta, plugins
from dlnet.cli_util import CliError
from dlnet.zoo import catalog


def prof(modality="tabular", n_train=300, shape=(20,), noise=0.03, intrinsic=15.0, n_features=20):
    return {
        "n_train": n_train,
        "n_features": n_features,
        "intrinsic_dim": intrinsic,
        "n_classes": 2,
        "primary_metric": "accuracy",
        "problem_spec": {
            "independent_unit": "row",
            "size": {"n_train": n_train, "n_val": 100, "n_test": 100},
            "structure": {"modality": modality, "shape": list(shape)},
            "noise_estimate": {"val_sampling_noise": noise, "n_val": 100},
        },
    }


def names(hyps):
    return [h["family"] for h in hyps]


def test_the_advice_is_deterministic_plain_data_without_raw_values():
    a = explore.advise("tabular", prof())
    b = explore.advise("tabular", prof())
    assert a == b and json.loads(json.dumps(a)) == a
    assert {"hypotheses", "sources", "plugin"} <= set(a)


def test_small_data_favours_compact_families_and_cites_the_field():
    every = len(explore.families_of("tabular"))
    small = explore.advise("tabular", prof(n_train=300), top=every)["hypotheses"]
    large = explore.advise("tabular", prof(n_train=200_000), top=every)["hypotheses"]
    assert names(small).index("mlp") < names(small).index("ft_transformer")
    assert names(large).index("ft_transformer") < names(large).index("mlp")
    why = [r for r in small[0]["reasons"]]
    assert any(r["field"] == "problem_spec.size.n_train" and r["value"] == 300 for r in why)


def test_a_low_intrinsic_dimension_points_to_the_low_rank_families():
    low = explore.advise("tabular", prof(n_train=5000, intrinsic=2.0, n_features=40))["hypotheses"]
    high = explore.advise("tabular", prof(n_train=5000, intrinsic=38.0, n_features=40))[
        "hypotheses"
    ]
    assert names(low).index("lowrank_mlp") < names(high).index("lowrank_mlp")
    assert any(
        r["field"] == "intrinsic_dim"
        for h in low
        if h["family"] == "lowrank_mlp"
        for r in h["reasons"]
    )


@pytest.mark.parametrize("name", sorted(plugins._registry()))
def test_every_hypothesis_is_a_family_of_the_plugin_and_passes_the_check(name):
    out = explore.advise(name, prof(modality=name, n_train=1000, shape=(8, 8, 3)))
    assert out["hypotheses"], name
    assert set(names(out["hypotheses"])) <= set(explore.families_of(name))
    assert explore.check(out) == []


def test_one_slot_is_reserved_for_a_family_the_rules_did_not_favour():
    hyps = explore.advise("tabular", prof(), top=3)["hypotheses"]
    reserved = [h for h in hyps if h["reserved"]]
    assert len(hyps) == 4 and len(reserved) == 1 and hyps[-1]["reserved"]
    favoured = hyps[:-1]
    assert reserved[0]["family"] not in names(favoured)
    assert "not favoured" in reserved[0]["reasons"][0]["effect"]


def test_every_hypothesis_has_a_falsifier_with_the_validation_noise():
    for h in explore.advise("tabular", prof(noise=0.045))["hypotheses"]:
        assert "0.045" in h["falsifier"] and "reference" in h["falsifier"]


def test_catalog_modules_exist_and_serve_the_plugin_domain():
    out = explore.advise("tabular", prof(n_train=5000, intrinsic=2.0, n_features=40))
    mods = {m for h in out["hypotheses"] for m in h["modules"]}
    assert mods
    for m in mods:
        assert m in catalog.OPS and "tabular" in catalog.entry(m)["domains"]


def test_check_rejects_unknown_names():
    out = explore.advise("tabular", prof())
    out["hypotheses"][0]["family"] = "not_a_family"
    out["hypotheses"][1]["modules"] = ["not_an_op"]
    problems = explore.check(out)
    assert any("not_a_family" in p for p in problems) and any("not_an_op" in p for p in problems)


def _records(winner="resmlp", n=4):
    return [
        {"plugin": "tabular", "name": f"d{i}", "features": [2.5 + 0.1 * i, 1.3, 5.0, 2.0],
         "family_scores": {winner: 0.9, "mlp": 0.8, "ft_transformer": 0.5, "lowrank_mlp": 0.6}}
        for i in range(n)
    ]  # fmt: skip


def test_the_meta_vote_is_blended_in_and_named_as_a_source():
    p = prof(n_train=300)
    rules = explore.advise("tabular", p)
    mixed = explore.advise("tabular", p, records=_records())
    assert rules["sources"] == ["rules"] and mixed["sources"] == ["rules", "meta"]
    assert names(mixed["hypotheses"]).index("resmlp") <= names(rules["hypotheses"]).index("resmlp")
    top = mixed["hypotheses"][0]
    assert top["meta_rank"] is not None


def test_too_few_records_leave_the_rules_alone():
    out = explore.advise("tabular", prof(), records=_records(n=meta.MIN_RECORDS - 1))
    assert out["sources"] == ["rules"]


def test_the_advise_command_reads_a_run_folder(tmp_path, capsys):
    (tmp_path / "profile.json").write_text(json.dumps({**prof(), "plugin": "tabular"}))
    assert cli.main(["advise", str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plugin"] == "tabular" and out["hypotheses"]
    assert cli.main(["advise", str(tmp_path)]) == 0
    assert "mlp" in capsys.readouterr().out


def test_the_advise_command_uses_a_meta_store(tmp_path, capsys):
    (tmp_path / "profile.json").write_text(json.dumps({**prof(), "plugin": "tabular"}))
    store = tmp_path / "store.jsonl"
    for r in _records():
        meta.append(store, r)
    assert cli.main(["advise", str(tmp_path), "--meta-store", str(store), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["sources"] == ["rules", "meta"]


def test_the_advise_command_names_a_missing_profile(tmp_path):
    with pytest.raises(CliError) as e:
        cli.main(["advise", str(tmp_path / "nowhere")])
    assert e.value.error_id == "E-FILE-MISSING"
    (tmp_path / "profile.json").write_text("{}")
    with pytest.raises(CliError) as e2:
        cli.main(["advise", str(tmp_path)])
    assert e2.value.error_id == "E-PROFILE-UNUSABLE"


def test_a_profile_without_a_problem_spec_still_gets_advice_and_a_broken_one_is_named(tmp_path):
    old = {"n_train": 300, "n_features": 20, "intrinsic_dim": float("nan"), "plugin": "tabular"}
    out = explore.advise("tabular", old, top=50)  # more slots than families: no reserved slot
    assert not any(h["reserved"] for h in out["hypotheses"])
    assert "unknown" in out["hypotheses"][0]["falsifier"]
    bad = tmp_path / "profile.json"
    bad.write_text("{not json")
    with pytest.raises(CliError) as e:
        cli.main(["advise", str(bad)])
    assert e.value.error_id == "E-PROFILE-UNUSABLE"
    bad.write_text(json.dumps(old))  # no problem_spec block: the plugin comes from the profile
    assert cli.main(["advise", str(bad)]) == 0


def test_check_rejects_a_module_of_another_domain(monkeypatch):
    out = explore.advise("tabular", prof(n_train=5000, intrinsic=2.0, n_features=40))
    monkeypatch.setitem(explore.DOMAIN, "tabular", "no_such_domain")
    assert any("does not serve" in p for p in explore.check(out))


def test_the_text_output_lists_the_modules(tmp_path, capsys):
    p = prof(n_train=5000, intrinsic=2.0, n_features=40)
    (tmp_path / "profile.json").write_text(json.dumps({**p, "plugin": "tabular"}))
    assert cli.main(["advise", str(tmp_path)]) == 0
    assert "modules:" in capsys.readouterr().out
