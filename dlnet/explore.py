"""The dataset-to-method advisor: which model families to try first on THIS dataset, and why.

First slice of upgrade/v2.7.0.md (exploration coordinated per dataset). It needs no network and no
agent: deterministic rules read the profile and its ProblemSpec block (`dlnet/problem_spec.py`),
the module catalog (`dlnet/zoo/catalog.py`) names the modules that serve the plugin's domain, and
the meta-recommender (`dlnet/meta.py`) adds its vote when a store with enough records is given.

The result is data, not code: family names of the plugin, catalog module names, the profile field
each reason cites, and a falsifier. The rules are PRIORS written from agent.md 13.4, not facts: the
repo's own measurements showed a hand-written rule prior did not predict ranking (agent.md 16.5),
so the advice only ORDERS what to try first and always keeps one slot for a family the rules did
not favour. `dlnet design` is unchanged by it. `check` is the gate an agent's reply would also pass.

    dlnet advise <run folder | profile.json> [--meta-store FILE] [--top N] [--json]
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import meta
from .cli_util import EXIT_DATA, EXIT_USAGE, CliError

SMALL, LARGE = 2000, 50_000  # training samples: below / above these the size rule fires
LOW_RANK = 0.25  # intrinsic dimension / features below this counts as low rank

ATTENTION = frozenset(
    ["vit", "kat", "pvt", "ft_transformer", "ts_transformer", "patchtst", "itransformer", "timexer", "spec_transformer", "swinir", "mst", "segformer", "upernet", "gps_net", "polynormer_net", "sgformer_net", "gat_net", "gatv2_net", "autoint"]
)  # fmt: skip
COMPACT = frozenset(
    ["mlp", "resmlp", "lowrank_mlp", "tt_resmlp", "tr_resmlp", "lenet", "allconv", "mobilenetv2", "dlinear", "tsmixer", "gcn_net", "sgc_net", "appnp_net", "graph_mlp", "mf", "fm", "srcnn", "fcnn3d", "cnn1d", "cnn2d", "cnn", "cnn3d", "tucker_cnn2d"]
)  # fmt: skip
LOW_RANK_FAMILIES = frozenset({"lowrank_mlp", "tt_resmlp", "tr_resmlp", "tucker_cnn2d"})

DOMAIN = {  # plugin -> the catalog domain its modules live in
    "tabular": "tabular", "hsi": "hsi", "hsi_sr": "super-resolution", "image_restoration": "restoration", "image_classification": "image",
    "image_segmentation": "image", "image_reconstruction": "image", "timeseries": "time series",
    "audio": "time series", "volume": "volume", "video": "volume", "text": "text", "pointset": "sequence", "graph": "graph", "recsys": "recsys",
}  # fmt: skip
TAG_FOR = {"small": "efficient", "large": "attn", "low_rank": "tensor"}  # signal -> catalog tag


def families_of(plugin: str) -> tuple[str, ...]:
    """The families the plugin can generate."""
    from . import plugins
    from .zoo import families as F

    fixed = {
        "tabular": F.TABULAR,
        "hsi": F.HSI,
        "hsi_sr": F.HSI_SR,
        "image_restoration": F.RESTORATION_CUBE,
    }
    if plugin in fixed:
        return tuple(fixed[plugin])
    p = plugins._registry()[plugins.ALIASES.get(plugin, plugin)]
    return tuple(getattr(p, "families", ()))


def _reason(field: str, value, effect: str) -> dict:
    return {"field": field, "value": value, "effect": effect}


def _signals(prof: dict) -> tuple[dict, list[str]]:
    """(the facts the rules read, which signals fire): size and rank, from the profile only."""
    spec = prof.get("problem_spec") or {}
    n = (spec.get("size") or {}).get("n_train", prof.get("n_train"))
    noise = (spec.get("noise_estimate") or {}).get("val_sampling_noise")
    n_feat, d = prof.get("n_features"), prof.get("intrinsic_dim")
    ratio = d / n_feat if d and n_feat and math.isfinite(d) else None
    facts = {"n_train": n, "noise": noise, "intrinsic_dim": d, "n_features": n_feat, "ratio": ratio}
    fired = []
    if n is not None and n < SMALL:
        fired.append("small")
    if n is not None and n >= LARGE:
        fired.append("large")
    if ratio is not None and ratio < LOW_RANK:
        fired.append("low_rank")
    return facts, fired


def _rules(fam: str, facts: dict, fired: list[str]) -> tuple[int, list[dict]]:
    score, why = 0, []
    n = facts["n_train"]
    if "small" in fired and fam in COMPACT:
        score += 1
        why.append(_reason("problem_spec.size.n_train", n, f"few samples (< {SMALL}): a compact family overfits less"))  # fmt: skip
    if "small" in fired and fam in ATTENTION:
        score -= 1
        why.append(_reason("problem_spec.size.n_train", n, f"few samples (< {SMALL}): attention needs more data"))  # fmt: skip
    if "large" in fired and fam in ATTENTION:
        score += 1
        why.append(_reason("problem_spec.size.n_train", n, f"many samples (>= {LARGE}): enough data for attention"))  # fmt: skip
    if "low_rank" in fired and fam in LOW_RANK_FAMILIES:
        score += 1
        why.append(_reason("intrinsic_dim", facts["intrinsic_dim"], f"intrinsic dimension is below {LOW_RANK:.0%} of the {facts['n_features']} features: a low-rank family fits"))  # fmt: skip
    return score, why


def modules_for(plugin: str, fired: list[str], limit: int = 3) -> list[str]:
    """Catalog modules of the plugin's domain whose tag matches a fired signal (sorted, capped)."""
    from .zoo import catalog

    domain, tags = DOMAIN.get(plugin), {TAG_FOR[s] for s in fired if s in TAG_FOR}
    found = [e["op"] for e in catalog.entries() if domain in e["domains"] and tags & set(e["tags"])]
    return found[:limit]


def advise(plugin: str, prof: dict, records: list[dict] | None = None, top: int = 3) -> dict:
    """Ordered hypotheses for a dataset: `top` favoured families and one reserved slot."""
    facts, fired = _signals(prof)
    fams = families_of(plugin)
    noise = facts["noise"]
    rule_score, reasons = {}, {}
    for f in fams:
        rule_score[f], reasons[f] = _rules(f, facts, fired)
    vote = None
    if records:
        feats = meta.features(prof)
        vote = meta.recommend(records, plugin, feats)
    sources = ["rules"] + (["meta"] if vote else [])
    rule_order = sorted(fams, key=lambda f: (-rule_score[f], f))
    rule_pos = {f: i for i, f in enumerate(rule_order)}
    meta_pos = {f: i for i, f in enumerate(vote["family_order"])} if vote else {}
    unknown = len(fams)  # a family the vote never saw ranks after those it saw

    def key(f):
        m = meta_pos.get(f, unknown) if vote else 0
        return ((rule_pos[f] + m) / (2 if vote else 1), rule_pos[f], f)

    ordered = sorted(fams, key=key)
    chosen, rest = ordered[:top], ordered[top:]
    picks = [(f, False) for f in chosen] + ([(rest[0], True)] if rest else [])
    mods = modules_for(plugin, fired)
    falsifier = (
        "drop it if its rung-1 validation score is below the best classical reference by more "
        f"than the validation noise ({'unknown' if noise is None else noise})"
    )
    out = []
    for f, reserved in picks:
        rs = list(reasons[f])
        if reserved:
            rs = [
                _reason("rules", None, "not favoured by the rules: kept so the prior can be wrong")
            ]
        if vote and f in meta_pos:
            rs.append(_reason("meta", meta_pos[f] + 1, f"rank {meta_pos[f] + 1} of {len(meta_pos)} in the vote of {vote['n_records']} earlier datasets"))  # fmt: skip
        meta_rank = meta_pos[f] + 1 if vote and f in meta_pos else None
        row = {"family": f, "reserved": reserved, "reasons": rs, "meta_rank": meta_rank}
        row |= {"modules": [] if reserved else mods, "falsifier": falsifier}
        out.append(row)
    return {"plugin": plugin, "sources": sources, "signals": fired, "hypotheses": out}


def check(advice: dict) -> list[str]:
    """Problems of an advice (or of an agent's reply in the same shape); [] when it is acceptable.

    Only library names pass: families of the plugin and modules of the catalog that serve its
    domain. Nothing here is ever executed."""
    from .zoo import catalog

    plugin, problems = advice["plugin"], []
    fams = set(families_of(plugin))
    for h in advice["hypotheses"]:
        if h["family"] not in fams:
            problems.append(f"{h['family']!r} is not a family of the {plugin} plugin")
        for m in h.get("modules", []):
            if m not in catalog.OPS:
                problems.append(f"{m!r} is not in the module catalog")
            elif DOMAIN.get(plugin) not in catalog.entry(m)["domains"]:
                problems.append(f"{m!r} does not serve the {plugin} domain")
    return problems


# --------------------------------------------------------------------------- the command


def add_parser(sub):
    p = sub.add_parser(
        "advise",
        help="which model families to try first on a finished run's data, and why (no training)",
    )
    p.add_argument("path", help="a run folder (its profile.json) or a profile.json file")
    p.add_argument("--meta-store", help="a meta store (jsonl) whose vote is blended in")
    p.add_argument(
        "--top", type=int, default=3, help="favoured families (one more slot is reserved)"
    )
    p.add_argument("--json", action="store_true", help="print JSON (for scripts and AI)")


def _load(path: str) -> dict:
    f = Path(path)
    f = f / "profile.json" if f.is_dir() else f
    if not f.exists():
        raise CliError(f"file not found: {f}", EXIT_USAGE, error_id="E-FILE-MISSING")
    try:
        prof = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise CliError(
            f"{f} is not valid JSON: {e}", EXIT_DATA, error_id="E-PROFILE-UNUSABLE"
        ) from e
    return prof


def run(args) -> int:
    prof = _load(args.path)
    plugin = ((prof.get("problem_spec") or {}).get("structure") or {}).get("modality")
    plugin = plugin or prof.get("plugin")
    if not plugin or plugin not in DOMAIN:
        raise CliError(
            f"{args.path}: the profile names no known data plugin (is it a profile.json of a run?)",
            EXIT_DATA, error_id="E-PROFILE-UNUSABLE",
        )  # fmt: skip
    records = meta.load(args.meta_store) if args.meta_store else None
    out = advise(plugin, prof, records, args.top)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"plugin {plugin}; sources: {', '.join(out['sources'])}; signals: {', '.join(out['signals']) or 'none'}")  # fmt: skip
    for i, h in enumerate(out["hypotheses"], 1):
        tag = " (reserved)" if h["reserved"] else ""
        print(f"{i}. {h['family']}{tag}")
        for r in h["reasons"]:
            print(f"     - {r['effect']} [{r['field']}={r['value']}]")
        if h["modules"]:
            print(f"     modules: {', '.join(h['modules'])}")
        print(f"     falsifier: {h['falsifier']}")
    return 0
