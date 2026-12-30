"""`dlnet novelty`: is this network known already? What it is nearest to, how far, what is unseen,
and what was not checked.

The question is answered against SOURCES that are on this machine, in the workspace (`novelty/index.json`,
never inside a package):

  preset    the named published networks of `zoo/presets.py`, written as specs, for the input shapes
            of `zoo/reach.PRESET_INPUTS`
  family    the recipes of `zoo/families.py` (one design per family, width 16, depth 2: a reference
            configuration, so compare the structure, not the sizes)
  paper     the cards of `papers/` (a folder of the workspace, else the folder that ships with a
            checkout; a card without `architecture` cannot be read and is listed as skipped)
  meta      the candidates stored by `--dse` in a meta store (`--meta-store FILE`)
  run       the exported designs of the runs in `<workspace>/runs/`

Each design is turned into the canonical form of `novelty_form.py`. The numbers, kept apart, never
folded into one score: the tree edit distance on the ops (structure), the tree edit distance on the
whole nodes (structure and parameters), and the overlap of op sets and of op pairs.

A run is never its own neighbour: the design itself is left out, and the other designs of the same
run are named apart (`same_run`) from the older sources. Ops and op pairs found only there are NOT
counted as seen: the designs of one search are relatives, not independent evidence.

What the report never says is that a design is new: it says "not seen in the checked sources", lists
the sources with their sizes and dates, and says that the literature was not searched. A small
distance is not a copy and a large one is not an improvement.

Deterministic: the same inputs give the same bytes (no clock, no random numbers; ties are broken by
source and name). The index is rebuilt per source when its hash changes.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import time
from pathlib import Path

from . import novelty_form as nf
from . import sr_start

FORM = 2  # bump when the canonical form or the entry layout changes: every section is rebuilt
DIR = "novelty"
INDEX = "index.json"
ORDER = ("preset", "family", "paper", "meta", "run")
WHERE = {
    "preset": "library preset",
    "family": "library family recipe",
    "paper": "paper card",
    "meta": "meta store",
    "run": "earlier run",
}
WHAT = {
    "preset": "zoo presets (published networks written as specs)",
    "family": "zoo family recipes (one reference configuration each)",
    "paper": "paper cards",
    "meta": "candidates stored in the meta store",
    "run": "designs exported by earlier runs of the workspace",
}
TOP = 3
EDITS_SHOWN = 8
LITERATURE = (
    "The literature was not searched: a design that is not in the checked sources may still be "
    "in a paper."
)
READING = (
    "A small distance does not mean the design is copied, and a large distance does not mean it "
    "is better: the distances count edits of the written network and say nothing about accuracy."
)
ALL_SEEN = "Every op and every op pair of this design occurs in the checked sources."
NO_SPEC = "the design has no zoo spec (arch.spec of config.yaml), so there is nothing to compare"
FAMILY_NOTE = (
    "A family recipe is one reference configuration (width 16, depth 2): its structure is "
    "comparable, its sizes are not."
)


def _date(mtime: float) -> str:
    return datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).date().isoformat()


def _sha(*parts: bytes) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(len(p).to_bytes(8, "big") + p)
    return h.hexdigest()[:16]


def workspace_of(out) -> Path:
    """The workspace of an output folder: the parent of `runs/` when it is in one, else
    $DLNET_NOVELTY_HOME, else a folder of the user's cache (`~/.cache/dlnet/novelty-workspace`): a
    design run in a project folder never leaves a `novelty/` folder in it."""
    p = Path(out).expanduser().resolve()
    if p.parent.name == "runs":
        return p.parent.parent
    if os.environ.get("DLNET_NOVELTY_HOME"):
        return Path(os.environ["DLNET_NOVELTY_HOME"]).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (cache / "dlnet" / "novelty-workspace").resolve()


# ------------------------------------------------------------------------------- sections


def _code_files() -> list[Path]:
    z = Path(__file__).parent / "zoo"
    names = ["presets.py", "reach.py", "core.py", *sorted(p.name for p in z.glob("families*.py"))]
    return [z / n for n in names] + [Path(nf.__file__), Path(__file__)]


def _registry() -> bytes:
    from .zoo.core import OPS

    return nf._dump({n: o.defaults for n, o in sorted(OPS.items())}).encode()


def _code_hash() -> str:
    return _sha(str(FORM).encode(), _registry(), *[p.read_bytes() for p in _code_files()])


def _entry(source: str, id_: str, name: str, spec, **more) -> dict:
    c = nf.canonical(spec)
    return {"id": id_, "source": source, "name": name, "digest": nf.digest(c), "canon": c, **more}


def _preset_entries() -> tuple[list, dict]:
    from .zoo import presets, reach

    seen: dict[tuple, dict] = {}
    for kind, shapes in reach.PRESET_INPUTS.items():
        for dims in shapes:
            for head in ("cls", "dense"):
                for name, spec in presets.presets(kind, dims, head, 16).items():
                    e = _entry("preset", "", name, spec)
                    key = (name, e["digest"])
                    where = f"{kind} {'x'.join(map(str, dims))}"
                    if key in seen:
                        if where not in seen[key]["inputs"]:
                            seen[key]["inputs"].append(where)
                    else:
                        seen[key] = {**e, "id": f"preset:{name}:{e['digest']}", "inputs": [where]}
    return list(seen.values()), {}


# the reference configuration of the family recipes: `zoo/reach.py` has the common one; these are
# the inputs and sizes of the domains it does not cover, and the families that need other settings
FAMILY_INPUTS = {"pointset": (32, 3), "volume": (1, 8, 8, 8), "text": (1000,) * 16}
FAMILY_EXTRA = {"rank_ratio": 0.5, "latent": 8}
FAMILY_OVERRIDE = {"hsi/ssrn": {"spectral": "none", "spatial": "none", "fusion": "none"}}


def _family_entries() -> tuple[list, dict]:
    from .zoo import families, reach

    seen: dict[tuple, dict] = {}
    skipped = []
    inputs = {**reach.FAMILY_INPUTS, **FAMILY_INPUTS}
    for domain, (names, recipe, _kind, _head) in sorted(families.DOMAINS.items()):
        for family in names:
            cfg = {"family": family, **reach.FAMILY_CONFIG, **FAMILY_EXTRA,
                   **FAMILY_OVERRIDE.get(f"{domain}/{family}", {})}  # fmt: skip
            try:
                spec = recipe(cfg, inputs[domain])
            except (ValueError, KeyError) as e:
                skipped.append(
                    {"name": f"{domain}/{family}", "reason": f"{type(e).__name__}: {e}"[:120]}
                )
                continue
            ent = _entry("family", "", f"{domain}/{family}", spec)
            seen.setdefault((ent["name"], ent["digest"]), {**ent, "id": f"family:{ent['name']}"})
    return list(seen.values()), {"skipped": skipped}


def _papers_dir(ws: Path, papers) -> Path | None:
    for p in (
        [Path(papers)]
        if papers
        else [ws / "papers", Path(__file__).resolve().parent.parent / "papers"]
    ):
        if p.is_dir():
            return p
    return None


def _paper_files(folder: Path | None) -> list[Path]:
    if folder is None:
        return []
    return sorted(p for p in folder.iterdir() if p.suffix in (".yaml", ".yml", ".json")
                  and not p.name.endswith(".fidelity.json"))  # fmt: skip


def _paper_entries(files: list[Path]) -> tuple[list, dict]:
    from .paper import card as pcard

    out, skipped = [], []
    for f in files:
        try:
            c = pcard.load(f)
            spec = pcard.to_arch(c, out_dim=1)["spec"]
            out.append(_entry("paper", f"paper:{f.stem}", f"{c['paper']['name']} ({f.name})", spec))
        except Exception as e:  # noqa: BLE001 - a card that cannot be read is listed, not fatal
            skipped.append({"name": f.name, "reason": f"{type(e).__name__}: {str(e)[:100]}"})
    return out, {"skipped": skipped}


def _meta_entries(ws: Path, path: Path) -> tuple[list, dict]:
    from . import meta

    seen: dict[tuple, dict] = {}
    for r in meta.load(path):
        for o in r.get("dse") or []:
            cfg = o.get("cfg") or {}
            if cfg.get("spec"):
                e = _entry(
                    "meta",
                    "",
                    f"{r.get('name') or r.get('plugin')}: {cfg.get('family', '?')}",
                    cfg["spec"],
                )
                if r.get(
                    "run"
                ):  # the run that stored it: left out when that run is the one checked
                    e["meta_run"] = r["run"]
                seen.setdefault(
                    (e["digest"], e.get("meta_run")), {**e, "id": f"meta:{e['digest']}"}
                )
    return list(seen.values()), {}


def _run_dirs(ws: Path) -> list[Path]:
    from .study_motifs import _runs_in

    return _runs_in([ws / "runs"]) if (ws / "runs").is_dir() else []


def read_designs(run: Path) -> list[dict]:
    """The exported designs of a run folder: name, rank, spec, input kind (from leaderboard.json
    and the config.yaml of each package). Raises OSError / ValueError / KeyError / TypeError."""
    rows = json.loads((run / "leaderboard.json").read_text(encoding="utf-8"))["top_k"]
    out = []
    for r in rows:
        cfg = json.loads((run / r["name"] / "config.yaml").read_text(encoding="utf-8"))
        arch = cfg.get("arch") or {}
        out.append({"name": r["name"], "rank": int(r["rank"]), "spec": arch.get("spec"),
                    "kind": (arch.get("input") or {}).get("kind")})  # fmt: skip
    return out


def run_id(folder: Path | str) -> str:
    """What a meta record stores to name its run: a hash of the resolved folder, so a store shared
    between people shows neither a user name nor the folder layout."""
    return hashlib.sha1(Path(folder).resolve().as_posix().encode()).hexdigest()[:16]


def _rel(ws: Path, p: Path) -> str:
    try:
        return p.resolve().relative_to(ws).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def _run_entries(ws: Path, runs: list[Path]) -> tuple[list, dict]:
    out, skipped = [], []
    for run in runs:
        rel = _rel(ws, run)
        try:
            for d in read_designs(run):
                if d["spec"]:
                    out.append(_entry("run", f"run:{rel}/{d['name']}", f"{rel}/{d['name']}", d["spec"],
                                      run=rel, rank=d["rank"]))  # fmt: skip
        except (OSError, ValueError, KeyError, TypeError) as e:
            skipped.append({"name": rel, "reason": f"{type(e).__name__}: {str(e)[:100]}"})
    return out, {"skipped": skipped}


def _plan(ws: Path, meta_store, papers) -> dict:
    """For each source: (files read, the function that builds it); the hash is of those files."""
    ch = _code_hash()
    code = _code_files()
    plan = {
        "preset": (code, ch, _preset_entries),
        "family": (code, ch, _family_entries),
    }
    folder = _papers_dir(ws, papers)
    pf = _paper_files(folder)
    plan["paper"] = (pf, _sha(ch.encode(), *[f.name.encode() + f.read_bytes() for f in pf]),
                     lambda: _paper_entries(pf))  # fmt: skip
    if meta_store:
        m = Path(meta_store)
        plan["meta"] = ([m] if m.exists() else [],
                        _sha(ch.encode(), m.read_bytes() if m.exists() else b""),
                        lambda: _meta_entries(ws, m))  # fmt: skip
    runs = _run_dirs(ws)
    lbs = [r / "leaderboard.json" for r in runs]
    plan["run"] = (lbs, _sha(ch.encode(), *[_rel(ws, f).encode() + f.read_bytes() for f in lbs]),
                   lambda: _run_entries(ws, runs))  # fmt: skip
    return plan


class Index:
    """The entries of every source, and the table of what was read (size, date, count)."""

    def __init__(self, sections: dict, rebuilt: list[str], seconds: float):
        self.sections, self.rebuilt, self.seconds = sections, rebuilt, seconds
        self._trees: dict[str, nf.Tree] = {}
        self._sets: dict[str, tuple[set, set]] = {}

    def entries(self) -> list[dict]:
        return [e for s in ORDER if s in self.sections for e in self.sections[s]["entries"]]

    def sources(self) -> list[dict]:
        """One row per source: `source`, `what`, `entries`, `bytes`, `date`, `skipped`, `path`."""
        return [
            {"source": s, "what": WHAT[s], **self.sections[s]["info"]}
            for s in ORDER
            if s in self.sections
        ]

    def tree(self, e: dict) -> nf.Tree:
        t = self._trees.get(e["digest"])
        if t is None:
            t = self._trees[e["digest"]] = nf.tree(e["canon"])
        return t

    def sets(self, e: dict) -> tuple[set, set]:
        """(ops, op pairs) of an entry."""
        s = self._sets.get(e["digest"])
        if s is None:
            s = self._sets[e["digest"]] = (nf.ops(e["canon"]), nf.pairs(e["canon"]))
        return s


def get_index(ws, meta_store=None, papers=None, write: bool = True) -> Index:
    """The index of the workspace, each source rebuilt only when what it reads changed (hash)."""
    t0 = time.perf_counter()
    ws = Path(ws).expanduser().resolve()
    path = ws / DIR / INDEX
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        old = old["sections"] if old.get("form") == FORM else {}
    except (OSError, ValueError, AttributeError, TypeError):
        old = {}
    sections, rebuilt = {}, []
    for name, (files, h, build) in _plan(ws, meta_store, papers).items():
        if name in old and old[name].get("hash") == h:
            sections[name] = old[name]
            continue
        entries, more = build()
        info = {"entries": len(entries), "bytes": sum(f.stat().st_size for f in files),
                "date": max((_date(f.stat().st_mtime) for f in files), default=None),
                "skipped": more.get("skipped", [])}  # fmt: skip
        if name in ("paper", "meta", "run"):
            info["files"] = len(files)
        sections[name] = {"hash": h, "info": info, "entries": entries}
        rebuilt.append(name)
    if write and (rebuilt or set(old) != set(sections)):
        import secrets as _secrets

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{_secrets.token_hex(4)}.tmp")
        tmp.write_text(json.dumps({"form": FORM, "sections": sections}, sort_keys=True, separators=(",", ":")),
                       encoding="utf-8")  # fmt: skip
        tmp.replace(path)
    return Index(sections, rebuilt, time.perf_counter() - t0)


# ------------------------------------------------------------------------------- the check


def _where(path: str) -> str:
    return f"`{path}`" if path else "the top of the design"


def edit_words(edits: list[tuple]) -> list[str]:
    """The edit script from a neighbour to the design, in words (all of it; the caller cuts)."""
    out = []
    for kind, a, b, path in edits:
        if kind == "replace":
            out.append(f"the neighbour has `{a}` where this design has `{b}`, at {_where(path)}")
        elif kind == "remove":
            out.append(f"`{a}` is in the neighbour only, at {_where(path)} of the neighbour")
        else:
            out.append(f"`{b}` is in this design only, at {_where(path)}")
    return out


def param_words(changes: list[tuple]) -> list[str]:
    out = []
    for op, path, diff in changes:
        what = ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in diff.items())
        out.append(f"`{op}` at {_where(path)} has other parameters ({what}), neighbour -> design")
    return out


def where_of(e: dict) -> str:
    """Where an entry comes from: its source, and for a preset the input it was written for."""
    w = WHERE[e["source"]]
    ins = e.get("inputs")
    return (
        f"{w}, for {ins[0]}" + (f" and {len(ins) - 1} more" if len(ins) > 1 else "") if ins else w
    )


def _groups(entries: list[dict]) -> list[list[dict]]:
    """Entries that are the same network (equal digest) in one group, sorted by source and name."""
    by: dict[str, list[dict]] = {}
    for e in entries:
        by.setdefault(e["digest"], []).append(e)
    rank = lambda e: (ORDER.index(e["source"]), e["name"])
    return sorted((sorted(g, key=rank) for g in by.values()), key=lambda g: rank(g[0]))


class _Mine:
    """The design under test: canonical form, tree, op set and pair set."""

    def __init__(self, spec):
        self.canon = nf.canonical(spec)
        self.digest = nf.digest(self.canon)
        self.tree = nf.tree(self.canon)
        self.ops, self.pairs = nf.ops(self.canon), nf.pairs(self.canon)


def _nearest(mine: _Mine, groups: list[list[dict]], tree_of, sets_of, where, k: int) -> list[dict]:
    """The `k` nearest groups by the structural distance, exact: candidates are tried in the order
    of a lower bound and the search stops when the bound cannot beat the k-th best distance. Many
    networks can share one structure (other widths): the identical one comes first (BUG-064)."""
    cand = sorted((nf.lower_bound(mine.tree, tree_of(g[0])), i) for i, g in enumerate(groups))
    done: list[tuple[int, int]] = []
    for lb, i in cand:
        if len(done) >= k and lb > sorted(done)[k - 1][0]:
            break
        done.append((nf.ted(mine.tree, tree_of(groups[i][0])), i))
    out = []
    order = sorted((d, groups[i][0]["digest"] != mine.digest, i) for d, i in done)
    for d, _, i in order[:k]:
        g = groups[i]
        t = tree_of(g[0])
        ops_, pairs_ = sets_of(g[0])
        _, edits = nf.script(t, mine.tree)
        out.append({
            "name": g[0]["name"], "source": g[0]["source"], "where": where(g[0]),
            "also": [f"{e['name']} ({where(e)})" for e in g[1:]],
            "inputs": g[0].get("inputs"), "size": t.size(),
            "ted_ops": d, "ted_full": nf.ted(mine.tree, t, full=True),
            "ops": nf.overlap(mine.ops, ops_), "pairs": nf.overlap(mine.pairs, pairs_),
            "edits_total": len(edits), "edits": edit_words(edits)[:EDITS_SHOWN],
            "param_changes": param_words(nf.param_changes(t, mine.tree))[:EDITS_SHOWN],
        })  # fmt: skip
    return out


def _not_checked(idx: Index, meta_store) -> list[str]:
    out = []
    if "paper" not in idx.sections or not idx.sections["paper"]["info"]["files"]:
        out.append(
            "paper cards: no folder of cards found (`--papers DIR`, or `papers/` in the workspace)"
        )
    if "meta" not in idx.sections:
        out.append("meta store: none given (`--meta-store FILE`)")
    elif not idx.sections["meta"]["info"]["entries"]:
        out.append("meta store: it holds no stored candidates")
    if not idx.sections["run"]["info"]["entries"]:
        out.append("earlier runs: the workspace has no exported design")
    for s in idx.sources():
        for k in s["skipped"]:
            out.append(f"{s['source']} {k['name']}: skipped ({k['reason']})")
    return out


def _sources(idx: Index) -> list[dict]:
    return [{k: v for k, v in s.items() if k != "skipped"} | {"skipped": len(s["skipped"])}
            for s in idx.sources()]  # fmt: skip


def check(
    spec,
    idx: Index,
    *,
    siblings=(),
    run: str | None = None,
    run_dir: Path | None = None,
    top: int = TOP,
    meta_store=None,
) -> dict:
    """The novelty block of one design.

    `siblings`: the OTHER designs of the same run, `[{"name", "spec"}]`; `run`: the folder of that
    run as the index names it (its entries are left out of the older sources)."""
    mine = _Mine(spec)
    rid = run_id(run_dir) if run_dir is not None else None
    known = [
        e
        for e in idx.entries()
        if (run is None or e.get("run") != run) and (rid is None or e.get("meta_run") != rid)
    ]
    near = _nearest(mine, _groups(known), idx.tree, idx.sets, where_of, top)
    seen_ops = set().union(*(idx.sets(e)[0] for e in known)) if known else set()
    seen_pairs = set().union(*(idx.sets(e)[1] for e in known)) if known else set()
    sib = []
    for s in siblings:
        if s.get("spec"):
            c = nf.canonical(s["spec"])
            sib.append({"name": s["name"], "source": "run", "digest": nf.digest(c), "canon": c})
    trees = {e["digest"]: nf.tree(e["canon"]) for e in sib}
    sets = {e["digest"]: (nf.ops(e["canon"]), nf.pairs(e["canon"])) for e in sib}
    same = _nearest(mine, _groups(sib), lambda e: trees[e["digest"]], lambda e: sets[e["digest"]],
                    lambda e: "same run", 2)  # fmt: skip
    unseen_ops, unseen_pairs = sorted(mine.ops - seen_ops), sorted(mine.pairs - seen_pairs)
    exact = next((n for n in near if n["ted_ops"] == 0 and n["ted_full"] == 0), None)
    return {
        "status": "checked",
        "design": {"size": mine.tree.size(), "ops": sorted(mine.ops), "pairs": sorted(mine.pairs)},
        "nearest": near, "same_run": same,
        "identical_to": None if exact is None else exact["name"],
        "unseen_ops": unseen_ops, "unseen_pairs": unseen_pairs,
        "statement": statement(unseen_ops, unseen_pairs, exact, len(mine.ops), len(mine.pairs)),
        "checked": _sources(idx), "not_checked": _not_checked(idx, meta_store),
        "literature": LITERATURE, "reading": READING,
    }  # fmt: skip


def not_checked_block(reason: str) -> dict:
    """The block of a design that could not be compared, with the reason."""
    return {"status": "not_checked", "reason": reason, "literature": LITERATURE}


def statement(unseen_ops: list, unseen_pairs: list, exact, n_ops: int, n_pairs: int) -> str:
    """The one sentence about what was found. It says "not seen in the checked sources", never a
    claim that the design is new."""
    parts = []
    if exact is not None:
        parts.append(
            f"The structure and the parameters equal `{exact['name']}` ({exact['where']})."
        )
    if unseen_ops or unseen_pairs:
        bits = []
        if unseen_ops:
            bits.append(
                f"{len(unseen_ops)} of {n_ops} ops ("
                + ", ".join(f"`{o}`" for o in unseen_ops)
                + ")"
            )
        if unseen_pairs:
            shown = unseen_pairs[:6]
            more = f", and {len(unseen_pairs) - 6} more" if len(unseen_pairs) > 6 else ""
            bits.append(
                f"{len(unseen_pairs)} of {n_pairs} op pairs ("
                + ", ".join(f"`{p}`" for p in shown)
                + more
                + ")"
            )
        parts.append("Not seen in the checked sources: " + " and ".join(bits) + ".")
    else:
        parts.append(ALL_SEEN)
    return " ".join(parts)


# ------------------------------------------------------------------------------- the words


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _ov(o: dict) -> str:
    return f"{o['shared']}/{o['union']} ({o['jaccard']:.2f})"


def markdown(block: dict, level: int = 2) -> str:
    """The section of `report.md` (and the text of `dlnet novelty`) for one block."""
    h = "#" * level
    if block["status"] != "checked":
        return f"{h} Nearest known designs\n\nNot checked: {block['reason']}.\n\n{block['literature']}\n"
    lines = [f"{h} Nearest known designs", "", block["statement"], ""]
    d = block["design"]
    lines += [(f"This design has {_n(d['size'], 'node')}, {_n(len(d['ops']), 'op')} and "
              f"{_n(len(d['pairs']), 'op pair')}. "
              "Distances are tree edit distances on the written network: `ops` counts changes of the "
              "ops, `with parameters` also counts changed widths and sizes; the overlaps are "
              "shared/union (Jaccard)."), ""]  # fmt: skip
    if block["nearest"]:
        lines += ["| design | where | distance (ops) | distance (with parameters) | op overlap | pair overlap |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for n in block["nearest"]:
            lines.append(f"| {n['name']} | {n['where']} | {n['ted_ops']} | {n['ted_full']} | "
                         f"{_ov(n['ops'])} | {_ov(n['pairs'])} |")  # fmt: skip
        lines.append("")
        for n in block["nearest"]:
            lines += _what_differs(n)
    else:
        lines += ["No design in the checked sources to compare with.", ""]
    if block["same_run"]:
        lines += ["Other designs of this run (relatives from one search, not older sources):", "",
                  "| design | distance (ops) | distance (with parameters) |", "|---|---|---|"]  # fmt: skip
        lines += [f"| {n['name']} | {n['ted_ops']} | {n['ted_full']} |" for n in block["same_run"]]
        lines.append("")
    lines += [
        "Checked sources:",
        "",
        "| source | what | entries | size (bytes) | date |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {s['source']} | {s['what']} | {s['entries']} | {s['bytes']:,} | {s['date'] or '-'} |"
              for s in block["checked"]]  # fmt: skip
    lines.append("")
    if any(s["source"] == "family" for s in block["checked"]):
        lines += [FAMILY_NOTE, ""]
    if block["not_checked"]:
        lines += ["Not checked:", ""] + [f"- {x}" for x in block["not_checked"]] + [""]
    lines += [block["literature"], "", block["reading"], ""]
    return "\n".join(lines)


def _what_differs(n: dict) -> list[str]:
    head = f"What differs from `{n['name']}` ({n['edits_total']} structural edit(s))"
    if n["ted_ops"] == 0 and not n["param_changes"]:
        return [f"`{n['name']}`: no difference in the ops or the parameters.", ""]
    lines = [f"{head}:", ""]
    lines += [f"- {w}" for w in n["edits"]]
    if n["edits_total"] > len(n["edits"]):
        lines.append(f"- and {n['edits_total'] - len(n['edits'])} more")
    lines += [f"- {w}" for w in n["param_changes"]]
    if n["also"]:
        lines.append(f"- the same network is also: {', '.join(n['also'][:4])}")
    return [*lines, ""]


# ------------------------------------------------------------------------------- targets


def _is_run(p: Path) -> bool:
    return (p / "leaderboard.json").exists()


def resolve(ws: Path, target: str | Path, rank: int | None = None) -> tuple[str | None, list[dict]]:
    """`(run key, designs)` of a package or a run folder. A design: name, rank, spec.
    A package inside a run is that run's design, the others are its siblings (the caller)."""
    p = Path(target).expanduser()
    p = (p if p.is_absolute() else ws / p).resolve()
    if _is_run(p):
        ds = read_designs(p)
        if rank is not None:
            ds = [d for d in ds if d["rank"] == rank]
            if not ds:
                raise ValueError(f"{target} has no design of rank {rank}")
        return _rel(ws, p), ds
    if (p / "config.yaml").exists():
        arch = json.loads((p / "config.yaml").read_text(encoding="utf-8")).get("arch") or {}
        d = {
            "name": p.name,
            "rank": None,
            "spec": arch.get("spec"),
            "kind": (arch.get("input") or {}).get("kind"),
        }
        run = p.parent if _is_run(p.parent) else None
        return (None if run is None else _rel(ws, run)), [d]
    raise ValueError(
        f"{target} is neither a package (config.yaml) nor a run folder (leaderboard.json)"
    )


def check_target(ws, target, *, rank=None, meta_store=None, papers=None, top: int = TOP) -> dict:
    """The novelty blocks of a package or of every design of a run folder, from the index of `ws`."""
    ws = Path(ws).expanduser().resolve()
    run, designs = resolve(ws, target, rank)
    idx = get_index(ws, meta_store, papers)
    sib_src = []
    folder = None
    if run is not None:
        folder = ws / run if not Path(run).is_absolute() else Path(run)
        sib_src = read_designs(folder)
    out = []
    for d in designs:
        if not d["spec"]:
            out.append(
                {"name": d["name"], "rank": d["rank"], "novelty": not_checked_block(NO_SPEC)}
            )
            continue
        sib = [s for s in sib_src if s["name"] != d["name"]]
        out.append({"name": d["name"], "rank": d["rank"],
                    "novelty": check(d["spec"], idx, siblings=sib, run=run, run_dir=folder, top=top, meta_store=meta_store)})  # fmt: skip
    return {"target": str(target), "run": run, "designs": out, "sources": _sources(idx),
            "_rebuilt": idx.rebuilt, "_seconds": idx.seconds}  # fmt: skip


def blocks_for_run(
    out_dir, chosen: list[dict], meta_store=None, papers=None
) -> tuple[list[dict], dict]:
    """The blocks of the designs a run is about to export (rank order), and the index timing.
    Called by `export`: the run folder does not exist yet, its siblings are `chosen`."""
    ws = workspace_of(out_dir)
    run = _rel(ws, Path(out_dir))
    specs = [{"name": f"top{i}_{sr_start.name(r['cfg'])}", "spec": r["cfg"].get("spec")}
             for i, r in enumerate(chosen, 1)]  # fmt: skip
    try:
        idx = get_index(ws, meta_store, papers)
    except Exception as e:  # noqa: BLE001 - a missing index never fails a finished run
        return [not_checked_block(f"the index of known designs could not be built ({type(e).__name__}: {str(e)[:100]})")
                for _ in specs], {"seconds": 0.0, "rebuilt": []}  # fmt: skip
    blocks = []
    for i, s in enumerate(specs):
        if not s["spec"]:
            blocks.append(not_checked_block(NO_SPEC))
            continue
        blocks.append(
            check(
                s["spec"],
                idx,
                siblings=specs[:i] + specs[i + 1 :],
                run=run,
                run_dir=Path(out_dir),
                meta_store=meta_store,
            )
        )
    return blocks, {"seconds": idx.seconds, "rebuilt": idx.rebuilt}
