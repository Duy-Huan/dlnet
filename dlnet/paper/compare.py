"""Train every card inside a design run and tabulate it against the design."""

from __future__ import annotations

import json
from pathlib import Path

from ..cli_util import command_line
from .card import CardError, level, load, to_arch
from .package import build


def compare(
    cards, out, plugin, data, folds, chosen, authors_recipe=False, max_epochs=100, log=print
) -> list[dict]:
    """Train the paper cards on the data of a finished `design` run and add them to its output.

    Common protocol: the same splits, number of runs, epochs and training function as the top-1
    baseline of the run, with the top-1's learning rate, weight decay and batch size, so the only
    difference is the network. `authors_recipe`: also one run with the card's own `training`
    (optimizer, lr, weight decay, batch; epochs capped by `max_epochs`), cosine schedule.
    Cards whose input is not the run's input are skipped with the reason. Many cards (10-20 papers)
    run one after the other; a card that fails is recorded with its error and the others go on.
    Each network is compared with the top-1 run by run (same seeds and splits): paired t-test on
    the test scores, Holm-corrected over the cards (dlnet/stats.py)."""
    from .. import core, search, stats, zoo

    out = Path(out)
    kind, dims, head = plugin.zoo_input(data)
    top = chosen[0]
    rows, failed = [], []
    paths = sorted(
        p for c in cards for p in ([Path(c)] if Path(c).is_file() else Path(c).glob("*.y*ml"))
    )
    for i, path in enumerate(paths, 1):
        log(f"[papers] {i}/{len(paths)} {path.name}")
        try:
            card = load(path)
            if "architecture" not in card:
                log(f"[papers] {path.name}: level A card (the authors' class), not trained here; "
                    f"use `{command_line('dlnet', 'paper', 'build', path, '--into', out)}`")  # fmt: skip
                continue
            if card["input"]["kind"] != kind or tuple(card["input"]["dims"]) != tuple(dims):
                log(f"[papers] {card['paper']['name']}: skipped, its input {card['input']['kind']} "
                    f"{list(card['input']['dims'])} is not this data's {kind} {list(dims)}")  # fmt: skip
                continue
            arch = {**to_arch(card, data["out_dim"]), "head": head}
            common = {
                **arch,
                "lr": top["cfg"]["lr"],
                "wd": top["cfg"]["wd"],
                "batch": top["cfg"]["batch"],
            }
            ran: list = []
            vals, tests, secs, _ = search.eval_runs(
                common,
                folds,
                plugin.build_model,
                top["epochs"],
                top["n_seeds"],
                float("inf"),
                ran=ran,
            )
            if not vals:
                log(f"[papers] {card['paper']['name']}: could not be trained on this data")
                continue
            row = {"paper": card["paper"]["name"], "level": level(card), "card": str(path),
                   "reported": card["paper"].get("reported") or [],
                   "common": {**search.summarize(vals, tests, ran, len(folds)), "epochs": top["epochs"], "seconds": round(secs, 1),
                              "lr": common["lr"], "wd": common["wd"], "batch": common["batch"]}}  # fmt: skip
            if authors_recipe and card.get("training"):
                tr_cfg = card["training"]
                ep = min(int(tr_cfg.get("epochs", max_epochs)), max_epochs)
                model = zoo.build_model(arch)
                tr, _ = core.train_full(model, data, arch["lr"], arch["wd"], arch["batch"], ep, seed=0,
                                        optimizer=str(tr_cfg.get("optimizer", "adamw")).lower())  # fmt: skip
                row["authors"] = {"val": tr.evaluate("va")["score"], "test": tr.evaluate("te"), "epochs": ep,
                                  "epochs_in_paper": tr_cfg.get("epochs"), "recipe": tr_cfg}  # fmt: skip
            pkg = build(card, into=out, log=lambda *_: None)
            row["name"], row["params"] = pkg.name, zoo.count_params(zoo.build_model(arch))
            rows.append(row)
            c = row["common"]
            log(f"[papers] {row['paper']} (level {row['level']}, {row['params']:,} params): common protocol "
                f"val {c['val_mean']:.4f} +- {c['val_std']:.4f}, test {c['test']['score']:.4f}"
                + (f"; authors' recipe test {row['authors']['test']['score']:.4f}" if "authors" in row else ""))  # fmt: skip
        except CardError as e:
            log(f"[papers] {path.name}: {e}")
            failed.append({"card": str(path), "error": str(e)})
        except Exception as e:  # noqa: BLE001 - one broken card must not lose the other papers
            log(f"[papers] {path.name}: failed, {type(e).__name__}: {e}")
            failed.append({"card": str(path), "error": f"{type(e).__name__}: {e}"})
    tests = [paired_runs(r["common"].get("runs") or {}, top.get("runs") or {}) for r in rows]
    for r, t, p_adj in zip(rows, tests, stats.holm([t["p"] for t in tests]), strict=True):
        r["vs_top1"] = {**t, "p_holm": p_adj, "verdict": stats.verdict(t["diff"], p_adj)}
    if rows or failed:
        board = json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))
        by = {r["name"]: r for r in rows}
        board["papers"] = [{**p, **by.get(p["name"], {})} for p in board.get("papers", [])]
        board["papers_failed"] = failed
        (out / "leaderboard.json").write_text(json.dumps(board, indent=2), encoding="utf-8")
        with open(out / "leaderboard.md", "a", encoding="utf-8") as f:
            f.write(table(rows, board, top, failed))
    log(f"[papers] {len(rows)} trained, {len(failed)} failed, "
        f"{len(paths) - len(rows) - len(failed)} skipped")  # fmt: skip
    return rows


def paired_runs(a: dict, b: dict) -> dict:
    """Paired test of the test scores of two `runs` blocks over the runs both have: run i against run
    i (same seed, same split), also when a run of one of them failed."""
    from .. import stats

    xs, ys = (dict(zip(r.get("run") or [], r.get("test") or [], strict=False)) for r in (a, b))
    both = sorted(set(xs) & set(ys))
    return stats.paired([xs[i] for i in both], [ys[i] for i in both])


def table(rows, board, top, failed=()) -> str:
    """The "Paper baselines" section of leaderboard.md: reported / common protocol / authors' recipe."""
    metric = board["metric"]
    best = board["top_k"][0]
    intro = (
        f"Same data, splits, {top['n_seeds']} run(s) and {top['epochs']} epochs as the top-1 baseline "
        f"(`{best['name']}`: val {best['val_mean']:.4f} +- {best['val_std']:.4f}, test {best['test']['score']:.4f}, "
        f"{best['params']:,} params). Fidelity: A = the authors' class, B = verified against the authors' code, "
        'C = written from the paper, not verified. "Paper reports" is copied from the paper: another '
        "split, preprocessing and budget, not comparable with the measured columns."
    )
    intro += (
        f" Last two columns: test of the network minus test of the top-1, paired over the {top['n_seeds']} "
        "runs (same seeds and splits), and the paired t-test p-value Holm-corrected over all papers. "
        "With few runs a large p means the difference is not shown, not that the networks are equal."
    )
    head = (f"| Network | Fidelity | Params | Paper reports | Common protocol: val {metric} | test | "
            "Authors' recipe: test | vs top-1: Δ test | p (Holm) |")  # fmt: skip
    lines = ["", "## Paper baselines", "", intro, "", head, "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rep = "; ".join(
            f"{x.get('dataset', '?')}: {x['metric']} {x['value']}"
            for x in r["reported"]
            if "metric" in x
        )
        c, a = r["common"], r.get("authors")
        auth = (
            f"{a['test']['score']:.4f} ({a['epochs']} of {a['epochs_in_paper']} epochs)"
            if a
            else "not run"
        )
        v = r.get("vs_top1") or {}
        dt = "-" if v.get("diff") is None else f"{v['diff']:+.4f}"
        pv = "-" if v.get("p_holm") is None else f"{v['p_holm']:.3f} ({v['verdict']})"
        lines.append(f"| {r['paper']} | {r['level']} | {r['params']:,} | {rep or '-'} | "
                     f"{c['val_mean']:.4f} +- {c['val_std']:.4f} | {c['test']['score']:.4f} | {auth} | "
                     f"{dt} | {pv} |")  # fmt: skip
    if failed:
        lines += ["", "Not trained:", ""] + [
            f"- `{Path(f['card']).name}`: {f['error']}" for f in failed
        ]
    return "\n".join(lines) + "\n"
