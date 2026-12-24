"""Which blocks of the library train to the same weights twice, with one seed, on this GPU?

    python scripts/verify_gpu_repeat.py                  # every (op, kind) pair of the module zoo
    python scripts/verify_gpu_repeat.py --op conv fahm   # some ops
    python scripts/verify_gpu_repeat.py --device cpu     # one CPU thread: nothing may differ

A small network of each op takes 8 steps of AdamW, three times from the same seed and the same batch.
A pair is listed when two of the trained networks are not equal bit for bit (`train`), or when one
network scores one batch differently a second time (`score`). The result is the reason why
`dlnet pack verify` judges training again on a GPU by the mean over the seeds, and only the stored
weights bit for bit (doc/algorithms.md section 12). Exit code 1: the scores differ, or on a CPU
anything does; on a GPU trainings that differ are a finding, not an error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
STEPS, BATCH, CLASSES = 8, 64, 3


def train(name: str, kind: str, device: str):
    """`(weights, scores)` of one training: every tensor of the network, and three passes of one batch
    through the trained network."""
    import test_zoo as probe
    import torch

    from dlnet import zoo

    torch.manual_seed(0)
    dims = probe._probe(name, kind)
    model = zoo.build_model(probe._cfg({"op": name}, kind, dims, out=CLASSES)).to(device)
    x = probe._input(kind, dims, BATCH).to(device)
    y = torch.randint(0, CLASSES, (BATCH,)).to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(STEPS):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        scores = [model(x) for _ in range(3)]
    return [t.detach().clone() for t in model.state_dict().values()], scores


def equal(a, b) -> bool:
    """Two lists of tensors are the same bit for bit (a NaN is equal to a NaN)."""
    return all(((p == q) | (p.isnan() & q.isnan())).all() for p, q in zip(a, b, strict=True))


def check_pair(name: str, kind: str, device: str) -> str:
    """`""`, `train`, `score` or `train, score`: what differed."""
    runs = [train(name, kind, device) for _ in range(3)]
    found = [] if all(equal(runs[0][0], w) for w, _ in runs[1:]) else ["train"]
    if not all(equal(s[:1], [t]) for _, s in runs for t in s[1:]):
        found.append("score")
    return ", ".join(found)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--op", nargs="+", help="only these ops of the zoo")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args(argv)
    import test_zoo as probe
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        print("no CUDA GPU here")
        return 1
    if args.device == "cpu":
        torch.set_num_threads(1)
    pairs = [(n, k) for n, k in probe.CASES if not args.op or n in args.op]
    if not pairs:
        ap.error(f"no op of the zoo is called {' or '.join(args.op)}")
    found = {p: check_pair(*p, args.device) for p in pairs}
    for (name, kind), what in found.items():
        if what:
            print(f"{name:<24} {kind:<6} {what}")
    differ = [w for w in found.values() if w]
    print(f"{len(pairs)} (op, kind) pairs on {args.device}: {len(differ)} differ")
    return int(any("score" in w for w in differ) or (args.device == "cpu" and bool(differ)))


if __name__ == "__main__":
    raise SystemExit(main())
