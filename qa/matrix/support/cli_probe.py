"""CLI_<cmd>: `dlnet <cmd> --help` works and the parser accepts every option of the inventory.

An option is probed as `dlnet <cmd> <flag> <sample> --help`: argparse validates what came before
`--help` (type, choices) and then prints the help and exits 0. Usage: cli_probe.py <command>
"""

import json
import os
import sys

import lib

SAMPLE = {"int": "1", "float": "0.5", "str": "x"}


def sample(meta: dict) -> str:
    return (meta.get("choices") or [SAMPLE.get(meta.get("kind"), "x")])[0]


def argv_for(item_id: str, meta: dict, inv: dict) -> list[str]:
    parts = item_id.split(":")
    path = parts[1].split("/")
    if len(parts) == 2:
        return [*path, "--help"]
    name = parts[2]
    if meta.get("positional"):  # the positionals before it (e.g. the action) come first
        before = sorted((m["pos"], m) for k, m in inv.items()
                        if k.startswith(f"cli:{parts[1]}:") and m.get("positional") and m["pos"] <= meta["pos"])  # fmt: skip
        return [*path, *[sample(m) for _, m in before], "--help"]
    if meta.get("flag") or (name.startswith("--no-") and not meta.get("choices")):
        # `--no-X` is a switch, also when the inventory saw it as the second name of a
        # BooleanOptionalAction (`--model | --no-model`): given a value, `1,2` was read as the action
        return [*path, name, "--help"]
    val = (meta.get("choices") or [SAMPLE.get(meta.get("kind"), "x")])[0]
    return [*path, name, val, "--help"]


def main() -> int:
    top = sys.argv[1]
    inv = json.loads(
        lib.slurp(os.path.join(os.path.dirname(os.path.abspath(__file__)), "inventory.json"))
    )
    items = sorted(k for k, v in inv.items() if k.startswith(f"cli:{top}") and v["group"] == "cli"
                   and k.split(":")[1].split("/")[0] == top)  # fmt: skip
    rep = lib.Report(f"CLI_{top}")
    for k in items:
        meta = inv[k]
        if top == "run-script" and meta.get("positional"):  # it runs its first argument as a script
            noop = os.path.join(os.environ.get("SCRATCH", "/tmp"), "noop.py")
            with open(noop, "w", encoding="utf-8") as f:
                f.write("import sys\nprint('noop', sys.argv[1:])\n")
            rc, out = lib.sh([lib.DLNET, "run-script", noop, "a", "b"], timeout=60)
            rep.check(k, rc == 0 and "noop ['a', 'b']" in out, out[-200:])
            continue
        if top == "dlnet":
            args = ["--version"] if k.endswith("--version") else ["--help"]
        else:
            args = argv_for(k, meta, inv)
        rc, out = lib.sh([lib.DLNET, *args], timeout=120)
        if (
            rc == 2 and "error: argument" in out and "x" in args
        ):  # a validated text option: try shapes
            for alt in ("5s", "1", "a.csv", "1,2"):
                rc, out = lib.sh([lib.DLNET, *[alt if a == "x" else a for a in args]], timeout=120)
                if rc == 0:
                    break
        good = rc == 0 and (("usage:" in out) or k.endswith("--version")) and lib.TRACE not in out
        rep.check(k, good, f"rc={rc} {out.strip()[-200:]!r}")
    return rep.done()


if __name__ == "__main__":
    sys.exit(main())
