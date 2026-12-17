"""Regenerate `examples/INDEX.md`, `example.ipynb` files, and `dlnet/examples_pkg/`.

python scripts/gen_examples.py          # write
python scripts/gen_examples.py --check  # exit 1 if stale
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dlnet.notebook.catalog import (
    check_packaged_stale,
    discover_notebook_examples,
    generate_index_md,
    sync_packaged_examples,
)
from dlnet.notebook.sync import render_ipynb_from_percent

EXAMPLES = ROOT / "examples"
PKG_EXAMPLES = ROOT / "dlnet" / "examples_pkg"


def main(argv: list[str] | None = None) -> int:
    check = "--check" in (argv if argv is not None else sys.argv[1:])
    expected_index = generate_index_md(EXAMPLES)
    index_path = EXAMPLES / "INDEX.md"

    if check:
        stale: list[str] = []
        if not index_path.is_file() or index_path.read_text(encoding="utf-8") != expected_index:
            stale.append("examples/INDEX.md out of date")
        for ex in discover_notebook_examples(EXAMPLES, source="repo"):
            nb_path = ex.path / "example.ipynb"
            expected_nb = (
                json.dumps(
                    render_ipynb_from_percent((ex.path / "example.py").read_text(encoding="utf-8")),
                    indent=1,
                    ensure_ascii=False,
                )
                + "\n"
            )
            if not nb_path.is_file() or nb_path.read_text(encoding="utf-8") != expected_nb:
                stale.append(f"examples/{ex.id}/example.ipynb out of date")
        stale.extend(check_packaged_stale(EXAMPLES, PKG_EXAMPLES))
        if stale:
            for s in stale:
                print(f"[gen_examples] {s}", file=sys.stderr)
            return 1
        return 0

    for ex in discover_notebook_examples(EXAMPLES, source="repo"):
        nb_dict = render_ipynb_from_percent((ex.path / "example.py").read_text(encoding="utf-8"))
        (ex.path / "example.ipynb").write_text(
            json.dumps(nb_dict, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    index_path.write_text(expected_index, encoding="utf-8")
    sync_packaged_examples(EXAMPLES, PKG_EXAMPLES)
    print(f"[gen_examples] wrote {index_path} and synced {PKG_EXAMPLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
