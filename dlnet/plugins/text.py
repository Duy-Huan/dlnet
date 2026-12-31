"""Text plugin: token ids or raw text read character by character, split by DOCUMENT
(upgrade/v2.8.0.md, Tier 2).

File: `.npz` with `text` (N,) strings OR `tokens` (N, L) integer ids (0 = padding), `y` (N), and
optionally `document` (N): the document each row was cut from (a long text split into passages).
Raw text is tokenized with a character vocabulary built from the TRAINING documents only (no
tokenizer dependency, nothing downloaded); unseen characters map to UNK. Rows of one document never
straddle train, validation and test. The zoo sees `ids` (one field per position) and every family
starts with the shared `embed_tokens` table. The classical baselines read the bag of tokens.
"""

from __future__ import annotations

import argparse

import numpy as np

from .. import array_data
from ..zoo import families as recipes
from . import pick_task
from .arrays import TRAIN_PY
from .grouped import GroupedPlugin

TEXT_TRAIN_PY = TRAIN_PY.replace(
    'data = array_data.build_any(X, y, cfg["data"]["kind"], cfg["task"], seed=cfg["split_seed"], groups=groups)',
    'data = array_data.build_text(X, y, cfg["task"], seed=cfg["split_seed"], groups=groups, max_len=cfg["data"]["max_len"])',
).replace("Usage:\n    python train.py", "Usage (text or token ids):\n    python train.py", 1)
assert "build_text" in TEXT_TRAIN_PY


class TextPlugin(GroupedPlugin):
    """Text classification or regression on documents, split by document."""

    name = kind = "text"
    domain = "text"
    families = recipes.TEXT
    split_unit = "document"
    x_key, group_key, unit = "text", "document", "document"
    train_template = TEXT_TRAIN_PY
    default_max_len = 128

    def add_arguments(self, parser):
        super().add_arguments(parser)
        try:
            parser.add_argument(
                "--max-len", type=int, default=self.default_max_len,
                help="[text] characters (or token ids) kept per document; shorter ones are padded",
            )  # fmt: skip
        except argparse.ArgumentError:
            pass

    def zoo_input(self, data):
        return "ids", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            with np.load(path) as z:
                x = next((z[k] for k in ("text", "tokens") if k in z.files), None)
                ok = x is not None and "y" in z.files
                ok = ok and (
                    (x.dtype.kind in "US" and x.ndim == 1) or (x.dtype.kind in "iu" and x.ndim == 2)
                )
        except (OSError, ValueError):
            return 0.0
        return 0.97 if ok else 0.0

    def prepare(self, args):
        import zipfile

        from ..cli_util import EXIT_DATA, CliError, command_line

        if not zipfile.is_zipfile(args.data):
            raise CliError(
                f"{args.data!r} is not a .npz file; convert a CSV with text and labels using: "
                + command_line("dlnet", "import", str(args.data), "--as", "text"),
                EXIT_DATA,
                error_id="E-DATA-UNUSABLE",
            )
        keys = self._files(args.data)[0]
        x_key = getattr(args, "x_key", None) or ("text" if "text" in keys else "tokens")
        y_key = getattr(args, "y_key", None)
        asked_key = getattr(args, "group_key", None)
        g_key = asked_key or self.group_key
        X, y = array_data.load(args.data, x_key, y_key)
        groups = array_data.load_groups(args.data, g_key) if (asked_key or g_key in keys) else None
        warns = []
        if groups is None:
            warns.append(
                "no `document` array in the file: every row is treated as its own document, so "
                "passages of one document may straddle train and test and the scores are "
                "optimistic. Give the document id of each row."
            )
            g_key = None
        task, notes = pick_task(y, args, labels=True)
        max_len = getattr(args, "max_len", self.default_max_len)
        d = array_data.build_text(X, y, task, seed=args.seed, groups=groups, max_len=max_len)
        d["warnings"] = warns + notes
        d["keys"] = {"x_key": x_key, "y_key": y_key or "y", "group_key": g_key}
        d["max_len"] = d["preprocess"]["max_len"]
        return d

    def data_config(self, data):
        return {
            "kind": self.kind,
            "shape": data["shape"],
            "max_len": data["max_len"],
            **data["keys"],
        }
