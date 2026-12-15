---
name: add-model-family
description: Add a model family or module (including tensor decomposition) to a plugin's library.
triggers: model, family, library, module, tensor, Tucker, TT, low-rank, SPACE
---
# Add a model family

1. Identify **which axis** of paper 2302.11529 the module implements (computation / routing / aggregation / training) and record it in the docstring. If it relies on another paper, check it in `ref/` and record its name.
2. Add a recipe (a `config -> spec` function) to `dlnet/zoo/families.py` and the family name to the domain's list; new modules go into the zoo (`dlnet/zoo/ops_*.py`, skill `module-zoo`). The files `library.py`/`array_lib.py`/`hsi_lib.py`/`blocks.py` have been removed.
3. When rebuilding a well-known network from memory, state "not cross-checked against the original code" in the docstring. Do not call it an official reproduction.
4. Add the search space to the plugin's `SPACE` (moderately wide, discrete values). Training hyperparameters live in `TRAIN`.
5. For tensor modules: the two branches need a fair comparison against the dense version (same width, fewer parameters). Existing variants: `TTLinear`, `LowRankLinear`, `TuckerConv`.
6. Cost model v0 counts the parameters of the instantiated model (`count_params`). Configurations with shape errors must be dropped instead of crashing the generation loop.
7. Tests: forward with the right shape at batch 2, backward runs, the compressed variant has fewer parameters than the dense one.
8. HSI: prefer adding a **block** to the registry over writing a separate model: `@register(kind, name)` on a subclass of `Block` in `hsi_lib.py`, implement `features(...)` (static shape inference, `raise ValueError` on invalid input). The block automatically appears in the `composed` family; for a preset family, add a line to `PRESETS` and `SPACE`. The test `test_static_shape_inference_matches_the_built_blocks` checks the new block automatically.
9. Update `agent.md` §13 (registry / block catalog) and follow the `git-dev-main` skill.
10. Blocks shared across plugins (backbone, decoder, attention, routing) go in `dlnet/blocks.py` with the `@catalog(kind, name, source)` decorator; the plugin copies `blocks.py` into the package via `extra_files`, and the library file imports with `try: from . import blocks / except ImportError: import blocks`.
11. Taking blocks from an external repo: check the license first. With no license, **do not copy code**, only reimplement from the method. Record the repo, commit, license and what was changed in `THIRD_PARTY.md`.
12. New modules for multiple plugins now go into the `dlnet/zoo` zoo (skill `module-zoo`), no longer into each `*_lib.py`; old families in `library.py`/`array_lib.py`/`hsi_lib.py` are kept only for compatibility.
