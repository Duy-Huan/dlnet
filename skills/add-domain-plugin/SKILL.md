---
name: add-domain-plugin
description: Add a new data-type plugin (image, timeseries, ...) to DLNet following the DomainPlugin interface.
triggers: plugin, domain, detect, prepare, loader, new data type
---
# Add a domain plugin

Reference examples: `dlnet/plugins/tabular.py` (simple), `dlnet/plugins/arrays.py` + `dlnet/array_data.py` + `dlnet/array_lib.py` (images and time series, two plugins sharing one base class), `dlnet/plugins/hsi.py` + `dlnet/hsi_data.py` + `dlnet/hsi_lib.py` (complete). Interface: `dlnet/plugins/__init__.py`.

1. Read `agent.md` §14.1 and the `evaluate-honestly` skill (the data split determines the reliability of every result).
2. Write `dlnet/<x>_data.py` (loader, split, build the data dict) and `dlnet/<x>_lib.py` (model library, depends only on torch). These two files are **copied verbatim into every exported package**, so they import nothing from the rest of `dlnet`.
3. Write `dlnet/plugins/<x>.py` inheriting `DomainPlugin`: `name`, `model_file`, `extra_files`, `train_template`, `test_template`, `metric_keys`, `add_arguments`, `detect` (returns a 0-1 score), `prepare`, `profile`, `generate`, `build_model`, `reference`, `data_config`.
4. Register it in `_registry()`.
5. `prepare` returns a data dict with `Xtr/Xva/Xte`, `ytr/yva/yte`, `y_raw`, `Xnp`, `in_dim`, `out_dim`, `task`, `primary`, `info`. Every fit step (normalization, PCA) uses the train set only.
6. `reference` must include a classical baseline with **the same input information** as the deep model (e.g. HSI: both spectrum and spectrum+spatial).
7. `generate` must drop configurations that cannot be built (catch `RuntimeError`/`ValueError`) and apply the parameter budget. State explicitly if the budget is heuristic.
8. Tests in `tests/test_<x>.py`: loader roundtrip, no-split-leakage check, every model family forwards with the right shape, one small end-to-end run. Heavy tests use `pytest.importorskip("torch")`.
9. Run `ruff check .` and `python3 -m pytest -q`, update `agent.md` §14 and `README.md`, then follow the `git-dev-main` skill.
10. Two plugins accepting the same file extension (e.g. `.npz`): `detect` must open the file and look at array names / dimensions, returning a higher score than the generic plugin (HSI returns 0.9 for every `.npz`). Add a router test that tells the file types apart (`tests/test_arrays.py::test_router_tells_images_series_and_hsi_apart`).
11. CLI options with the same name in different plugins cause an argparse error: register once, catch `argparse.ArgumentError` in the other plugin, and read with `getattr(args, ..., None)`.
12. A new data kind (not a homogeneous tensor): add the kind to the zoo's `KINDS`, a way to build the probe tensor (`core.probe`), data in `array_data.py` (including `build_any` so the exported `train.py` rebuilds it correctly), ops, family recipes, presets and a sampler; examples: `graph`, `ids`, `reconstruction` (tests/test_graph_ids.py, tests/test_reconstruction.py). The exported package's tests must create inputs of the right kind themselves (ids are integers, graphs have a symmetric adjacency matrix).
