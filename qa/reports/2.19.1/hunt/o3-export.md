# Hunt o3-export: exported packages, inference, the design pipeline (DLNet 2.19.1)

16 findings: 2 critical, 5 high, 5 medium, 4 low. Everything ran in `localhost/dlnet-dev` (CPU).
Tests: `qa/reports/2.19.1/hunt/test_o3-export.py`, function `test_NN_*` for finding NN. All fail on
the current code, each on the assertion or the exception of its bug:

```
$ python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o3-export.py
17 failed in 37.85s
```

(16 functions; `test_07` runs twice, for `gan` and `unfold`.) Paths such as `d.npz` below stand for
small synthetic files; the tests build them.

## o3-export-01: `inference.load` of a second package uses the network of the first one
Severity: critical (silently wrong predictions; only when the two networks have the same weight shapes)
Affected: `dlnet/inference.py` (`load`), line 27
Impact: comparing top1 with top2 in one notebook or service gives wrong predictions for top2, with no message. With different shapes, the second load fails.
Reproduction: `test_01`; two `realmlp` packages that differ only in the activation (selu, mish), both trained with their own `train.py`, then in one Python: `inference.load(top1); inference.load(top2)`.
Actual: in the longer run of this hunt, top2 had accuracy 0.9467 when loaded alone and 0.7667 when loaded after top1; 78 of 300 predictions differed. Two packages of width 64 and 128: `size mismatch for body.0.layers.0.bias ...` on the second load.
Expected: `load(pkg_dir)` takes a folder, its docstring says it returns the model of that package, and its comment says "the package's own model.py"; `doc/user-guide.md` line 468 shows `inference.load("dlnet_out/top1_resnet")` from Python.
Root cause: `from model import build_model` returns whatever is in `sys.modules["model"]` or first on `sys.path`; `pkg_dir` is not used for it.
Suggested fix: load `pkg / "model.py"` with `importlib.util.spec_from_file_location` under a name unique to the folder. The other bare imports of a package (`core`, `hsi_data`, `hsi_sr_data`, `diffusion`) resolve the same way and matter when packages come from different DLNet versions.

## o3-export-02: a new run into the same `--out` deletes user files named `top<digit>*_*`
Severity: critical (data loss; only for names that match the pattern)
Affected: `dlnet/export.py` (`_clear_old`), line 298
Impact: `top10_genes.csv` or an analysis folder `top1_my_analysis/` kept beside the packages is deleted without a question or a message.
Reproduction: `test_02`; design into `o`, add the two names above and `notes.txt`, design into `o` again.
Actual: `top10_genes.csv` and `top1_my_analysis/` are gone; `notes.txt` is kept.
Expected: the docstring: "Remove only what a previous DLNet run wrote, never foreign files".
Root cause: ownership is decided by the glob `top[0-9]*_*`, for files as well as folders.
Suggested fix: remove only the package folders the old `leaderboard.json` lists, or folders that hold DLNet's `config.yaml` and `model.py`; never a plain file. `gan` and `unfold` use the same function through `_prepare_out_dir`.

## o3-export-03: `design --seeds N` crashes when the proxy stage ran out of time after N candidates
Severity: high
Affected: `dlnet/design_run.py` (`_select_seeds`), lines 552-556
Impact: the design ends in a traceback with no result. It depends on machine speed, so it looks random.
Reproduction: seen in 2 of 12 real designs with `--budget 25s --seeds 8 --zoo 6 --per-family 1` (a forecasting and a graph dataset). `test_03` makes it certain: the third proxy call is slowed past the 10 % limit, with `--seeds 3 --seed-order random` so that the kept candidates differ from the scored ones.
Actual: `File "/src/dlnet/design_run.py", line 555, in _select_seeds` / `KeyError: 140566272061760`
Expected: a stage that stops early by design (`_score_proxies`: "At most 10% of the budget") must not break the next one. The same data without `--seeds` finished.
Root cause: `len(zc) == len(cands)` is meant as "every candidate was scored", but `cands` is by then the reduced list; N scored candidates of the full pool are not the N kept ones.
Suggested fix: `all(id(c) in zc for c in cands)`. `use_px` just above compares with the full pool and is correct.

## o3-export-04: the graph of `predict.py --export model.pt2` accepts only the batch size of the example
Severity: high
Affected: `dlnet/inference.py` (`export`), line 324
Impact: the deployment graph fails on 1 or 5 samples. It is fixed to the example batch, which was 2 rows in most packages.
Reproduction: `test_04`; or `predict.py --data d --export model.pt2`, then `torch.export.load("model.pt2").module()(x)` with 1, 2 and 5 rows.
Actual: `AssertionError: Guard failed: x.size()[0] == 2` for 1 and 5 rows; exact agreement for 2 rows. Seen with tabular, image, volume, audio, HSI and SR packages. The `.ts` export accepts 5 rows.
Expected: `doc/user-guide.md` line 465 calls it the "deployment graph"; the sibling `.ts` format works with any batch.
Root cause: `torch.export.export(model, (sample,))` without `dynamic_shapes`.
Suggested fix: declare dimension 0 dynamic, fall back to the fixed form with a printed warning for networks that cannot be exported that way, and check the graph with another batch size. The ONNX branch was not run (see "Not covered").

## o3-export-05: `dlnet standalone PKG` leaves a stale manifest, so DLNet then refuses the package
Severity: high
Affected: `dlnet/standalone.py` (`convert`), line 513; called from `dlnet/cli.py` line 634
Impact: after the documented command (`doc/user-guide.md` line 456) `manifest.verify` rejects the package as tampered with.
Reproduction: `test_05`; `dlnet standalone o/top1_realmlp`, then `manifest.problems(pkg)`.
Actual: exit code 0, then `model.py was modified`; for a package in the old layout also one `zoo/... is missing` per removed file (56 more entries in the test).
Expected: a package DLNet itself rewrote stays valid. `study.py` line 159 seals again after its own changes; BUG-092 was the same kind of fault.
Root cause: `convert` rewrites `model.py` and removes `zoo/` but never calls `manifest.seal`.
Suggested fix: check the manifest before converting (do not seal foreign changes), convert, then `manifest.seal(pkg)`.

## o3-export-06: `--task fusion` ignores `--max-params`, `--max-flops` and `--max-vram`
Severity: high
Affected: `dlnet/design_run.py` (`_apply_cost_model`), line 187; `dlnet/plugins/hsi_sr.py` (`zoo_input`), lines 306-308
Impact: a user with a hard size limit gets a larger model, exit code 0 and no message.
Reproduction: `test_06`; `dlnet design --data c.npy --plugin hsi_sr --task fusion --max-params 100 --max-flops 10 ...`
Actual: exit code 0 and a model of 2,184 parameters (2,328 in the test). The leaderboard shows "-" for MFLOPs and MB.
Expected: plain super-resolution with `--max-params 100` stops with `E-NO-CANDIDATE-LIMITS`.
Root cause: fusion returns `None` from `zoo_input` because the free grammar does not support it; `_apply_cost_model` reads `None` as "no cost model" and returns every candidate. `_select_seeds` (line 529) also skips `--extra-specs` for that reason: `--task fusion --extra-specs missing.json` ended with exit code 0 and no message.
Suggested fix: apply `--max-params` from the parameter count, which is always known; measure FLOPs/VRAM on the real fusion input or refuse those limits; refuse or announce `--extra-specs`. Check any other plugin whose `zoo_input` can return `None`.

## o3-export-07: a failed write in `gan` / `unfold` destroys the previous result
Severity: high
Affected: `dlnet/gan_run.py` line 256, `dlnet/unfold_run.py` line 157 (`export._prepare_out_dir`); message in `dlnet/errors.py` line 101
Impact: the old leaderboard and packages are lost, half-written packages remain, and the next run refuses the folder.
Reproduction: real case: `dlnet gan` into a 6 MB tmpfs that is almost full, over an older result. `test_07` raises `ENOSPC` from `shutil.copy` for both commands.
Actual: `dlnet: error: cannot write (/src/dlnet/gan_data.py): No space left on device / next: ... nothing half-written is left behind.`, but `top1_dcgan` and `top2_dcgan` remain without `leaderboard.json`. After freeing space: `--out /small/g is not empty and does not look like a DLNet output`.
Expected: what the message says, and what `design` does (`_prepare_tmp_dir` + `_publish`: the old output stays until the new one is complete).
Root cause: both exporters delete first and write straight into `--out`.
Suggested fix: use `_prepare_tmp_dir` / `_publish` in both. The message also names the source file that was copied instead of the target folder.

## o3-export-08: `predict.py` of an SR package trained with `--cube-key` refuses a `.npy` cube
Severity: medium
Affected: `dlnet/inference.py` (`prepare_input`), line 181; same pattern at line 203 (HSI)
Impact: the command of the user guide fails for a package designed from an `.npz` with a named array.
Reproduction: `test_08`; design with `--cube-key a`, then `python predict.py --data lr.npy`.
Actual: `lr.npy: array 'a' not found (has ['array'])`
Expected: `doc/user-guide.md` line 137 shows `predict.py --data low_res_cube.npy`; a `.npy` has one unnamed array.
Root cause: the training key is applied to a file format without names.
Suggested fix: ignore the key for `.npy`. Related: an HSI package given an `.npz` with two cubes says "pass --cube-key", an option `predict.py` does not have; `plugins/hsi.py` `data_config` should store `cube_key` and `predict.py` should accept it.

## o3-export-09: `dlnet gan` ends in a traceback for images that are not square
Severity: medium
Affected: `dlnet/gan_run.py`, line 167; the error appears in `dlnet/gan_data.py` (`mmd2`), line 44
Impact: a data shape the documentation allows cannot be used, and the message does not say why.
Reproduction: `test_09`; `dlnet gan --data d.npz` with `X` of shape (40, 16, 8).
Actual: `RuntimeError: Sizes of tensors must match except in dimension 0. Expected size 256 but got size 128`
Expected: `doc/user-guide.md` line 518 asks for "images of one size (X of shape N, H, W or N, H, W, C)": either it works, or a one-line refusal before training.
Root cause: `size = shape[2]` is used for height and width.
Suggested fix: refuse H != W in the GAN data loader and document it, or carry (H, W) through the generator and discriminator.

## o3-export-10: GAN and unfolding packages only work from inside their own folder
Severity: medium
Affected: `dlnet/gan_run.py` lines 51, 62, 74, 79 and its test export (no `tests/conftest.py`); `dlnet/unfold_run.py` line 33
Impact: `python <package>/train.py`, `python <package>/sample.py` and `pytest <package>/tests` fail from any other folder.
Reproduction: `test_10`.
Actual: `FileNotFoundError: ... 'config.yaml'` for the scripts; the GAN tests end with pytest exit code 2 (collection error). Unfolding tests pass.
Expected: `doc/user-guide.md` line 297: "The commands run from any folder"; the BUG-027 record says every exported package gets `conftest.py`.
Root cause: paths relative to the current folder; `TESTS_CONFTEST` is written by `export.py` and `unfold_run.py` only.
Suggested fix: `HERE = Path(__file__).parent` in the three templates, and write `TESTS_CONFTEST` in the GAN exporter.

## o3-export-11: `unfold --seeds 1` declares a win over the iterative solver
Severity: medium
Affected: `dlnet/unfold_run.py`, lines 145 and 182
Impact: a margin that one lucky seed can produce is reported as `beats_iterative: true`.
Reproduction: `test_11`; `dlnet unfold --data u.npz --layers 2 --epochs 5 --seeds 1`.
Actual: -1.91 ± 0.00 dB against -1.87 dB gives `beats_iterative: true` and `beats_iterative_at_every_K: true`.
Expected: `skills/evaluate-honestly`: one run is "indicative, single seed" and no win is declared.
Root cause: the test is `mean + std < baseline`, and the std of one seed is 0.
Suggested fix: require at least 2 seeds for a win and write "indicative, single seed". `gan_run.py` line 278 has the same formula (read, a single-seed GAN win was not observed).

## o3-export-12: `--cv-splits N` on a forecasting series counts one split N times
Severity: medium
Affected: `dlnet/design_run.py` (`_build_folds`), lines 119-141; `dlnet/array_data.py` (`build_forecast`), line 563
Impact: time is spent on identical folds, the leaderboard says the std "includes split-to-split noise", and the verdict becomes "Inconclusive" because "some test rows were used", which is false here.
Reproduction: `test_12`; a series of 600 samples, 2 splits.
Actual: the validation windows of both folds are equal and the folds are flagged optimistic (`(True, True)`).
Expected: the split is by time order (docstring of `build_forecast`), so either one split and a clear message, or real rolling-origin splits.
Root cause: `seed` does not influence the split, and `_build_folds` treats "did not use the fixed test set" as "test rows leaked".
Suggested fix: refuse or ignore `--cv-splits > 1` for time-ordered data with a message, or implement rolling origins with one common test segment.

## o3-export-13: tracebacks for plausible wrong option values
Severity: low
Affected: `dlnet/objectives.py` (`parse_target`) line 178; `dlnet/design_run.py` (`_add_extra_specs`) line 473; `dlnet/export.py` (`check_out_dir`) line 285
Impact: the user sees a Python traceback instead of the usual one-line error with a next step.
Reproduction: `test_13`; `--target-cost abc`, `--extra-specs` with broken JSON, `--extra-specs` with a JSON object instead of a list, `--out` that is an existing file.
Actual: `ValueError`, `JSONDecodeError`, `AttributeError`, `NotADirectoryError`.
Expected: a `CliError`, as `--topk 0`, `--rungs abc` and a missing `--extra-specs` file already give.
Root cause: no check of these values; the first two options are read only at seed selection.
Suggested fix: validate all of them before the data is loaded. `gan --out <file>` raises the same `NotADirectoryError`.

## o3-export-14: the trial report calls a tiny regression gap "tuned to the validation split"
Severity: low
Affected: `dlnet/report.py` (`observations`), line 115
Impact: a wrong warning in the report of regression trials.
Reproduction: `test_14`; a trial with RMSE 233.7 (validation) and 234.1 (test).
Actual: "Validation -233.7 and test -234.1 differ by more than 0.05: the split is small or the model is tuned to the validation split; trust the test score."
Expected: a gap of 0.2 % is not a warning; 0.05 only makes sense for scores between 0 and 1.
Root cause: one absolute threshold for every metric.
Suggested fix: a relative threshold for RMSE/MSE, or `search.sampling_noise`.

## o3-export-15: `profile.json` says there is no noise formula for metrics that have one
Severity: low
Affected: `dlnet/problem_spec.py` (`_noise`), lines 17-40
Impact: `problem_spec.noise_estimate` contradicts the function DLNet uses for sampling noise.
Reproduction: `test_15`; metrics `auroc` and `f1_macro`.
Actual: `val_sampling_noise: null`, "no noise formula for the metric 'auroc'", while `search.sampling_noise` returned 0.0474 for the same case.
Expected: the same coverage as `search.sampling_noise`, extended by BUG-109.
Root cause: the tuple `ABSOLUTE` was not extended with it.
Suggested fix: add `f1_macro`, `auroc` and `average_precision`, or ask `sampling_noise` directly.

## o3-export-16: `predict.py --steps` of a diffusion package is not checked
Severity: low
Affected: `dlnet/inference.py` (`diffusion_steps`), line 228
Impact: `--steps 0` silently samples with the designed number of steps; -1 and 5000 give a traceback.
Reproduction: `test_16` (it fails on the value 0); `python predict.py --data lr.npy --steps 0`.
Actual: 0 becomes 5 without a message; -1 and 5000 end in a `ValueError` traceback.
Expected: a one-line error that names the allowed range.
Root cause: `int(steps or settings["steps"])` treats 0 as "not given", and nothing checks the range.
Suggested fix: `steps is None` for the default, then a range check that raises `SystemExit`.

## Checked and fine
- BUG-110 is the only part of the last fix round in these files (`inference.py`, feature check before normalisation): correct, and the graph package predicts.
- Designs finished for tabular (classification, regression, two targets), image (classification, regression, multilabel), time series, forecasting, text, tokens, graph, point set, segmentation, reconstruction, anomaly, recommender ids, volume, audio, HSI, SR, fusion and diffusion; `gan` and `unfold` too.
- Packages copied to a path with spaces and Vietnamese letters, without `dlnet` on the path: no failing test, `train.py` or `predict.py` in the logs I read, apart from the findings above (I did not read every line of every log).
- For the array kinds checked, `prepare_input` gives the rows of the trainer and `predict` agrees with it (difference 0.0).
- `--final-share`: the test accuracy 0.95 was reproduced by the package's `train.py`.
- Diffusion and fusion packages: tests, train and predict pass. Unfolding `train.py` reproduced -2.69 dB.
- `--topk 0`, `--rungs abc`, a missing `--extra-specs` file and `--per-family 0 --zoo 0` give clean messages.
- Read without finding a bug: `handover.py`, `manifest.py`, `reference.py`, `generate.py`, the formulas of `diffusion.py`.

## Not reproduced
- A single-seed GAN win (finding 11): same formula, but no run produced one.
- `unfold` on a really full disk: only the simulated error of `test_07` was run.
- `gan_run.py` lists candidates in `top_k` that may have no package folder; seen in the code only.
- `build_forecast` scales all channels of the target with one mean and std, which may weigh channels of different units unevenly; noticed only.

## Not covered
- CUDA GPU, Windows, the video plugin, `.mat` files, `handover.py` in a frozen program.
- ONNX export: `onnx` / `onnxscript` are not in the image.
