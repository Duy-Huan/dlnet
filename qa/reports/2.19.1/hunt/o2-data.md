# Bug hunt on DLNet 2.19.1: data loading, splits and domain plugins (`o2-data`)

19 findings: 2 critical, 2 high, 10 medium, 5 low. Every one was reproduced in `localhost/dlnet-dev`.
Tests: `test_o2-data.py`, one function per finding (some with several cases). Run:

    python -m pytest -q -p no:cacheprovider qa/reports/2.19.1/hunt/test_o2-data.py
    31 failed in 5.70s

The failing line of each test was read: each is red for the reason given here. "Reproduction: test NN" means
that function; the numbers under "Actual" come from it or from the script or command that is described.

## o2-data-01: forecasting of several channels fails when the channels have different levels
Severity: critical
Affected: dlnet/array_data.py (`build_forecast`), line 599
Impact: with a series such as temperature + pressure, every network forecasts much worse than it can, while the
references are unaffected. The user concludes that networks do not work on the data. Exported packages do the same.
Reproduction: test 01. By command: a (1200, 2) `series` of two noisy daily waves (amplitude 5); then the same
file with 1000 added to channel 2:
`dlnet design --data f.npz --lookback 24 --horizon 6 --budget 150ep --per-family 1 --zoo 0 --topk 1`
Actual: validation RMSE of the top-1 0.492 without the offset, 1.561 with it; ridge 0.491 both times. Training
three networks for 12 epochs each:

| offset of channel 2 | std of the network's targets | tcn | gru | dlinear | ridge |
|---|---|---|---|---|---|
| 0 | 0.99 | 0.586 | 0.508 | 0.667 | 0.491 |
| 1000 | 0.007 | 10.7 | 7.1 | 10.5 | 0.491 |
| 100000 | 0.00007 | 1055 | 621 | 888 | 0.492 |

Expected: adding a constant to a channel changes nothing. The inputs are standardised per channel, and the
multi-output siblings (`build`, `_finish`, `core.prepare`) standardise every target on its own.
Root cause: `y_mean` / `y_std` are one mean and one std over all channels, so the std measures the distance
between the channels. BUG-106 changed this line (`spread(..., axis=None)`) and kept the pooling.
Suggested fix: per-channel mean and std of the training segment, repeated H times (length H * C, row-major).
`inference.predict` already multiplies and adds vectors.

## o2-data-02: point clouds in map coordinates lose their shape
Severity: critical
Affected: dlnet/array_data.py (`build_points`), line 422 and following (cast to float32, then line 441)
Impact: lidar or survey tiles in UTM coordinates train on almost constant inputs; accuracy falls to chance with no
warning.
Reproduction: test 02; and 200 sets of 128 points, 6 m wide, class = ring or disc, once centred at 0 and once
at (500000, 4600000, 100), three networks for 20 epochs.
Actual: the training std of the coordinates is (85.3, 66.0, 0.099) instead of (1.84, 1.83, 0.099), and y has 13
distinct values instead of 15356. Validation accuracy: deepsets 1.00 -> 0.53, pointnet 0.75 -> 0.43,
set_transformer 0.65 -> 0.50, logistic regression 1.00 -> 0.40.
Expected: the same inputs up to rounding; a table with such a column at least gets a warning (`load_csv`).
Root cause: two steps. `np.asarray(X, float32)` before centring leaves steps of 0.5 m at 4.6e6, and the
float32 mean over (N, P) is a running sum that is far off (see 08).
Suggested fix: compute mean and std in float64 on the original array, subtract, then cast to float32. The same cast
comes first in `to_channels_first`, `build_forecast` and `build_graph`. `inference._numbers` must follow, or
`predict.py` will not match the training.

## o2-data-03: `--group-key` is accepted and ignored for images, series and graphs
Severity: high
Affected: dlnet/plugins/arrays.py (`ArrayPlugin.prepare`, line 297, and the graph, recsys, segmentation,
reconstruction and anomaly plugins)
Impact: a user who asks for a split by patient gets a random split: samples of one patient sit in training and
test, and the scores are optimistic. Nothing says so.
Reproduction: test 03; `dlnet design --data grp.npz --group-key patient` (`X` (120, 8, 8, 1), `y`, `patient`,
4 images per patient).
Actual: exit 0, no message about groups. `--group-key nonexist` also ends with exit 0.
Expected: the split keeps the groups whole, or the option is refused. The grouped plugins do the first and refuse
an unknown key. The help text says `[audio] ...`, but an option that protects against leakage must not vanish.
Root cause: one parser holds the options of all plugins, and no plugin looks at the options of the others.
Suggested fix: honour the key in `ArrayPlugin` (`split_by_groups` exists, and the exported `train.py` already has
`--group-key`), or raise `E-OPTION-VALUE`.

## o2-data-04: `--degrade gauss` shifts the low-resolution image by half a pixel for even scales
Severity: high
Affected: dlnet/hsi_sr_data.py (`degrade`), line 148
Impact: at scales 2 (the default) and 4 all interpolation references are scored on a shifted image, so a network
beats them by learning the shift. The upsampled input of a fusion is out of register with its MSI in the same way.
Reproduction: test 04 (a linear ramp); and a smooth synthetic cube at x2.
Actual: shift after bicubic upsampling: gauss x2 0.50 pixels, x4 0.50, x3 0.00; bicubic x2, x3, x4 0.00. PSNR of
the bicubic reference on the smooth cube at x2: 31.5 dB; registered (averaged over the half pixel): 39.6 dB.
Expected: the reference sees a registered image, as with `bicubic` and with odd scales.
Root cause: an odd kernel centred on pixel `scale // 2`. The centre of a block of 2 lies at 0.5, and `upsample`
(`align_corners=False`) places the sample there.
Note: "keep every s-th pixel" is documented and used in papers; what is wrong is comparing it with an unshifted
interpolation.
Suggested fix: an even-sized kernel centred on the block for even scales, or shift the references back.

## o2-data-05: a graph file without `A` trains on node features taken for the adjacency
Severity: medium
Affected: dlnet/array_data.py (`load` line 32, `build_graph` line 279)
Impact: a meaningless graph model, without a message, when the adjacency has another name (`adj`) or is missing.
`predict.py` then fails because `A` is not there.
Reproduction: test 05; `X` (120, 6, 16), `adj` (120, 6, 6), `y`, `dlnet design --data f.npz --plugin graph`
Actual: exit 0, `[load] task=classification features=10`: the last 6 of 16 features became the adjacency.
Expected: "array 'A' not found"; doc/user-guide.md section 3 requires `A` (G, N, N).
Root cause: `load` appends `A` only when it is there with the right shape; `build_graph` checks only F > N.
Suggested fix: `GraphClassificationPlugin.prepare` and the exported `train.py` require `A` with the right shape.

## o2-data-06: `--y-key labels` without `--plugin` trains an autoencoder
Severity: medium
Affected: dlnet/plugins/__init__.py (`route`, line 214), dlnet/plugins/arrays.py (`ImageReconstructionPlugin.detect`)
Impact: the user names the labels and gets a reconstruction design that never reads them.
Reproduction: test 06; `X` (120, 8, 8, 1) and `labels`: `dlnet design --data labels.npz --y-key labels`
Actual: exit 0, `[plugin] image_reconstruction`, `task=reconstruction`, no warning about the option.
Expected: a classification, or a message to add `--plugin`. The guide says to use the keys with `--plugin`, but other
files without `X` / `y` get exactly that message.
Root cause: the router sees only the path, and "X without y" counts as label-free at confidence 0.95.
Suggested fix: refuse `--y-key` in the reconstruction plugin; also name the unused arrays of the file in a warning.

## o2-data-07: channels-first audio and point sets get no question (BUG-093 fixed for some kinds only)
Severity: medium
Affected: dlnet/array_data.py (`layout_note`, line 88)
Impact: the usual PyTorch layouts, audio (N, C, T) and points (N, 3, P), are read as 1 time step with 16000
channels and as 3 points with P coordinates. The design is worthless and nothing shows it.
Reproduction: test 07
Actual: audio (100, 1, 400) -> shape [400, 1], no warnings; points (100, 3, 256) -> [3, 256], no warnings. The same
array as `timeseries` gives "save X.transpose(0, 2, 1)".
Expected: the same question as for the other kinds.
Root cause: the `names` table has no `audio` and no `pointset`. Point sets keep D last in `shape`, so they need their
own rule (D > P).
Suggested fix: add both kinds.

## o2-data-08: mean and std of long series and tables are wrong (float32 running sum)
Severity: medium
Affected: dlnet/array_data.py (`build_forecast`, `build_points`); also dlnet/core.py (`prepare` line 397, `spread`),
outside this area
Impact: from about 100000 rows on, a column with a large level (pressure in Pa, a year, an ID-like code) is no
longer standardised.
Reproduction: test 08; `core.prepare` and `build_forecast` on 101325 + 100 * N(0, 1), two columns.
Actual: true std 100. `core.prepare`: 104.5 at 200000 rows, 390.9 at a million, where the inputs have mean -0.97 and
std 0.26. `build_forecast`: 104.5 at 200000 samples, 125.9 at 400000.
Expected: mean about 0 and std about 1; the warning of `load_csv` starts only at std < 1e-5 * mean.
Root cause: `mean(0)` of a C-ordered float32 (T, C) array adds row by row in float32; numpy's pairwise summation
works only along the contiguous axis. The std inherits the wrong mean.
Suggested fix: `dtype=np.float64` in every `mean` / `std` of the training statistics, best in one helper beside
`core.spread`. Images and (N, T, C) series were measured and are fine.

## o2-data-09: the ranking metric depends on the code of a missing class
Severity: medium
Affected: dlnet/array_data.py (`build` line 180, `_finish` line 476); same line in dlnet/core.py (`prepare`)
Impact: the same data with renumbered classes is ranked by accuracy or by balanced accuracy.
Reproduction: test 09: 60 + 39 samples of two classes and 1 sample of a third, which falls into the test part.
Actual: third class coded 2: `accuracy`; coded 1 (between the others): `balanced_accuracy`.
Expected: the same metric for the same counts.
Root cause: `np.bincount(y[tr])` without `minlength`: a missing last class is not counted, a missing middle one is 0.
Suggested fix: `np.bincount(y[tr], minlength=len(classes))` in all three places.

## o2-data-10: byte-string labels: `train.py` trains and then crashes
Severity: medium
Affected: dlnet/core.py (`save_artifacts`, `_plain`), reached from dlnet/array_data.py (labels of dtype `S`)
Impact: labels read from HDF5 or C data (`dtype='S3'`) pass the design; every exported package loses its training at
the last step and cannot predict.
Reproduction: test 10; design on such a file, then `python train.py --data bytes.npz --epochs 1`
Actual: `TypeError: Object of type bytes is not JSON serializable`; `model.pt` exists, `preprocess.json` does not, and
`predict.py` ends in a FileNotFoundError traceback.
Expected: classes "cat", "dog".
Root cause: `detect_task` accepts dtype `S`, but the bytes are never decoded. `encode_text` has the same gap: texts
of dtype `S` are read as `b'...'`, so quotes and `\xc3` escapes enter the vocabulary (seen in a run).
Suggested fix: decode `S` arrays to `U` (UTF-8) in `array_data.load` and `load_groups`, and in `inference._npz`.

## o2-data-11: text with `--cv-splits`: networks crash on the other splits
Severity: medium
Affected: dlnet/array_data.py (`build_text`), dlnet/design_run.py (`_build_folds`, line 138)
Impact: runs on the extra splits are lost, so models are ranked on fewer splits than asked. It depends on the seed.
Reproduction: test 11: 120 short texts with some rare characters, 3 splits, seeds 0 to 5.
Actual: seed 5 has vocabularies of 44, 47 and 46; splits 1 and 2 raise `IndexError: index out of range in self`. The
other five seeds work because their first vocabulary happens to be the largest.
Expected: every model runs on every split.
Root cause: the vocabulary comes from the training documents of each split. `_build_folds` compares only `in_dim`
and `out_dim`, and for text `in_dim` is the text length.
Suggested fix: give all folds the embedding size of the largest vocabulary (or `max_vocab`), or map ids above the
first fold's `n_vocab` to UNK.

## o2-data-12: an HSI package made with `--cube-key` cannot predict on the same file
Severity: medium
Affected: dlnet/plugins/hsi.py (`data_config` line 355, `prepare`, `TRAIN_PY`)
Impact: for a file with several cubes `predict.py` asks for an option it does not have.
Reproduction: test 12; file with `cube`, `raw`, `gt`: design and `train.py` with `--cube-key raw`, then `predict.py`
Actual: `cannot pick the cube among ['cube', 'gt', 'raw']; pass --cube-key`; with it:
`predict.py: error: unrecognized arguments: --cube-key raw`
Expected: works as in `hsi_sr`, which stores `cube_key` in config.yaml.
Root cause: `inference._hsi_patches` reads `keys.get("cube_key")`, but the hsi plugin never writes it.
Suggested fix: write `cube_key` / `gt_key` in `data_config`, make them the defaults in `train.py`, and add
`--cube-key` to `predict.py` for scenes with another name.

## o2-data-13: unusable group ids: a traceback, or samples left out in silence
Severity: medium
Affected: dlnet/array_data.py (`split_by_groups`, line 62); all grouped plugins
Impact: NaN ids or a list of another length crash the design. For a regression with too few ids, the samples without
one vanish.
Reproduction: test 13; 120 waveforms with NaN for one recording, or with 60 ids.
Actual: `IndexError: index 0 is out of bounds` (NaN); `IndexError: boolean index did not match` (short,
classification); short, regression: exit 0, `n_train` 36 of 120 samples, no message.
Expected: a data error (exit 3) that names the array, as for `X` and `y` of different lengths.
Root cause: the ids are never checked against N or for NaN.
Suggested fix: check in `load_groups` / `split_by_groups`: 1-D, length N, no NaN.

## o2-data-14: the imaginary part of complex signals is thrown away
Severity: medium
Affected: dlnet/array_data.py (`to_channels_first`, line 109; the same cast in the other builders)
Impact: IQ radio or MRI data trains on half of the signal; only a numpy `ComplexWarning` appears.
Reproduction: test 14; complex `X` (60, 32) with `--plugin timeseries`
Actual: a design with 1 channel (the real part).
Expected: refused with the way out (real and imaginary part as two channels). `predict.py` already refuses complex input.
Root cause: `X.astype(np.float32)` on a complex array.
Suggested fix: refuse dtypes outside `biuf` in the loaders, as `inference._numbers` does.

## o2-data-15: `--task` that does not fit the target ends in a traceback
Severity: low
Affected: dlnet/core.py (`encode_target`, `stratified_split`), reached from the tabular and array plugins
Impact: a Python traceback (exit 1) instead of a message.
Reproduction: test 15; one-hot `y` with `--task classification`; one column with `--task multilabel`; an image file
with `--task fusion`; a table with `--target y,z --task classification` or `--target y --task multilabel`
Actual: `IndexError: too many indices for array`, `IndexError: tuple index out of range`,
`TypeError: object of type 'NoneType' has no len()`
Expected: a one-line error. The one-hot case is a likely one, since DLNet itself asks "if these are one-hot classes ...".
Root cause: the task is never checked against `y.ndim`; `fusion` is refused by the tabular plugin only.
Suggested fix: check in `encode_target`, with a ValueError that names the shape and the fix (`y.argmax(1)`).

## o2-data-16: impossible option values crash or are replaced in silence
Severity: low
Affected: dlnet/plugins/hsi.py (`prepare`), dlnet/plugins/forecasting.py (`prepare`, line 105)
Impact: tracebacks, or a design with other settings than asked.
Reproduction: test 16
Actual: `--frac 0.6` IndexError; `--block-size 0` ZeroDivisionError; `--pca -5` runs with 1 component; `--lookback 0`
and `--horizon 0` run as 48 and 12; `--lookback -5` says "all input arrays must have the same shape".
Expected: a message with the option and its range (`--patch` and `--max-len` have one).
Root cause: no range checks; `getattr(...) or default` takes 0 for "not given".
Suggested fix: `positive_int` as the argparse type, and a check of `--frac` for three numbers.

## o2-data-17: unusable segmentation masks: a traceback or a wrong message
Severity: low
Affected: dlnet/array_data.py (`build_segmentation` line 190, `load` line 32)
Impact: the user cannot see what is wrong with the masks.
Reproduction: test 17
Actual: one class: scikit-learn traceback in the reference stage; all pixels ignored: `zero-size array to reduction
operation maximum which has no identity`; masks (N, H, W, 1), the usual Keras layout: `X (120, 8, 8, 1) and y
(120, 8, 8, 1) must have one row per sample`, which they have.
Expected: "one class", "no labelled pixel", "masks must be (N, H, W)"; the hsi loader has the first two messages.
Root cause: no check of the classes; one message for two different conditions in `load`.
Suggested fix: check `len(classes) < 2`, and accept or name a trailing axis of 1.

## o2-data-18: the profile says there is no noise formula for f1_macro and auroc
Severity: low
Affected: dlnet/problem_spec.py (`ABSOLUTE`, line 17)
Impact: multilabel and anomaly profiles, read by agents, give no noise estimate although the ranking uses one.
Reproduction: test 18
Actual: `{'val_sampling_noise': None, 'basis': "no noise formula for the metric 'f1_macro'"}`;
`search.sampling_noise(0.5, "f1_macro", 50)` gives 0.0707.
Expected: "the same formula the ranking uses" (module docstring).
Root cause: BUG-109 added the metrics in `search.py` and `objectives.py`, but not here.
Suggested fix: use one shared tuple of metric names.

## o2-data-19: the warning about a guessed task is missing for audio, volume, video, text, points, graph, recsys
Severity: low
Affected: dlnet/plugins/grouped.py, text.py, arrays.py (`GraphClassificationPlugin`, `RecommendationPlugin`)
Impact: class codes that are not consecutive (25 species numbered 1, 11, 21, ...) are fitted as a regression without
the hint to use `--task classification`.
Reproduction: test 19
Actual: audio: `task: regression`, no warnings; the same `y` with images: "the target holds 25 distinct whole
numbers and was read as regression; if it is a classification target, run again with --task classification"
Expected: the same warning (`core.task_note`) for every kind with a `y`.
Root cause: only `ArrayPlugin.prepare` and the tabular plugin call `task_note`.
Suggested fix: call it in the shared wrapper `plugins._checked`.

## Checked and fine

- Review of the 2.19.1 patch in this area: BUG-103 (gan scaling uses the training part), BUG-105 (multi-output and
  multilabel for text, points, graph, recsys: builders and rebuild; one design each on text and graph) and BUG-106
  (`spread`) do what they say. What remains is in 01 and 18.
- **The split and inputs of the search equal those of the exported `train.py`** for all 16 plugins on their sample data,
  and for multi-output and multilabel targets on 9 array plugins: bit-equal X and y in all three parts. The data
  code of `train.py` was run without training.
- `inference.prepare_input` reproduces every test row of the search: all plugins except hsi, hsi_sr and forecasting.
- HSI block split: in 24 layouts (8 seeds, 3 patch / block sizes) no pixel is shared by patches of two parts,
  including the reflected border.
- Grouped splits keep units whole; classes in too few groups are reported by `leakage.classes_outside`.
- Forecasting windows, by reading: no off-by-one, the gap equals the horizon, no window crosses a segment.
- uint8 images, bool and float class labels, huge label values in masks, a one-band and a constant cube; empty arrays
  give an error (for ids and tokens with a poor text), not a traceback.
- `samples.py`: every sample loads through its plugin. `jsonsafe.py`: read, nothing found.

## Not reproduced

- hsi_sr tiles of one scene are correlated: documented, and DLNet warns.
- Masks with 255 as "void" count 255 as a class. The guide says that negative values are ignored, so this is not a bug;
  a hint would help.
- Images (N, H, W) with N = H, and square series (N, T, T) read as images: documented guesses.

## Not covered

- The CSV reader (`core.load_csv`, encodings, separators, odd column names) is in `core.py`: read, but not tested.
- MATLAB 7.3 files, GPU, diffusion and fusion designs from start to end, and memory use of very large files.
- `predict.py` of hsi_sr and forecasting was read, not run.
