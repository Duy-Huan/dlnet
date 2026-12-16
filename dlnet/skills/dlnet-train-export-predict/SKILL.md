---
name: dlnet-train-export-predict
description: After a design run - train a chosen baseline in full, track it as a trial, sweep hyperparameters, predict on new data and export to ONNX, TorchScript or torch.export.
triggers: train, retrain, full training, trial, sweep, hyperparameters, predict, inference, new data, export, onnx, torchscript, deploy, weights, learning rate, colab
tools: dlnet_train, dlnet_trials, dlnet_trial, dlnet_trial_curve, dlnet_trial_report, dlnet_trial_compare, dlnet_trial_control, dlnet_sweep, dlnet_predict, dlnet_export, dlnet_package, dlnet_job, dlnet_colab_usage
---
# Train, export, predict

A package `runs/<run>/top1_<name>/` is standalone: `model.py`, `config.yaml`, `train.py`, `predict.py`. The search saves a short-trained estimate; a full training is a separate, recorded step.

## Train

`dlnet_train` with `package` and `data` (and `target`, `epochs`, `seed`, `lr`, `wd`, `batch`, `amp`, `device`). It is a background job like `dlnet_design`: poll `dlnet_job`. Every training is a **trial**: `dlnet_trials` lists them, `dlnet_trial` shows one, `dlnet_trial_curve` the per-epoch metrics (call again with the returned `offset` to follow), `dlnet_trial_report` writes the analysis, `dlnet_trial_compare` puts two or more side by side.

- The weights go into the package (`model.pt`, `preprocess.json`) unless `promote` is false. `dlnet_predict` and `dlnet_export` need them.
- `dlnet_trial_control` cancels, resumes from the checkpoint, clones with another seed or lr, promotes or deletes a trial.
- Use the same data and split as the design: train on the training data, not on files that contain the test rows.
- On the command line: `dlnet trials train --package P --data D`, `dlnet trials list`. The package's own `python train.py --data D --epochs N --seed S` also works.

## Sweep

`dlnet_sweep` with `action` plan, then start: it tries values of `lr`, `wd`, `batch`, `epochs`, `seed`, `amp` for one or several packages and ranks them by the mean over seeds with a paired t-test and a Holm correction. One seed is "not tested": use `seeds` of 3 or more before claiming a best setting. CLI: `dlnet sweep`.

## Predict

`dlnet_predict` with `package`, `data` (same columns or shape as the training data, labels not needed) and `out` (`.npy`, or `.csv` for a table). Results are in the original units: class labels, regression values, masks, a class map for hyperspectral data, a super-resolved cube for `hsi_sr`.

## Export

`dlnet_export` with `package`, `data` (a few rows as the example input) and `format`: `onnx` (needs the onnx and onnxscript packages), `torchscript` or `pt2`. Train first: without `model.pt` it fails with `E-PACKAGE-INVALID`.

## Colab (remote training)

`backend: colab` uploads the data to Google and spends compute units. Read `dlnet_colab_usage` first, tell the user the cost, and pass `confirm_upload: true` only after they agree. Without it nothing is uploaded and only the estimate returns.

## Report

Give the trial id, the epochs, the validation and test numbers of the full training and say they replace the search estimate for that package. `dlnet_archive` zips a run or package for download.
