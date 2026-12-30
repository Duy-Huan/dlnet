---
name: dlnet-pick-data-and-plugin
description: Which data plugin reads which file, what arrays and columns each one needs, how it splits (so no leakage), and the options that go with it.
triggers: plugin, file format, data format, npz, csv, mat file, my data, which plugin, array names, split, target column, tabular, image dataset, time series, forecasting, segmentation, graph, recommender, audio, volume
tools: dlnet_profile, dlnet_files, dlnet_write_file, dlnet_candidates, dlnet_fetch
---
# Pick the data and the plugin

`dlnet plugins` prints the live table; `dlnet_profile` reports which plugin recognised a file. Force one with `--plugin <name>` (`plugin` in the tools) when the router cannot tell (`E-PLUGIN-UNDETECTED`).

| Data | Plugin | File and arrays | The split keeps whole |
|---|---|---|---|
| Table | `tabular` | `.csv`, `.tsv`; give `--target` (`a,b` for several targets) | a row |
| Images | `image_classification` | `.npz` with `X` (N,H,W[,C]) and `y` | an image |
| Masks | `image_segmentation` | `.npz`, `y` (N,H,W), negative = ignore | an image |
| Autoencoder | `image_reconstruction` | `.npz` with only `X` | an image |
| Series | `timeseries` | `.npz`, `X` (N,T[,C]), `y` | a series |
| One long series | `forecasting` | `.npz` with `series`; `--lookback`, `--horizon` | time blocks, in time order with gaps |
| Audio | `audio` | `.npz`, `wave`, `y`, `recording` | a recording |
| 3D volumes | `volume` | `.npz`, `vol`, `y`, `subject` | a subject |
| Hyperspectral labels | `hsi` | `.mat`/`.npy`/`.npz` cube (H,W,bands) + `--gt` | a group of neighbouring pixels of one class (`--split disjoint`, the default), a pixel with `--split pixel` |
| HSI super-resolution | `hsi_sr` | high-resolution cube(s), no labels | a cube (fixed regions of the scene when fewer than 5 cubes) |
| Graphs | `graph` | `.npz`, `X`, `A`, `y` | a graph |
| Recommender | `recsys` | `.npz`, `ids`, `y` | an interaction |

Other array names: `--x-key`, `--y-key`, `--cube-key`, `--gt-key`. A group key for audio and volumes: `--group-key`. Task: `--task auto|classification|regression|multilabel`; DLNet warns when it guesses.

## Before you design

1. `dlnet_files` to find the file; `dlnet_write_file` uploads a small CSV (at most 5 MB per call, in pieces beyond that). `dlnet_fetch` downloads a public https URL only when the server runs with `--allow-fetch`.
2. `dlnet_profile`: check the task, the number of classes, the sample count and the data card. About 30 labelled rows is the minimum for a split (`E-DATA-UNUSABLE`).
3. `dlnet_candidates` shows the seed pool for this data (families, zoo presets, prior score) without training.

## Leakage rules (do not break them)

- Give the group column when samples share a source: `recording` for audio, `subject` for volumes. Without it each sample counts as its own group and DLNet warns: the test score is then optimistic.
- Hyperspectral labelled pixels: with `--patch` above 1 the default (`--split auto`) is `disjoint`: every class in all parts, no shared input pixel; `--split pixel` leaks space between neighbouring pixels, so do not use it for an honest number (see `dlnet-hsi-classification`).
- Forecasting never shuffles: samples are split in time order, and the scaling is fitted on the training part only.
- Never put test rows in the training file.

Errors on data (`E-DATA-UNUSABLE`, `E-TARGET-UNKNOWN`, `E-INPUT-INVALID`): see `dlnet-troubleshoot`.
