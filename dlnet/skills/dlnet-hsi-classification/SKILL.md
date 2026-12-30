---
name: dlnet-hsi-classification
description: Classify the pixels of a hyperspectral scene with the hsi plugin - data layout, which split supports which claim (disjoint, pixel, N pixels per class, fixed train and test maps), how to repeat a published protocol, and how to report OA, AA and kappa honestly.
triggers: hyperspectral classification, land cover, indian pines, pavia, salinas, houston, botswana, ksc, train per class, samples per class, disjoint, spatial leakage, split file, overall accuracy, kappa, pixel classification
tools: dlnet_profile, dlnet_plan, dlnet_design, dlnet_candidates, dlnet_leaderboard, dlnet_train, dlnet_predict
---
# HSI classification (`hsi`)

Give a cube and its ground truth. DLNet takes a patch around every labelled pixel, searches networks and compares them with an SVM and a random forest on the same pixels.

## Data

- Cube (H, W, bands) and labels (H, W), 0 = unlabelled, in `.mat`, `.npz` or `.npy`; labels in a second file with `--gt`. `--cube-key` and `--gt-key` name the arrays when a file has several.
- The spectral PCA (`--pca`, default 30, 0 = all bands) and the scaling are fitted on training pixels only.

## Choose the split by the claim

Two patches share input pixels when their centres are less than `--patch` pixels apart. A network then sees test pixels while it trains.

| Claim | Command | What DLNet does |
|---|---|---|
| "It works on new ground" | nothing (default: `--split disjoint`) | every class is in training, validation and test, and no two parts share an input pixel; pixels between the parts are left out |
| "Comparable with paper X (N per class, random)" | `--split pixel --train-per-class N` | the protocol of most papers. Scores are optimistic, the leaderboard says so and declares no win |
| "Comparable, but honest" | `--split disjoint --train-per-class N` | the same number of training pixels, without shared pixels |
| "The official masks" (GRSS Houston, fixed Pavia University) | `--split-file split.mat` | maps `train` and `test`; validation is taken from the training pixels |

```bash
# honest on new ground
dlnet design --data PaviaU.mat --gt PaviaU_gt.mat --patch 9 --budget 30m --save-split split.npz
# like the papers: 50 training pixels of every class, the rest is test
dlnet design --data Indian_pines_corrected.mat --gt Indian_pines_gt.mat --split pixel --train-per-class 50 --val-per-class 10 --budget 30m
```

- With counts, a small class gives at most half of its pixels for training and half of the rest for validation (Oats, 20 pixels: 10 + 5 + 5).
- `--save-split` writes the maps `train`, `val`, `test`; `--split-file` reads them again. Use the same file for every method of a table, also outside DLNet.
- A split file with only `train` and `test`: when you have no ground truth file, make it with `numpy.maximum(train, test)`.

## Read before you report

1. **"Pixels per class"** in `leaderboard.md` (`class_pixels` in `profile.json`): a class with 5 test pixels moves AA by steps of 0.2 / number of classes. Name such classes.
2. **Classes too small for the patch**: the warning names them and why. With `--small-classes keep-train` (default) they are only trained on and no score covers them; with `drop` they are not in the problem. State which classes the numbers cover. A smaller `--patch` needs less room.
3. **Share of test patches that share pixels with training patches**: measured for every split, also for your own file. Above 0 the leaderboard says "leaky split" and declares no win.
4. OA, AA (balanced accuracy), kappa and the accuracy per class are all there; give all of them, with the spread over seeds.
5. A place is not the scene: repeat with another `--seed` (other places) and see whether the same network stays first.

## Mistakes to avoid

- Do not compare a disjoint score with a pixel-split score of a paper: the disjoint one is lower for the same network.
- Do not use `--split block` for a new study. It can leave classes without training pixels, and with several splits it cannot declare a win (`--cv-splits 1` can).
- Do not enlarge `--patch` only for one method: the patch size changes which pixels can be used. Fix the split with the largest patch, save it, and use the file for all.
