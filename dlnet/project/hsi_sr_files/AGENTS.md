
## Hyperspectral super-resolution

- **The scene.** If `configs/base.yaml` says `scenes: [synthetic]`, the numbers are no result. Real scene:
  1. `python scripts/make_split.py --scene FILE.mat --cube-key NAME --scale 4` (copies it into `data/`),
  2. source and licence into `data/README.md`, 3. commit, then train E001 again.
- **The protocol** is `splits/splits.json`: for every scene a fixed test region and a fixed validation
  region, and the scale, blur, noise and rule for invalid values. The training patches keep a margin from
  both. Only `scripts/make_split.py` changes it, on main, never in an experiment; afterwards every
  experiment is trained again, because `dlnet exp validate` refuses to compare two split files. Quote the
  sentences under `protocol` in `runs/<ID>/seed-N/scores.json` when you report a number.
- **The test region is never used for a decision**: not for a model, a loss, a number of epochs, nor to
  choose what to show. `scripts/train.py` does not load it. Decide on `val_psnr`; run `scripts/eval.py`
  once, when the method is fixed.
- **Every claim is paired per tile, against back-projection as well as bicubic.** Back-projection knows
  the blur, bicubic does not, so a gain over bicubic alone proves little. Every seed keeps the scores of
  every tile: `runs/<ID>/seed-N/<scene>/samples.npz` (the model), `bicubic.npz`, `back_projection.npz`.
  `paper/tables/results.csv` has the mean difference, on how many tiles it is better, and a p value.
  Say "better" only when the difference holds against both, on most tiles, and is larger than the
  standard deviation over the seeds. Tiles of one region are neighbours: another place of the
  regions and another scene say more than a small p value.
- **Another place of the regions**: `python scripts/make_split.py --place 1 --out splits/place-1.json` on
  main, then experiments with `data: {splits: splits/place-1.json}`. The tables keep the two apart.
- **Start from back-projection**: `model: {name: small_edsr, small_edsr: {base: back_projection}}` in the
  config of an experiment. The network then learns what back-projection still misses; the number of
  iterations comes from the validation region. It often helps without noise and can hurt with noise
  (the iterations amplify it), so compare both on `val_psnr`.
- **Add a model**: a file in `src/__PKG__/models/`, one line in `REGISTRY` (`models/__init__.py` says how),
  then `model: {name: mynet}` in the config of an experiment. The tests check every registered model.
- **Add a loss**: a class in `src/__PKG__/losses.py`, one line in `LOSSES`, then `train: {loss: myloss}`.
- **Add a scene**: `python scripts/make_split.py --scene FILE`. A network of its own is trained on each scene;
  the log shows the mean, `paper/tables/` each scene. All experiments are trained again.
- `metrics.py` and `lib/` hold the definitions of DLNet: do not write another PSNR.
- **Related work** goes into `paper/related.md`: one row per paper, only numbers you read in the paper
  itself, with the link. A number of another scale, degradation or split is not comparable: say so.
