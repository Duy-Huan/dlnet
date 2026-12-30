---
name: dlnet-hsi-super-resolution
description: Hyperspectral image super-resolution with the hsi_sr plugin - data layout, scale and degradation options, the four architecture lines (CNN, transformer, tensor and hybrid, fusion) and the honest caveats, including that the multispectral image of a fusion run is simulated.
triggers: super-resolution, super resolution, hsi_sr, hyperspectral, hsi sr, upscale, upsampling, scale factor, psnr, sam, ergas, fusion, pansharpening, hr-msi
tools: dlnet_profile, dlnet_plan, dlnet_design, dlnet_benchmark, dlnet_zoo, dlnet_check_spec, dlnet_leaderboard, dlnet_predict
---
# HSI super-resolution (`hsi_sr`)

Give a **high-resolution** cube. DLNet makes the low-resolution input itself with a known degradation (Wald protocol), so every metric is measured against real pixels.

## Data

- `.npz` with an `hr` array, or `.mat` / `.npy` with `--plugin hsi_sr` (`--cube-key` names the array). Shape (H, W, bands) for one cube or (N, H, W, bands) for several. No labels.
- The split: from 5 cubes up, whole cubes go to train, validation and test, so the test is on unseen scenes. With fewer, every scene has a fixed test region and a fixed validation region with a margin (`--sr-split region`), the same for every `--seed`: the test is then on unseen pixels of the same scene, and DLNet warns. State this when you report.
- Values are divided by the training maximum; PSNR uses peak 1. Fill, wrapped or saturated values far from the rest do not count for the maximum and their tiles are left out. When DLNet reports such values, tell the user, and repair the file as the message says instead of using `--keep-invalid`.

## Options

| Option | Meaning |
|---|---|
| `--scale` | upscaling factor (default 2) |
| `--sr-patch` | side of a high-resolution tile, a multiple of `--scale`; the low-resolution tile is `sr-patch / scale`, at least 4 |
| `--task` | leave it out for single-image super-resolution, or `fusion`: a low-resolution HSI plus a high-resolution multispectral image |
| `--msi-bands`, `--msi-response` | fusion: channels of the simulated MSI (default 4), or its spectral response: a matrix (MSI channels x bands) as a file, or `ikonos3`, `ikonos4`, `worldview2`, `worldview3`, which need `--wavelengths` |
| `--degrade` | `bicubic` (anti-aliased), or a blur sampled at the block centres: `gauss`, `moffat`, `airy`, `sinc`, `lorentzian2`, `kolmogorov`, `parabolic`, `aniso-gauss` |
| `--blur-sigma`, `--blur-size` | width and window of the blur (default sigma = scale / 2) |
| `--noise-snr`, `--msi-noise-snr` | white noise in dB on the low-resolution cube and on the MSI (default: none) |
| `--region-place`, `--test-region`, `--val-region` | another place of the regions (0 to 3), or your own as `row,col,height,width` |
| `--sr-stride` | distance of the overlapping training patches (default half a tile) |

```bash
dlnet design --data scene.npz --plugin hsi_sr --scale 4 --sr-patch 32 --budget 30m
# for a paper: a stated blur and noise, three seeds; repeat with another --degrade and with --region-place 1
dlnet design --data scene.npz --plugin hsi_sr --scale 4 --degrade gauss --noise-snr 30 --seeds 3 --budget 60m
# fusion with a sensor-like response and noise on both images
dlnet design --data scene.npz --plugin hsi_sr --task fusion --scale 8 --degrade gauss --msi-response ikonos4 --wavelengths nm.txt --noise-snr 30 --msi-noise-snr 40 --seeds 3 --budget 60m
```

**Several scenes, scales or blurs in one table** (own network and the usual baselines): `dlnet benchmark suite --template hsi-sr > suite.yaml`, edit it, `dlnet benchmark suite check suite.yaml` (problems and time; trains nothing), then `suite run`, `suite show NAME`, `suite export NAME`; with MCP `dlnet_benchmark` with the `suite_*` actions. KSC needs `dtype: int16` (it stores negative values as numbers near 65535). Quote the validation ranks as the decision and the test tables as the result, and give no p value over fewer than 6 scenes.

Quote the "Data protocol" lines of `leaderboard.md` when you report a number. Scores of 2.19 and older used random tiles; `--sr-split tile` repeats them, and they are not comparable with the new ones. Regions and whole cubes are restored in one piece and scored by blocks; scores of runs that restored every tile alone (0.2 to 0.3 dB lower on PaviaU x4) must not be put into one table with new ones.

**A thesis or a paper over months** starts as a project: `dlnet project new NAME --template hsi-sr --data scene.mat --cube-key K --scale 4 --git`. It has the same protocol, metrics and classical opponents (bicubic, iterative back-projection) as own code that runs without DLNet, a first baseline (`python scripts/train.py E001`, `scripts/eval.py E001`, `scripts/make_figures.py`) and an `AGENTS.md` with the rules; read that file first. Change the protocol only with `scripts/make_split.py`, never with an editor, and never use the test region for a decision.

Metrics: MPSNR (main), MSSIM, SAM (degrees, lower is better), ERGAS (lower is better), RMSE. The references are nearest, bilinear and bicubic interpolation and iterative back-projection on the same region.

## The four lines of architectures

1. **CNN**: SRCNN, VDSR, EDSR, RCAN, SSPSR, 3D-FCNN families (blocks `edsr_block`, `rcab`, `ssb`, `sr3d`).
2. **Transformer**: `swinir` (shifted-window attention) and `mst` (spectral-wise attention).
3. **Tensor and hybrid**: `lowrank` (CP-factorised convolution `cp_conv` plus a low-rank spectral subspace `spectral_subspace`) and `unfold` (an unrolled proximal-gradient network with the blur and decimation operator as data term).
4. **Fusion** (LR-HSI + HR-MSI): `design --plugin hsi_sr --task fusion` searches `fusion_concat`, `fusion_gated`, `fusion_attn`, `fusion_inject` and `fusion_hybrid` (blocks `fuse_concat`, `fuse_gated`, `fuse_cross_attn`, `fuse_inject`, `fusion_out` on a packed `[hsi | msi]` input). **DLNet simulates the MSI** from the same cube (msi = R x), so there is no registration error, and no sensor noise unless `--msi-noise-snr` adds it: say so, and do not present the scores as a result on a real HSI + MSI pair. A run without `--task fusion` is single-image super-resolution.

Look up the exact ops with `dlnet_zoo` (`kind` map) and check a hand-written spec with `dlnet_check_spec`.

## Caveats to state

- Bicubic interpolation is a tough opponent. With one scene and a short CPU budget the best network may only match it; a full training of the top-1 (`dlnet_train`) can win by a few tenths of a dB. Use several scenes, a larger budget or a GPU, and say how far the gap is relative to the noise.
- The fusion, transformer, tensor and hybrid lines were tested for shapes, gradients and closed-form checks; their accuracy against published numbers on real HSI-SR data was not measured for 2.6.0.
- Keep `--pca 0` and the band order for any model that works along the spectral axis.
- `predict.py` takes a low-resolution cube of any size and returns (H x scale, W x scale, bands) in the original scale (`dlnet_predict`).
