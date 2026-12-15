# v2.0.0: audit of the `hsi_sr` plugin (hyperspectral image super-resolution) on real scenes

Machine: CPU with 4 threads, no GPU. Each `design`: `--budget 10m --topk 3`, everything else default (`--sr-patch 32`, `--degrade bicubic`, `--zoo 12`). One cube per run, so the split is by tile (test = unseen pixels of the same scene). PSNR = MPSNR (mean over bands, peak 1), SAM in degrees.

## Search results (10 minutes, 30 epochs)

| Scene, factor | Tiles train / val / test | Top-1 | Test PSNR / SSIM / SAM / ERGAS | Bicubic (test) | Verdict |
|---|---|---|---|---|---|
| Salinas 512×217×204, ×2 | 58 / 19 / 19 | `vdsr` 322k | 48.837 / 0.987 / 0.863 / 2.267 | 48.837 / 0.987 / 0.863 / 2.267 | no win (equal) |
| Salinas, ×4 | 58 / 19 / 19 | `sspsr` 1.09M | 43.549 / 0.961 / 1.472 / 2.031 | 43.279 / 0.959 / 1.486 / 2.094 | +0.27 dB, below the 1.41 dB noise |
| Indian Pines 145×145×200, ×2 (`--sr-patch 16`) | 49 / 16 / 16 | `srcnn` 635k | 45.397 / 0.951 / 1.601 / 1.567 | 45.391 / 0.951 / 1.600 / 1.566 | no win (equal) |

Bilinear and nearest interpolation are 0.7–2.6 dB worse than bicubic in every run.

## Full training of the top-1 package (`train.py --epochs 100`)

| Scene, factor | Network | Test PSNR | Bicubic | Difference |
|---|---|---|---|---|
| Salinas ×4 | `sspsr` | 43.829 (SAM 1.433, ERGAS 1.968) | 43.279 | **+0.55 dB** |
| Salinas ×2 | `vdsr` | 48.837 | 48.837 | 0 (the best checkpoint by validation is the starting point) |

## Zero initialization of the head

The first run (the last conv of the head randomly initialized) gave a top-1 **below** bicubic by 0.1–0.3 dB on all three scenes. Measured separately on Salinas ×2 (EDSR width 32, depth 4, lr 1e-3, test):

| Epoch | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|
| random | −8.04 | −4.72 | −2.11 | −1.46 | −1.17 | −0.89 |
| zero | −0.22 | +0.15 | +0.30 | +0.44 | +0.53 | +0.59 |

Since v2.0.0 the `srN` head is initialized to zero: the untrained network is exactly bicubic interpolation.

## Conclusion

- The full flow works on real data: `design` → leaderboard → `train.py` / `predict.py` / notebook package.
- With one scene and 10 CPU minutes, bicubic is a very hard opponent: the network is only equal or better by a few tenths of a dB. The sampling noise with 16–19 validation tiles is ~1.4 dB, so the verdict cannot confirm such a small advantage.
- To get a network clearly better than bicubic: many scenes (`hr` shaped (N, H, W, bands); from 5 scenes DLNet splits by scene and has more tiles), a larger budget or a GPU, and full training of the top-1 package (100+ epochs).
