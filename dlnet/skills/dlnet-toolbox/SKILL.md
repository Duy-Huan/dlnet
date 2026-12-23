---
name: dlnet-toolbox
description: Find and use the classical NumPy/SciPy domain functions of DLNet (hyperspectral detectors, unmixing, band selection, denoising, pansharpening, superpixels) with their paper citations, before or next to a neural design.
triggers: toolbox, hsi toolbox, matched filter, target detection, cem, ace, anomaly detection, rx detector, endmember, ppi, n-findr, unmixing, band selection, denoise, mnf, pansharpen, superpixel, slic, spectral angle, hyperspectral function
tools: dlnet_toolbox, dlnet_profile, dlnet_skills
---
# DLNet toolbox

`dlnet.toolbox` is a registry of plain NumPy/SciPy functions for a data domain (today: `hsi`). They are classical algorithms with a paper citation, not trainable networks. The trainable blocks of the zoo are in the same registry as the domain `nn` (`nn.se`, `nn.mamba_block`, ...: kinds, parameters, source with its licence, cross-check status, size of a small instance, a runnable example); to assemble them into a design see `dlnet-compose-architecture`, to copy one into a project as plain PyTorch run `dlnet vendor add nn.<op>` (`nn.avgpool`, `nn.conv` and `nn.maxpool` cannot be copied). Use them to look at a cube, build a baseline to beat, or prepare inputs for a design.

## Find the function (read-only, no workspace needed)

1. `dlnet_toolbox` with `action` `list` (add `domain` to narrow it) gives every function with its summary and citation.
2. `dlnet_toolbox` with `action` `search` and `query` (for example `endmember`, `detector`, `denoise`) matches names, summaries, docstrings and citations.
3. `dlnet_toolbox` with `action` `describe` and `name` (full `hsi.ace` or a unique short name `ace`) returns the signature, the paper, the docstring and an example. Read it before calling the function: shapes, units (radians for angles) and defaults are there.

In a terminal the same index is `dlnet toolbox list`, `dlnet toolbox search TEXT` and `dlnet toolbox doc NAME` (`--domain`, `--json`). The tool never runs a function: you call it from Python.

```python
import numpy as np
from dlnet.toolbox.hsi import ace, band_selection, mnf_denoise

cube = np.load("data/scene.npy")  # [H, W, B]
clean = mnf_denoise(cube, n_components=12)  # keep the top MNF components
scores = ace(clean, target_spectrum)  # [H, W] in [0, 1]
```

## Pick by task (HSI)

| Task | Functions |
|---|---|
| Load, view, subset bands | `hsi.read_cube`, `hsi.colorize`, `hsi.select_bands`, `hsi.resample_bands` |
| Reduce or denoise | `hsi.pca`, `hsi.mnf`, `hsi.mnf_denoise`, `hsi.band_selection` |
| Known target in a scene | `hsi.cem`, `hsi.matched_filter`, `hsi.ace` |
| Unknown anomaly | `hsi.rx_detector` |
| Match to a library | `hsi.sam`, `hsi.sid`, `hsi.sam_classify` |
| Endmembers and abundances | `hsi.nfindr`, `hsi.ppi`, `hsi.fcls` |
| Indices | `hsi.spectral_index` |
| Grouping pixels | `hsi.isodata`, `hsi.slic` |
| Fuse with a sharper image | `hsi.pansharpen_brovey`, `hsi.pansharpen_pca` |

## Rules to keep

- Cubes are `[H, W, B]`. Pansharpening needs the cube already resampled to the panchromatic grid.
- Detectors estimate the background from the same cube: the more of the cube the target covers, the weaker the score. Say so when you report a map.
- `hsi.band_selection` with `mutual_info` uses labels: compute it on the training pixels only, or the selection leaks test information into the model (see `dlnet-read-results-honestly`).
- Quote the citation that `describe` returns when you report a result; do not invent a formula or a parameter that the docstring does not state.
- For a learned model on the same data go back to `dlnet_profile` and `dlnet-design-workflow`; `dlnet_skills` lists the other skills.
