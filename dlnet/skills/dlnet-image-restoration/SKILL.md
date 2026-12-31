---
name: dlnet-image-restoration
description: Image restoration with the image_restoration plugin - denoising, deblurring and super-resolution of photos, grey images and hyperspectral cubes, from clean images or real pairs. Data layout, noise and blur options, classical references and what to state in a report.
triggers: denoising, denoise, noisy, noise removal, deblurring, deblur, blurred, motion blur, image restoration, restoration, stripes, dead lines, salt and pepper, dncnn, nafnet, drunet
tools: dlnet_profile, dlnet_plan, dlnet_design, dlnet_leaderboard, dlnet_train, dlnet_predict
---
# Image restoration (`image_restoration`)

Two kinds of data:

- **Clean images only.** DLNet makes the degraded input itself, with the noise or blur you name. Every score compares with real pixels.
- **Real pairs**: two folders with the same file names (`noisy`/`clean`, `input`/`target`, `blur`/`sharp`, `lq`/`gt`), or an `.npz` with `noisy` (or `input`) and `clean` (or `target`), same shape. Nothing is simulated. Pairs pick the plugin by themselves and need no `--task`.

Ask the user which of the two they have, and for clean images which degradation they expect. DLNet does not guess the task.

## Data

- `.npz` with `X` (or `clean`): (N, H, W) grey or (N, H, W, C). All images have one size.
- One hyperspectral cube (H, W, bands): `.mat`, `.npy` or `.npz` with `--cube-key <name>`. An `X` of three axes without `--cube-key` is read as N grey images.
- A folder of pictures, one picture, or a cube as ENVI, GeoTIFF, HDF5, HE5 or MATLAB 7.3: give the path as it is, no conversion. Pictures of different sizes are cut into pieces, never resized; pieces of one photo stay in one part of the split. Read the printed notes: how much is used, JPEG, transparency.
- A missing partner in a pair of folders is an error that names the file.
- 8-bit images are divided by 255, other data by the largest training value.

## Commands

```bash
# a folder of clean pictures with white noise of level 25 (0-255 scale)
dlnet design --data photos/ --plugin image_restoration --task denoising --noise-sigma 25 --budget 30m
# a motion blur of 15 pixels at 30 degrees, and a little noise
dlnet design --data photos.npz --plugin image_restoration --task deblurring --degrade motion --blur-length 15 --blur-angle 30 --noise-sigma 2 --budget 30m
# a hyperspectral cube with noise per band, stripes, dead lines, and salt and pepper
dlnet design --data scene.mat --plugin image_restoration --task denoising --noise mixture --budget 30m
# RGB super-resolution
dlnet design --data photos.npz --plugin image_restoration --task super_resolution --scale 4 --sr-patch 64 --budget 30m
# real pairs
dlnet design --data pairs/ --budget 30m
```

| Option | Meaning |
|---|---|
| `--task` | `denoising`, `deblurring` or `super_resolution` |
| `--noise-sigma` | level of the Gaussian noise on the 0-255 scale (denoising: 25); a list for noise per band (10,30,50,70) |
| `--noise-snr` | instead of a level: signal-to-noise ratio in dB per band |
| `--noise` | `white`; cubes also `per-band`, `stripes`, `deadlines`, `impulse`, `mixture` |
| `--degrade` | the blur: `gauss`, `motion`, `aniso-gauss`, `moffat`, ... Deblurring needs one |
| `--blur-sigma`, `--blur-length`, `--blur-angle` | its width, or for `motion` its length and direction |
| `--sr-patch` | side of the training patches (32) |
| `--group-key` | array that names what belongs together (frames of a video, images of a patient, crops of a photo) |

## What to state in a report

- Copy the "Data protocol" lines of `leaderboard.md`: they give the split, the degradation, the noise and the definition of the PSNR (mean over the images of the PSNR of each image).
- **Compare with the classical rows.** The degraded input itself is a row, then total variation, non-local means, a low-rank projection for cubes, Wiener and Richardson-Lucy for a known blur. Their parameter is chosen on validation. A network that does not beat them by more than the noise has shown nothing.
- **Split**: whole images from 5 on. With fewer, fixed regions of the same scene: say that the test pixels are unseen but the scene is not.
- Crops of one photo are not independent: name the photo with `--group-key`.
- A network learns the degradation it saw. Trained on simulated noise of level 25 it can fail on a real camera: do not promise more, and test it on real pairs when there are some.
- Scores of different `--noise-sigma`, `--degrade` or `--sr-patch` settings are not comparable with each other when the split is by region.

## After the design

`train.py` in the package repeats the split and the noise. `predict.py` takes **degraded** images of any size: `.npy`, `.npz` (`noisy`; with `clean` in the same file it prints the scores of the input and of the output), or `.png` when Pillow is installed.

```bash
python predict.py --data noisy.png --out restored.png
```
Never run it on a clean image to show that it works: it does not add noise.
