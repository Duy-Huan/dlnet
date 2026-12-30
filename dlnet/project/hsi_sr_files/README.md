# __NAME__

Hyperspectral super-resolution, made with DLNet (`dlnet project new --template hsi-sr`).

```bash
pip install -e ".[dev]" && python -m pytest -q
python scripts/train.py E001       # one training per seed; the GPU is used when torch finds one
python scripts/eval.py E001        # the test region: once, at the end
python scripts/make_figures.py     # paper/tables and paper/figures
```

## The scene

A project made without `--data` holds a SYNTHETIC scene: it shows that everything runs, its numbers are
no result. Put the real scene in with

1. `python scripts/make_split.py --scene PATH/TO/PaviaU.mat --cube-key paviaU --scale 4`
2. write its source and licence into `data/README.md`
3. `git add -A && git commit -m "data: PaviaU"`, then train E001

The command copies the file into `data/` (not in git), lists its sha256 in `data/manifest.json`, writes
the test and validation regions into `splits/splits.json` and the name into `configs/base.yaml`.
`python scripts/make_split.py --help` has the blur kernels, the noise and the place of the regions.
