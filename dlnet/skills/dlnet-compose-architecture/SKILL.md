---
name: dlnet-compose-architecture
description: Write your own network as a zoo spec (ArchSpec) - browse the module catalogue by tensor kind, validate with dlnet_check_spec, and enter it in a design run so it is compared under the same protocol.
triggers: zoo, architecture, zoo spec, archspec, write my own network, custom model, new architecture, module catalogue, check spec, extra specs, block diagram, add a layer
tools: dlnet_zoo, dlnet_check_spec, dlnet_candidates, dlnet_profile, dlnet_design, dlnet_package
---
# Compose an architecture

A network is a JSON tree of zoo modules (an ArchSpec): `{"op": "seq", "body": [{"op": "conv_bn_act", "out": 32}, ...]}`. DLNet compiles it to an `nn.Module` and exports it as plain PyTorch.

## Steps

1. `dlnet_profile` the data. The plugin decides the input **kind** and shape: `vec` (rows), `seq` (tokens), `ser` (series), `map` (images), `vol` (volumes), `graph`, `ids`. `dlnet_candidates` returns `input` (kind and dims) and the specs of the seed pool: copy one as a starting point.
2. `dlnet_zoo` with `kind` set: only the modules usable on that kind, with parameter values, tags and sources. It is paged (`limit`, `offset`, `next_offset`); `dlnet zoo` prints the same catalogue in a terminal (`doc/zoo.md` is generated from it).
3. Write 2 to 4 specs. Change one idea at a time (width, depth, a block type) so a difference can be explained.
4. `dlnet_check_spec` with `spec`, `kind` and `dims` (the shape without the batch, for example `[3, 32, 32]`): it returns parameters, FLOPs and output shape, or the error to fix. `diagram=true` adds an SVG. A spec that does not pass here will not train.
5. `dlnet_design` with `extra_specs` (a list of specs) and a budget: they are trained with the same splits, runs and recipe as DLNet's own candidates. The CLI form is `--extra-specs FILE`.
6. `dlnet_leaderboard`: see where they rank and in which `group`. `dlnet_package` and `model.py` show what was built.

## Rules

- The output shape must fit the task: classes for classification, the target size for regression, the same spatial size for segmentation or super-resolution.
- Use only ops that `dlnet_zoo` lists. Do not invent op names or parameter values; a check error names the field.
- Keep the size sensible: `--max-params`, `--max-flops` and `--max-vram` drop candidates over the limit (`E-NO-CANDIDATE-LIMITS` when nothing is left).
- A spec you wrote has the same standing as a published preset: no extra epochs, no special recipe. If it wins, say it won under the shared protocol and by how much relative to the noise.
- Published networks go in as paper cards (`--papers`, `dlnet_paper`), not as specs, so their fidelity level is recorded.
