# Hunter a1-zoo-vision: module zoo, grammar and vision / HSI operations (DLNet 2.19.1)

8 findings: 0 critical, 0 high, 3 medium, 5 low. Tests: `test_a1-zoo-vision.py`
(moved to `tests/test_regression.py`, `test_bug_294_*` to `test_bug_301_*`, in the fix phase), run in `dlnet-dev` (torch 2.15.0+cpu):
**8 failed, 1 passed** (the pass is the batch-of-two control of finding 04). There was no GPU, so
statements about CUDA are read from the torch headers and marked as such.

## a1-zoo-vision-01: `fused_mbconv` with `expand: 1` ignores `out`
Severity: medium
Affected: dlnet/zoo/ops_cnn.py (`FusedMBConv.__init__`), line 317
Impact: the spec, `config.yaml` and the leaderboard say 64 channels, the network has the input width. Nothing is reported, unless a later layer needs the width. `expand` 1 is in the op's own search space: 28 of 512 random and mutated image candidates (5.5%) contained such a block (not all of them change the width).
Reproduction: `core.check({"op": "fused_mbconv", "out": 64, "expand": 1}, "map", (24, 8, 8))["dims"]`
Actual: `(24, 8, 8)`; the same for `ser` and `vol`. `FAILED ...::test_a1_zoo_vision_01_fused_mbconv_honours_out_with_expand_1`
Expected: `(64, 8, 8)`. torchvision `FusedMBConv` (the cited source) uses, for expand ratio 1, one convolution from `input_channels` to `out_channels`.
Root cause: the first convolution goes to `mid = i * expand`, and the projection to `o` is only added when `expand != 1`. `scripts/verify_numeric.py` and `verify_zoo.py` compare expand 4 only, so THIRD_PARTY.md says "cross-checked".
Suggested fix: with expand 1, make the first convolution `i -> o`. Add an expand 1 case to both verify scripts. Every other op of the area with an `out` parameter was swept and respects it (`shuffle_unit` at stride 1 ignores it, as documented). Saved specs with this block get a different network when the widths differ: mention it in the CHANGELOG.

## a1-zoo-vision-02: `fused_mbconv` with `expand: 1` has no residual connection
Severity: medium
Affected: dlnet/zoo/ops_cnn.py (`FusedMBConv.__init__`), line 325
Impact: the first stage of EfficientNetV2-S (expand 1, stride 1, 24 -> 24, twice) cannot be reproduced: it is a plain convolution stack without skips.
Reproduction: build `{"op": "fused_mbconv", "out": 24, "expand": 1, "s": 1}` on (24, 8, 8), set all parameters to 0, apply it to `x`.
Actual: the output is 0 (`m.res` is False). `FAILED ...::test_a1_zoo_vision_02_fused_mbconv_expand_1_has_the_identity_skip`
Expected: `x`. torchvision: `use_res_connect = stride == 1 and input_channels == out_channels`, whatever the expand ratio. The sibling `MBConv` in the same file does exactly this. (torchvision is not in the dev image; the rule is quoted from its source from memory.)
Root cause: the extra condition `and expand != 1`.
Suggested fix: remove it, together with 01.

## a1-zoo-vision-03: `efficientvit_block` gives NaN and ends the training under fp16 autocast
Severity: medium (an autocast failure of ordinary input, but one op, reached by the search only through a swap mutation or a user spec, and only with fp16)
Affected: dlnet/zoo/ops_next_mobile.py (`LiteMLA._linear`), line 330
Impact: with `--amp fp16`, or `auto` on a GPU without bf16, the candidate is lost.
Reproduction: `Trainer(model, data, batch=16, device="cpu", amp="fp16").fit(3)` with conv_bn_act(16) + efficientvit_block on 16 x 16 images
Actual: `FloatingPointError: training diverged: every loss of epoch 1 is NaN/inf`; `off` ends with loss 1.059 and `bf16` with 0.996. Forward pass on random input: 6% of the outputs are not finite at 8 x 8 and 16 x 16, 30% at 28 x 28. `FAILED ...::test_a1_zoo_vision_03_efficientvit_block_trains_under_fp16_autocast`
Expected: finite. With autocast disabled inside `_linear` the fp16 output is finite and differs from float32 by 5e-5 (relative).
Root cause: `qkv.float()` does not help, because autocast casts the operands of `matmul` back to float16 (`matmul` is in the lower-precision list of CUDA too). Then `eps = 1e-15` is 0 in float16, and a position whose ReLU features do not overlap is 0 / 0.
Suggested fix: run `_linear` under `torch.autocast(x.device.type, enabled=False)`, as the original does with a decorator. `_quadratic` divides in float32 and is fine.

## a1-zoo-vision-04: a network with GroupNorm on a 1 x 1 map cannot take a single sample
Severity: low
Affected: every `nn.GroupNorm` whose number of groups equals the channels: dlnet/zoo/ops_basic.py (`norm_layer`), ops_img.py (`SegResBlock`), dense.py (`GNReLU`)
Impact: the spec passes `check` and trains, then prediction for one sample (or a last evaluation batch of one) raises, also in eval mode; `cost.model_cost` raises too, so the cost is unknown. Rare: it needs a map reduced to 1 x 1 and at most 8 channels (up to 32 in the `fpn` decoder). None of about 1000 random candidates had it; the preset `fpn_res` has it on 2 x 2 images, and a hand-written 4-stage FPN on 8 x 8 images.
Reproduction: conv_bn_act(8, norm group), three `pool`, `segres_block` on (3, 8, 8), eval mode, one sample
Actual: `ValueError: Expected more than 1 value per channel when training, got input size [1, 8, 1, 1]` (a batch of 2 works). `FAILED ...::test_a1_zoo_vision_04_group_norm_on_a_1x1_map_takes_one_sample[1]`
Expected: a prediction. GroupNorm does not depend on the batch.
Root cause: `F.group_norm` refuses an input with one value per group and one sample; `core._trace` probes with batch 2, so the check never sees it.
Suggested fix: one GroupNorm subclass for the three places that calls `torch.group_norm` directly (one value per group gives 0, then the affine part), or a refusal in the builder. A probe with batch 1 in eval mode would catch the whole class.

## a1-zoo-vision-05: MobileNetV3 squeeze width differs from `_make_divisible`
Severity: low
Affected: dlnet/zoo/ops_cnn.py (`MBConv.__init__`), line 299
Impact: `mbconv` with `act: hswish, se: 1` gets a narrower SE layer than the original for some widths, e.g. 16 instead of 24 for the 72 expanded channels of MobileNetV3-Large; in the grammar 32 instead of 40 for 24 channels, expand 6.
Reproduction: `{"op": "mbconv", "out": 24, "expand": 3, "se": 1, "act": "hswish"}` on 24 channels, read the SE layer
Actual: `Conv2d(72, 16)`. `FAILED ...::test_a1_zoo_vision_05_mobilenetv3_se_width_follows_make_divisible`
Expected: 24, from torchvision `_make_divisible(72 // 4, 8)`.
Root cause: `round(v / 8) * 8` rounds halves to even and lacks the rule "not below 90% of v".
Suggested fix: use `make_divisible(mid // 4, 8)` (ops_img.py has it; ops_img imports ops_basic only, so check the import order). Parameter shapes change for the affected widths, so saved weights of such networks would not load: decide on compatibility first.

## a1-zoo-vision-06: the `fahm` family never gets a SynFlow score
Severity: low
Affected: dlnet/zoo/ops_hsi.py (`FGEM.forward`), line 409, reached from dlnet/proxies.py (`synflow`), line 68
Impact: `proxies.score` swallows the error and records None, so FAHM is ranked by two proxies instead of three with `--seed-proxies`, and is missing from the SynFlow correlation report. No crash.
Reproduction: `proxies.synflow(model, (30, 7, 7))` for the spec `{"op": "fahm", "size": "tiny"}`
Actual: `RuntimeError: expected m1 and m2 to have the same dtype, but got: double != float`. `FAILED ...::test_a1_zoo_vision_06_synflow_scores_the_fahm_family`
Expected: a number, as for `ssftt` (6.415). This is the one place where DLNet itself converts a model to float64.
Root cause: `x = x.float()` is unconditional, the weights are float64.
Suggested fix: cast only half types up (`x.float() if x.dtype in (torch.float16, torch.bfloat16) else x`). ops_freq.py has the same pattern (already BUG-246).

## a1-zoo-vision-07: `spectral_msab` gives NaN for an all-zero tile under fp16 autocast on the CPU
Severity: low
Affected: dlnet/zoo/ops_hsisr_transformer.py (`_SpectralMSA.forward`), line 265
Impact: a no-data tile of a cube turns the output into NaN with `--device cpu --amp fp16`, a combination documented as "for testing".
Reproduction: `{"op": "spectral_msab"}` on `torch.zeros(1, 16, 8, 8)` under `torch.autocast("cpu", dtype=torch.float16)`
Actual: all outputs NaN. `FAILED ...::test_a1_zoo_vision_07_spectral_msab_zero_tile_under_fp16_autocast`
Expected: finite, as in float32 and bf16.
Root cause: the default eps 1e-12 of `F.normalize` is 0 in float16. On CUDA this should not happen: `linalg_vector_norm` is registered as a float32 op in torch's `autocast_mode.h` (read, not run).
Suggested fix: the shared dtype-aware eps planned for BUG-249. Same call in ops_hsisr_cst.py (`CSE`) and ops_hsisr_fusion.py (`FuseCrossAttn`); those two were finite on zero input and gave NaN only after their biases were set to zero as well.

## a1-zoo-vision-08: `model.to(dtype)` destroys the axial rotary positions of `rope_vit_block`
Severity: low
Affected: dlnet/zoo/ops_next.py (`RoPEBlock.__init__`), lines 320-322
Impact: a user who calls `model.to(torch.float32)` (or any dtype) on an exported network with `mode: axial` gets other predictions. torch prints a generic warning ("Casting complex values to real discards the imaginary part"). No path of DLNet does this: `.to(device)`, `.double()` and `.half()` leave complex buffers alone.
Reproduction: copy the block, call `.to(torch.float32)`, compare the outputs (`gamma_1` set to 1)
Actual: relative difference 1.0e-2 for a conversion that should do nothing. `FAILED ...::test_a1_zoo_vision_08_axial_rope_survives_to_dtype`
Expected: the same output; `mode: mixed` is not affected.
Root cause: `cis` is a complex buffer and `Module.to(dtype)` casts it to a real type.
Suggested fix: store the angles (real) and build the complex factors in `freqs_cis`, as the mixed mode does. The buffer is not persistent, so state_dict keys stay the same.

## Checked and fine
- **Last patch (v2.19.1)**: BUG-124 (`sdta_block`): brute force over channels 4..64, 2 to 6 scales and 1, 2, 4 heads, no accepted configuration changes the shape. The changes in ops_pyg, ops_static and ops_graph2 belong to a2-zoo-seq and were only read.
- **Op sweep**: 136 ops of the area's modules (`ops_basic, ops_cnn, ops_img, ops_more_img, ops_next, ops_next_mobile, ops_hsi, ops_hsicls, ops_hsisr_*, ops_domain, ops_sr, ops_inn, ops_deepinv`, plus v18, fla, modern, more), each with odd, even, tiny and 1 x 1 inputs and every parameter value once: meta against real parameter count and shape, batch 1 against batch 3 in eval mode, repeatability, gradients of every parameter and of the input, zero and constant input, bf16 and fp16 autocast (forward and backward), float64, state_dict round trip, deepcopy, cost model on real and meta modules. Only the findings above came out. Two unused parameters are intended (`cst` keeps a frozen norm of the original) or outside the area (`patchtst` `layers.0.scale`).
- **Parameters with no effect**: every value of every parameter compared with the default; the other hits are minimum-width clamps, or `k` of `ghost_bottleneck` at stride 1, as in timm.
- **Grammar**: about 1070 candidates of `population` and `offspring` on 8 inputs (2-D, 3-D, series, vector, dense head): no build error, parameter counts equal to the real modules, no crash or NaN in training (batch 2 and 4) or evaluation (batch 1 and 4).
- **Presets and families**: all presets on 11 inputs, image, segmentation (with 6 encoders) and HSI families on 3 to 5 inputs down to 1 x 1: correct refusals; one crash (finding 04). The `lstm` preset fails under autocast on this CPU inside oneDNN ("could not create a primitive descriptor"), which is not DLNet's code.
- **Numerical identities**: `repvgg` fuse in 1/2/3-D, inverse of `inn_coupling_block`, Haar transform and its inverse, `ska` against the definition, adjoint of the blur + decimation operator, orthonormal default spectral response for 1 to 12 MSI channels: all to float rounding.
- **Read against the cited code, from memory**: dense decoders, Swin and CST window masks, SwinIR, MST++, WTConv, MobileNetV4, SegNeXt, StarNet, LSNet, VMamba, Vim, SpectralFormer, MoE losses, FcaNet, FFC.

## Not reproduced
- FAHM computes its rotary angles in the autocast dtype. The rotation alone is wrong by up to 0.18 (81 tokens) and 1.4 (289 tokens) in bf16, but the output of the whole network changes by 0.8% against 0.5 to 0.6% with float32 angles: no visible effect was shown. Computing the angles in float32 would be safer.
- `noisy_load` (`moe_ffn`) clamps with 1e-9, which is 0 in fp16: no NaN could be provoked.
- `pool` with `k: 2, s: 1` makes the map one pixel larger. The docstring does not promise "same" size and every consumer accepts it.
- fp16 overflow of `non_local`, `cin` and `mambahsi_plus_block` was seen only for inputs scaled by 20.

## Not covered
- `sr_pg_stage` and `sr_unfold_out` were not built by the op sweep (they need a packed state; only the blur operator was checked), nor were 4 graph ops of ops_more.py (a2's area).
- Real CUDA runs, and torch.jit / ONNX export (not promised for single ops).
- Numerical comparison with the original repositories (`scripts/verify_*.py` need a network connection); motif mutation; `catalog.py` and `library.py` were only read.
- A complete `dlnet design` run with exported package: the affected networks were built and trained through `core.build_model` and `core.Trainer`.

## Fix phase (2.19.2)
All 8 findings are fixed: finding 01 is BUG-294, 02 is BUG-295, and so on up to 08, which is BUG-301 (`qa/reports/2.19.1/bugs/`).

**Ops whose network changes for the same spec** (an old entry of the run cache must not be used for them):
- `fused_mbconv` with `expand: 1`, when `out` differs from the input width, or when it is equal at stride 1. `expand: 1` with equal width and stride 2 is unchanged.
- `mbconv` with `act: hswish` and `se: 1`, for the expanded widths (input width x expand) where the two rounding rules differ; among multiples of 8 up to 1024 these are 40, 72, 80, 144, 208, 272, 336, 400, 464, 528, 592, 656, 720, 784, 848, 912, 976. In the search space with input widths 16 to 128: width 24 with expand 6 (32 -> 40).

`efficientvit_block` keeps its network and its float32 results; under bf16 or fp16 autocast its numbers change because the attention now runs in float32. SynFlow scores of `fahm` were None and are numbers now.

**Sources.** The torchvision rules quoted from memory above were read in the wheel torchvision 0.29.2 (`models/efficientnet.py`, `models/mobilenetv3.py`, `models/_utils.py`) and confirmed.
