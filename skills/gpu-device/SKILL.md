---
name: gpu-device
description: Write and check code that runs correctly on GPU (CUDA/MPS) when no GPU is available - rules for creating tensors on the right device, checking with the meta device, mixed precision.
triggers: gpu, cuda, device, mps, amp, mixed precision, bf16, fp16, channels_last, meta device
---
# Code that runs on GPU (even when the machine has no GPU)

Background: `agent.md` §9.3. Device and precision live in `dlnet/core.py` (`pick_device`, `amp_dtype`, `Trainer`), which is copied into every exported package.

1. **New zoo op / new model**: every tensor created in `forward` must follow the input's device: `torch.arange(n, device=x.device)`, `torch.zeros_like(x)`, `x.new_ones(...)`, or `register_buffer` in `__init__`. Do not call `.cuda()` or `.to("cuda")` inside a model.
2. **Check without a GPU**: run `forward` in train and eval mode on the `meta` device (`m.to("meta")(x.to("meta"))`). `meta` reports "not on the expected device" just like CUDA when CPU tensors are mixed in. `tests/test_device.py::test_zoo_architectures_create_no_cpu_tensor_in_forward` does this for the zoo grammar; when adding a new tensor kind, add it to the test's parameters.
3. **New training loop** (outside `core.Trainer`): get data through `Trainer.split` / `Trainer.batch_of`, or copy the batch to `next(model.parameters()).device`; check with `Trainer(..., device="meta").fit(1)`.
4. **Mixed precision**: compute the loss on `out.float()`; float16 needs a `GradScaler` (already in `Trainer`); bf16 does not. Try on CPU with `--amp bf16` / `--amp fp16` (slow, only to check the code path).
5. **Do not change the CPU path**: after editing `core.py`, compare the leaderboard of the same command (`--budget Nep --threads 2 --no-cache`) with the previous version: it must be bit-for-bit identical.
6. **Honest reporting**: if it has not run on a real GPU, state "not measured on GPU"; do not infer speed from CPU.
