# DLNet 0.19.0 quality audit — summary report

A team of 4 audit agents following [`qa/CHECKLIST.md`](../../CHECKLIST.md). Detailed reports:
[reliability](dlnet-reliability-auditor.md) ·
[cutting edge](dlnet-sota-auditor.md) ·
[feasibility](dlnet-feasibility-auditor.md) ·
[algorithms](dlnet-algorithm-auditor.md).

**Measurement conditions.**
- A machine with 4 CPUs and no GPU, shared among the 4 agents; every command ran with `--threads 1` and epoch budgets (mostly 60–400 epochs).
- Real data: MNIST, Fashion-MNIST, CIFAR-10 (3k subset), digits, breast_cancer, wine, diabetes, Indian Pines.
- Segmentation, graph and recommender used synthetic data.
- Conclusions apply only to **small budgets on CPU**; large budgets and GPU were not measured.

**The coordinator re-ran the following itself to confirm** the critical findings:
- Hyperband crashes through the standard CLI.
- The final ranking mixes models trained for different numbers of epochs (`cli.py`, `results = results + res`).
- There is no candidate failure isolation: `search.py` does not catch exceptions during training.
- The training loop has no augmentation, label smoothing, warmup or EMA.
- The `best-small` label is wrong (`search.py:347`).
- The exported package does not save weights.

## 1. Scoring table

| Group | PASS | PARTIAL | FAIL |
|---|---|---|---|
| R. Reliability | R3 | R1, R2, R5, R7, R8, R10 | R4, R6, R9, R11 |
| C. Cutting edge | — | C1, C3, C4, C6 | C2, C5 |
| F. Feasibility | F2, F8 | F1, F3, F5, F6, F7 | F4 |
| A. Algorithms | A6, A7, A8 | A1, A3 | A2, A4, A5, A9 |
| **Total (34)** | **6** | **17** | **11** |

**Overall assessment:**
- **What works well:**
  - DLNet runs on all 8 kinds of data.
  - Results are reproducible.
  - No leakage was seen in the fit steps.
  - The "does not beat the baseline" conclusion is honest.
  - MCP and the advisor work.
  - The algorithm formulas match the papers.
- **Weaknesses:** the "decision-making" layer is not yet trustworthy at realistic budgets. The ranking is nearly noise, the top-1 is often trained for only 4 epochs, and many "smart" mechanisms have no measurable benefit yet: seed selection, evolution, hyperparameter estimation.
- The **architectures** are modern enough for images. The **training recipe** is outdated, and there are no pretrained models yet.

## 2. The weak parts

### Critical: wrong results or crashes

| # | Problem | Evidence |
|---|---|---|
| S1 | `--scheduler hyperband` crashes (`KeyError: 'val0'`) when the budget clock hits exactly the deadline: a new bracket is still opened and then no candidate is trained | `search.py:275` uses `>` instead of `>=`, the error is at `search.py:305`. The agent hit it in 5/5 runs; the coordinator reproduced it through the standard CLI with `mnist14 --budget 150ep --seeds 16 --scheduler hyperband --evolve 0` |
| S2 | One failing candidate crashes the whole run; a candidate with `NaN` val breaks the sort and pushes the wrong top-1 | An exception in `fit` → exit code 1, no leaderboard. On diabetes, a NaN candidate ranked 2nd, and the top-1 (−54.47) was worse than rank 3 (−52.12) |
| S3 | The final ranking mixes 4-epoch models with 12-epoch models (the first generation with evolution); the Pareto front too; the leaderboard has no epoch column | `cli.py` concatenates `results + res`; seen on fashion3k, mnist14, digits |
| S4 | "+/- 0.0" with only 1 run, but no warning. The "indistinguishable" group then separates every difference, even a 1-sample val difference. The `most-stable` role is assigned based on std 0 | At 150–400 epochs every finalist has only 1 run; `search.py:331` |
| S5 | The `best-small` label can be assigned to a model **larger** than the top-1 | `search.py:347`; seen in 3/10 leaderboards (mnist3k: 171k versus 72k parameters) |
| S6 | A numeric column mixed with strings is one-hot encoded into 133 columns with no warning; test 0.54 instead of about 0.95 | `core.py:34` |

### Important: reduce quality or usability

| # | Problem | Evidence |
|---|---|---|
| Q1 | **The ranking is nearly noise.** The top-1 is in the top-3 of both other seeds in only 1/5 sets. Spearman between the search ranking and the retraining results ranges from −0.53 to 0.20 | R4, R6 |
| Q2 | **The budget is spread thin.** At 150 epochs, no candidate reaches round 30; the top-1 has 4–12 epochs. The default has 76 image candidates, but only 8 are trained at 80 epochs | A9, F6, C3 |
| Q3 | **Hyperparameter estimation does not help and is expensive.** 0/15 proposals accepted; this stage takes 39–57 % of real time. The proposed lr is 10–20 times the lr that was found. The LR range test and gradient-noise measurement are not counted in the epoch budget (fashion3k 150ep ran for 1744 s) | A5, R7 |
| Q4 | **Seed selection is no better than random.** The hand-written prior has a **negative** Spearman (−0.25 to −0.37) but still has weight 1. The prior + ZAP combination that `design` actually uses (+0.54) is worse than ZAP alone (+0.66) | A2, A6, A7 |
| Q5 | **Evolution loses on test in 5/5 pairs** (mean −0.019) at small budgets; Hyperband loses to SH (−0.015 test) | A3, A4 |
| Q6 | **The training recipe is outdated**: no augmentation, label smoothing, warmup, EMA or mixup. Ablation on a standard network: removing augmentation and label smoothing lowers test by 2.3 points (Fashion) and **17.3 points (CIFAR)** | C2 |
| Q7 | **The output package is not immediately usable**: it does not save weights, normalization statistics or the class list; there is no `predict.py`; `train.py` only runs from inside the package directory | F5 |
| Q8 | **Error messages**: only 8/16 common errors point to a fix; 10/26 bad-input cases give a traceback or a misleading message (an `.npz` with wrong keys is wrongly routed to the HSI plugin) | F4, R8 |
| Q9 | **HSI `--split pixel` by default** has 99.6 % of val/test pixels inside patches of train pixels (spatial leakage) with no warning. The "win" rule has no noise threshold on test | R1, R2 |
| Q10 | **No pretrained or foundation model** (timm/DINOv2, TabPFN) | C5 |

### Nice to have
- The installation docs lead CPU users to download multi-GB CUDA torch, and the Python versions stated are inconsistent (F1).
- 7 places where the documentation deviates from the code (F3).
- The leaderboard does not say how many candidates were actually trained (F7).
- Missing strong 2023–2025 families: TabM/PLR for tabular, PatchTST/iTransformer for series, Mamba-HSI/SSFTT for HSI, graph transformer, DCNv2/SASRec (C1).
- No ONNX, `torch.compile` or quantization yet; the exported package does not fuse RepVGG itself (C6).
- Two deviations from the paper not yet recorded: the lr of the LR range test and the final round 30 versus 36 (A1).

## 3. Proposed upgrade roadmap (in priority order)

Effort: S ≈ a few hours, M ≈ 1–2 days, L ≈ several days.

### Milestone 1 — Fix wrong results (P0, each item S, regression test first)
1. Fix the Hyperband crash (S1); add a test with an epoch budget that hits the deadline exactly.
2. Candidate failure isolation: catch exceptions and non-finite val, drop that candidate and record it in the leaderboard (S2).
3. **Rank only at the same number of epochs**: bring finalists to the same round before ranking, or rank by epoch group; add an epoch column (S3). Following the principle of successive halving (arXiv:1502.07943).
4. Honest noise when there is only 1 run: estimate the binomial noise of accuracy on the val set (`sqrt(p(1−p)/n_val)`) in place of std 0; add a warning; do not assign `most-stable`; fix `best-small` (compare with the top-1); the verdict gets a noise threshold on test (S4, S5, Q9).
5. Warn when a numeric column is one-hot encoded because of mixed strings; warn on HSI pixel splitting (S6, Q9).

### Milestone 2 — Spend the budget in the right place (P1, S–M)
6. **Candidate pool by budget**: choose the number of candidates so that finalists reach at least round 2–3. Report "x/N candidates trained, top-1 has k epochs" and warn when k < 12.
7. Hyperparameter stage: off by default at small budgets, accept proposals only with ≥ 2 seeds, use lr ≈ minimum/10 (Smith, arXiv:1506.01186), and count the estimation time in the budget.
8. Seed selection: remove the hand-written prior from Borda (or learn the weights on LODO); use ZAP + kNN (arXiv:2206.08476).
9. Evolution and Hyperband: enable only when the budget is sufficient; in the long run replace with ASHA (arXiv:1810.05934).

### Milestone 3 — Better output networks (P1, M)
10. **A modern training recipe per domain**:
    - Images: random crop, flip, label smoothing, warmup + cosine, EMA, optional mixup/cutmix; for segmentation, geometric augmentation applied to the image and mask together.
    - Series: jitter, scaling.
    - Tabular: label smoothing or dropout.

    Measure before and after with the audit team itself (C3).
11. **An immediately usable output package**: `model.pt`, `preprocess.json` (normalization statistics, classes, columns), `predict.py`, `train.py` that runs from any directory, RepVGG/Conv-BN fusion at export, ONNX.
12. **Error messages and early input validation** for the 16 + 26 cases the team listed.

### Milestone 4 — Cutting edge (P2, M–L)
13. **Pretrained / foundation models**: fine-tune from timm or DINOv2 for images; TabPFN v2 (Nature 2025) as a baseline and candidate for small tabular data.
14. **New families**: TabM + PLR embedding (arXiv:2410.24210); PatchTST (arXiv:2211.14730), iTransformer (arXiv:2310.06625); Mamba for HSI (arXiv:2404.18401); graph transformer; DCNv2, SASRec.
15. **Model-based, multi-fidelity search**: DEHB (arXiv:2105.09821) or BOHB (arXiv:1807.01774), PriorBand (arXiv:2306.12370), learning-curve extrapolation (LC-PFN), parallel ASHA when GPUs are available.
16. **Measure on GPU** when a machine is available: speed, bf16 versus fp32, estimated versus actual VRAM.

Each milestone ends with a re-run of the audit team; the done criterion is that the corresponding IDs move to PASS.
