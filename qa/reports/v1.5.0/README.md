# v1.5.0: ranking successive-halving rounds with TSE

Question: when successive halving cuts candidates after the first round, does ranking by validation
score (the default) or by the rate of training-loss decrease (TSE, Ru et al., NeurIPS 2021, original
code rubinxin/TSE@5f55142) keep better networks?

## 1. Early correlation with the score after 6 epochs

`rung_signal_study.py` (raw data) and `rung_signal_analyse.py` (analysis), results in
`rung_signal_study.txt`. 7 runs (mnist3k ×2, fashion3k ×2, cifar10_3k, textures, shapes), each with
24 candidates drawn at random from the zoo. Target: validation score after epoch 6.

| Signal | Spearman | Keeps the best network (keep 1/3) | Regret when keeping 1/3 |
|---|---|---|---|
| val after 1 epoch | 0.44 | 3/7 | 0.0059 |
| TSE after 1 epoch | 0.60 | 4/7 | 0.0099 |
| val after 2 epochs | 0.70 | 5/7 | 0.0029 |
| val+TSE (Borda) after 2 epochs | 0.72 | 5/7 | 0.0046 |
| best zero-cost proxy (synflow) | 0.51 | 4/7 | 0.0066 |

TSE ranks the **whole group** better than val at the same number of epochs. But val keeps the **top
part** better: the lowest regret is val after 2 epochs. Successive halving only needs to keep the
top part right.

## 2. End to end: `dlnet design` with `--rung-score val` and `val+tse`

`scripts/bench_rungs.py`, results in `rung_score_bench.json`. Budget 150 epochs, `--zoo 40`,
`--threads 4`, seed 0, CPU. Three datasets, one run per method for each.

| Data | Method | Top-1 | Val | Test |
|---|---|---|---|---|
| fashion3k | val | mobilenetv2 | 0.8538 | 0.8377 |
| fashion3k | val+tse | mobilenetv2 | 0.8538 | 0.8377 |
| cifar10_3k | val | mobilenetv2 | 0.6166 | 0.6077 |
| cifar10_3k | val+tse | mobilenetv2 | 0.6166 | 0.6077 |
| shapes | val | zoo_unet_res_block | 0.9969 | 0.9985 |
| shapes | val+tse | zoo_unet_res_block | 0.9969 | 0.9985 |

Both methods give the same top-1 and the same networks in the final on all three datasets. With 150
epochs only about 10 candidates are trained, the first round keeps 4, and the best network passes
under both rankings. The original plan was 2 repetitions and an additional `screen` method (a
1-epoch screening round). It was cut down because each run takes about 15–23 minutes on CPU, and the
whole set would take nearly 7 hours.

## Conclusion

- No end-to-end benefit could be measured. **The defaults stay `--rung-score val`, `--rungs 4,12,30`.**
- `tse` and `val+tse` remain available for when the first round is very short (1 epoch), when val is
  still noisy. There TSE ranks the whole group better (0.60 versus 0.44), but no end-to-end
  measurement shows a better top-1 yet.
- Limitations: small image data (3k samples), one seed, CPU. Not yet measured on HSI, tabular, time
  series, or with a larger budget, when more candidates must compete in the first round.
