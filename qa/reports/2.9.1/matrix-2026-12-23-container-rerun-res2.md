# QA matrix run - DLNet 2.9.1 on container

Date: 2026-12-23  
Fedora: Fedora release 45 (Forty Five)  
dlnet: dlnet 2.9.1  

Totals: 1 PASS, 2 FAIL, 0 SKIPPED, 0 NOT RUN, 0 PENDING, 0 UNEXPECTED PASS

Skips are explained in the Detail column; `NOT RUN` rows are the human tier (steps in matrix.md).

| ID | Group | Tier | Result | Detail |
|---|---|---|---|---|
| RES2-digits | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/ |
| RES2-hsi | RES2 | automated | FAIL | exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/ |
| RES2-timeseries | RES2 | automated | PASS | 319s |

## Not automated (human tier or not run)


## FAIL RES2-digits: researcher journey on scikit-learn digits as 8x8 images (1797), image plugin: design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_DIGITS DONE ok=\d+ bad=0/

```
OK classical reference baselines are listed
OK the leaderboard has a Verdict section
OK the verdict names the best reference and the noise
BAD the verdict states win / no win in words: 

**Indicative, single seed.** top1 has one run, so its +/- is only the sampling error of the validation set and the seed-to-seed spread is unknown (it can be several times larger). Val margin 0.02254 vs noise 0.00528; test margin 0.01359 vs noise 0.00519: the margins exceed the noise (a possible wi
NOTE verdict: does not clearly beat random_forest (val margin 0.02254, noise 0.00528, test margin 0.01359)
NOTE top1 top1_zoo_conv_bn_act_pool: val 0.99155 +/- 0.00528, test {'accuracy': 0.99457, 'balanced_accuracy': 0.99444, 'kappa': 0.99396, 'score': 0.99457}, params 103466
OK every warning tells the researcher what to do (budget, flag or action)
NOTE warning: Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
NOTE warning: The Top-K models have different numbers of runs ([1, 2]): compare their means with care.
NOTE warning: Only 16 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
OK the Budget section records the thread count of the run (the user guide says it does; the result depends on it)
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 3s
OK predict.py writes predictions
OK the two epoch-budget designs finish
BAD same seed, -b 400ep: the leaderboard repeats exactly: top-1 differs: top1_zoo_se val 0.99249 test {'accuracy': 0.99547, 'balanced_accuracy': 0.9954, 'kappa': 0.99497, 'score': 0.99547} vs top1_zoo_se val 0.99249 test {'accuracy': 0.99366, 'balanced_accuracy': 0.99354, 'kappa': 0.99295, 'score': 0.99366}
OK same seed with --threads 1: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (400ep): top1 top1_zoo_se 0.9925 vs top1_vgg 0.9930 (noise 0.00528)
RES2_DIGITS DONE ok=17 bad=2
```

## FAIL RES2-hsi: researcher journey on a seeded synthetic HSI scene (48x48, 30 bands, 6 land-cover regions): design with a real budget, verdict, Top-1 package, seed repeat, classical baseline

Reason: exit 1, expected 0; output does not match /RES2_HSI DONE ok=\d+ bad=0/

```
**Inconclusive: the test numbers are optimistic.** The extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs; no win over the reference is declared from them. Run with --cv-splits 1 for an honest test.

top1 was ranked at 30 epochs, not
BAD the verdict states win / no win in words: 

**Inconclusive: the test numbers are optimistic.** The extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs; no win over the reference is declared from them. Run with --cv-splits 1 for an honest test.

top1 was ranked at 30 epochs, not
NOTE verdict: does not clearly beat svm_rbf_spectral (val margin -0.01042, noise 0.22869, test margin -0.04453)
NOTE top1 top1_zoo_ghost_bottleneck: val 0.82292 +/- 0.22869, test {'accuracy': 0.8101, 'balanced_accuracy': 0.74067, 'kappa': 0.75924, 'score': 0.8101}, params 13774
BAD every warning tells the researcher what to do (budget, flag or action): ['With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.', 'Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).']
NOTE warning: With a block split (--split block) validation and test are different spatial blocks, so the validation ranking may not transfer to test (different areas can differ in class mix and spectra); read the test margin with that in mind.
NOTE warning: Optimistic test numbers: the extra splits of this data type re-split all rows, so some test rows were used to select the architecture and epochs. The beats-reference verdict does not use them (needs a single split).
OK the Budget section records the thread count of the run (the user guide says it does; the result depends on it)
OK results.tex and the training notebook are written
OK a top1 package is exported
OK the package's own tests pass (run without pytest, which the bundle lacks)
OK train.py trains the package on the data
NOTE train.py 6 epochs: 2s
OK predict.py writes predictions
OK the two epoch-budget designs finish
OK same seed, -b 200ep: the leaderboard repeats exactly
OK another seed: the top-1 score stays within 3 x the reported noise
NOTE seed 1 vs seed 2 (200ep): top1 top1_cnn1d 0.8016 vs top1_zoo_dw_sep 1.0000 (noise 0.21677)
RES2_HSI DONE ok=15 bad=3
```
