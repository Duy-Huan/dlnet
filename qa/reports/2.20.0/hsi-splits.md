# Splits of `hsi` on the five scenes of `examples/hsi` (v2.20.0)

`hsi_data.make_split` with the defaults of each split, seeds 0 to 4 (ranges over the seeds), patch 5, 9 and 13, one CPU core, 2026-12-30. `block` is the default up to 2.19.2 with its search for a smaller block (`build`). The overlap is measured with `hsi_data._close`; `tests/test_hsi_splits.py` checks it against `scipy.spatial.cKDTree`. The training pixels of a class that is too small are kept (`--small-classes keep-train`); such a class counts as missing in validation and test.

| scene (classes) | patch | split | classes missing in train / val / test | too small for the patch | labelled pixels left out | validation pixels | smallest judged class: train / val / test | val or test patches that share pixels with training | seconds |
|---|---|---|---|---|---|---|---|---|---|
| Pavia University (9) | 5 | `disjoint` | 0 / 0 / 0 | - | 6 to 7 % | 6363 to 6551 | 252 to 284 / 142 / 312 to 484 | 0 % | 1.1 |
| Pavia University (9) | 9 | `disjoint` | 0 / 0 / 0 | - | 12 to 15 % | 6452 to 7282 | 33 to 284 / 33 to 237 / 253 to 430 | 0 % | 0.9 |
| Pavia University (9) | 13 | `disjoint` | 0 / 0 / 0 | - | 22 to 24 % | 6417 to 7067 | 100 to 211 / 48 to 142 / 105 to 392 | 0 % | 1.9 |
| Salinas (16) | 5 | `disjoint` | 0 / 0 / 0 | - | 14 to 15 % | 8113 to 8478 | 267 to 274 / 137 / 368 to 390 | 0 % | 0.8 |
| Salinas (16) | 9 | `disjoint` | 0 / 0 / 0 | - | 22 to 25 % | 10138 to 10926 | 134 to 229 / 134 to 209 / 272 to 328 | 0 % | 0.8 |
| Salinas (16) | 13 | `disjoint` | 0 / 0 / 0 | - | 31 to 36 % | 8399 to 11464 | 50 to 136 / 59 to 136 / 90 to 336 | 0 % | 0.7 |
| Indian Pines (16) | 5 | `disjoint` | 0 / 3 / 3 | 1, 7, 9 | 25 to 28 % | 1558 to 1947 | 5 to 12 / 5 to 12 / 5 to 32 | 0 % | 0.7 |
| Indian Pines (16) | 9 | `disjoint` | 0 / 4 / 4 | 1, 7, 9, 16 | 44 to 50 % | 792 to 1665 | 5 to 15 / 5 to 15 / 6 to 26 | 0 % | 0.5 |
| Indian Pines (16) | 13 | `disjoint` | 0 / 5 / 5 | 1, 7, 9, 13, 16 | 56 to 63 % | 656 to 1176 | 6 / 5 to 6 / 6 to 9 | 0 % | 2.8 |
| Botswana (14) | 5 | `disjoint` | 0 / 0 / 0 | - | 12 to 14 % | 531 to 599 | 12 to 25 / 11 to 14 / 25 to 43 | 0 % | 0.9 |
| Botswana (14) | 9 | `disjoint` | 0 / 0 / 0 | - | 18 to 21 % | 520 to 581 | 12 / 12 / 21 to 43 | 0 % | 1.0 |
| Botswana (14) | 13 | `disjoint` | 0 / 0 / 0 | - | 24 to 26 % | 541 to 593 | 6 to 12 / 6 to 12 / 25 to 38 | 0 % | 1.1 |
| KSC (13) | 5 | `disjoint` | 0 / 0 / 0 | - | 15 to 19 % | 905 to 1127 | 5 to 13 / 5 to 13 / 11 to 32 | 0 % | 0.6 |
| KSC (13) | 9 | `disjoint` | 0 / 1 / 1 | 7 | 19 to 21 % | 978 to 1065 | 12 to 20 / 12 to 20 / 15 to 34 | 0 % | 0.5 |
| KSC (13) | 13 | `disjoint` | 0 / 1 / 1 | 7 | 24 to 26 % | 822 to 1007 | 5 / 5 / 5 to 29 | 0 % | 0.6 |
| Pavia University (9) | 5 | `block` | 0 / 0 to 1 / 0 | - | 24 to 27 % | 1789 to 3225 | 8 to 137 / 0 to 80 / 222 to 553 | 0 % | 0.0 |
| Pavia University (9) | 9 | `block` | 0 / 0 to 2 / 0 | - | 46 to 57 % | 671 to 1825 | 10 to 86 / 0 to 27 / 94 to 349 | 0 % | 0.0 |
| Pavia University (9) | 13 | `block` | 0 to 1 / 0 to 3 / 0 | - | 64 to 69 % | 211 to 758 | 0 to 44 / 0 to 5 / 32 to 354 | 0 % | 0.0 |
| Salinas (16) | 5 | `block` | 0 / 0 to 5 / 0 | - | 20 to 30 % | 2464 to 2904 | 59 to 142 / 0 to 1 / 332 to 436 | 0 % | 0.0 |
| Salinas (16) | 9 | `block` | 0 / 2 to 6 / 0 | - | 38 to 55 % | 932 to 1660 | 17 to 50 / 0 / 216 to 349 | 0 % | 0.0 |
| Salinas (16) | 13 | `block` | 0 to 1 / 4 to 7 / 0 | - | 55 to 64 % | 374 to 822 | 0 to 12 / 0 / 101 to 308 | 0 % | 0.0 |
| Indian Pines (16) | 5 | `block` | 0 to 1 / 5 to 9 / 2 to 4 | - | 24 to 42 % | 328 to 1048 | 0 to 10 / 0 / 0 | 0 % | 0.3 |
| Indian Pines (16) | 9 | `block` | 3 to 5 / 6 to 10 / 2 to 4 | - | 46 to 55 % | 148 to 450 | 0 / 0 / 0 | 0 % | 0.2 |
| Indian Pines (16) | 13 | `block` | 5 to 7 / 9 to 12 / 3 to 5 | - | 65 to 76 % | 87 to 178 | 0 / 0 / 0 | 0 % | 0.2 |
| Botswana (14) | 5 | `block` | 0 to 1 / 5 to 8 / 0 to 1 | - | 24 to 46 % | 137 to 275 | 0 to 4 / 0 / 0 to 56 | 0 % | 0.1 |
| Botswana (14) | 9 | `block` | 2 to 5 / 6 to 10 / 0 to 2 | - | 46 to 70 % | 72 to 163 | 0 / 0 / 0 to 36 | 0 % | 0.1 |
| Botswana (14) | 13 | `block` | 4 to 9 / 8 to 12 / 0 to 3 | - | 69 to 77 % | 3 to 66 | 0 / 0 / 0 to 8 | 0 % | 0.1 |
| KSC (13) | 5 | `block` | 0 to 1 / 5 to 10 / 0 to 1 | - | 26 to 42 % | 97 to 350 | 0 to 7 / 0 / 0 to 46 | 0 % | 0.1 |
| KSC (13) | 9 | `block` | 0 to 3 / 7 to 12 / 0 to 2 | - | 49 to 65 % | 11 to 126 | 0 to 4 / 0 / 0 to 26 | 0 % | 0.1 |
| KSC (13) | 13 | `block` | 2 to 5 / 10 to 12 / 0 to 1 | - | 60 to 75 % | 13 to 96 | 0 / 0 / 0 to 7 | 0 % | 0.0 |

The classes in the column "too small" were also searched exhaustively: every pair of groups of 5 neighbouring pixels of the class (all start pixels, five tie orders) leaves fewer than 5 pixels that are a patch away from both.
