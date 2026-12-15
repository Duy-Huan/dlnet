---
name: meta-recommender
description: Use, measure and fix the meta-learning recommender (the results store of earlier runs votes on the model family order).
triggers: meta-learning, meta store, recommender, warm start, family order, leave-one-out
---
# Meta-learning recommender (agent.md §14.3)

1. Code: `dlnet/meta.py`. Enable with `dlnet design --meta-store <file.jsonl>`: before the search, the k nearest datasets (same plugin, by normalized meta-features) vote on the **order** of model families; after the run, this run is appended to the store.
2. The recommender only **orders**, it never drops a family. To let it drop candidates, a measurement is required first (rule §16.1 items 4-5).
3. Measure: `python scripts/bench_meta.py` (leave-one-dataset-out, compared with the global order and with random). Record the measurements in `agent.md` §14.3 and `CHANGELOG.md`; state the number of datasets.
4. Adding a meta-feature: edit `meta.features` (taken from `profile.json`), keep the old order at the head of the list; old records with a different number of features are skipped when comparing distances.
5. The "best family" label comes from the validation score of round 1 (few epochs), so it is noisy. Do not draw conclusions from fewer than a few dozen datasets.
6. Tests: `tests/test_arrays.py` (the meta part). When done, follow the `git-dev-main` skill.
