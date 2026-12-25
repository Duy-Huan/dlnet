# skills/ — distilled procedures for DLNet

Each skill is a directory `skills/<name>/SKILL.md`. The frontmatter has `name`, `description` and `triggers` for searching.

> **Developer playbooks, not user skills.** The skills here are for the people and agents that **change DLNet's code**; they are not packaged. The skills for **using** DLNet (quickstart, design workflow, reading results honestly, troubleshooting, ...) live in `dlnet/skills/<name>/SKILL.md`, ship with the package, and are served by the MCP tool `dlnet_skills` and `dlnet skills list|show|install`.

**Rule (see `agent.md` §15):** before doing any task, read the table below, pick the best-matching skill and follow it. If no skill matches, do the task, then add a new skill here.

Quick search:

```bash
grep -ril "<keyword>" skills/*/SKILL.md      # e.g.: plugin, split, leakage, branch
```

| Skill | Use when | Keywords |
|---|---|---|
| [add-domain-plugin](add-domain-plugin/SKILL.md) | Adding a new data type (image, timeseries, ...) | plugin, domain, detect, prepare, loader |
| [add-model-family](add-model-family/SKILL.md) | Adding a model family / module to a plugin's library | model, family, library, tensor, Tucker, TT, SPACE |
| [evaluate-honestly](evaluate-honestly/SKILL.md) | Splitting data, choosing reference baselines, concluding "win/no win" | split, leakage, reference, verdict, acceptance |
| [run-on-real-data](run-on-real-data/SKILL.md) | Trying DLNet on real data and reporting results | experiment, dataset, budget, report |
| [fix-ranking-noise](fix-ranking-noise/SKILL.md) | Top-K ranking is unstable / val is noisy | ranking, noise, cross-validation, seeds |
| [test-first](test-first/SKILL.md) | Any feature, fix or refactor: write the failing test first, then the code; prove line and branch coverage | test first, TDD, red green, coverage, branch |
| [audit-and-regression](audit-and-regression/SKILL.md) | Auditing code, adding regression tests, fixing CI | audit, regression, test, bug, CI |
| [git-dev-main](git-dev-main/SKILL.md) | Commit, push, CI/CD, merge | git, branch, dev, main, CI, promote |
| [release](release/SKILL.md) | Releasing a version, updating CHANGELOG, tagging | release, version, tag, changelog, semver |
| [release-qa](release-qa/SKILL.md) | QA of the DLNet installed in the Toolbx after a release: `python qa/release_qa.py`, results.json, the stable verdict, what to do on FAIL | release QA, installed, toolbox, stable, results.json, BLOCKED |
| [quality-audit](quality-audit/SKILL.md) | Running the quality-audit agent team (reliability, cutting edge, feasibility, algorithm) per `qa/CHECKLIST.md` | quality, audit, QA, checklist, agent team |
| [gpu-device](gpu-device/SKILL.md) | Writing/checking code that runs on GPU (CUDA, MPS) when no GPU is available; mixed precision | gpu, cuda, device, meta, amp, bf16 |
| [setup-env](setup-env/SKILL.md) | Creating/fixing the Python environment, installation, requirements | venv, environment, install, requirements, selfcheck |
| [implement-standard-algorithm](implement-standard-algorithm/SKILL.md) | Adding/fixing network-quality or hyperparameter estimators following the standard algorithm | proxy, hyperparameter, lr, batch, SynFlow, ZiCo, Hyperband |
| [find-verify-papers](find-verify-papers/SKILL.md) | Finding and downloading papers into `ref/` | paper, arXiv, ref |
| [deep-unfolding](deep-unfolding/SKILL.md) | Adding/fixing unfolding networks for inverse problems, compared against the original iterative algorithm | unfolding, LISTA, ISTA, inverse problem |
| [meta-recommender](meta-recommender/SKILL.md) | Using, measuring and fixing the recommender that learns from the results store | meta-learning, meta store, family order |
| [module-zoo](module-zoo/SKILL.md) | Adding modules to the zoo, extending the grammar / mutations, cross-checking against original code, running architecture search | zoo, op, grammar, mutation, evolve, backbone |
| [seed-selection](seed-selection/SKILL.md) | Analyzing image data, context, choosing seed architectures, Hyperband, aging evolution | seed, datacard, context, hyperband, portfolio |
| [ai-advisor](ai-advisor/SKILL.md) | Optional AI: advisor (Claude Code, Codex, Gemini/Antigravity), MCP server `dlnet mcp` | AI, advisor, MCP, claude, codex |
