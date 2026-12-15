# DLNet documentation

Docs version: **2.3.0** (must match `version` in `pyproject.toml`; `python scripts/release.py check` verifies this).

DLNet takes a dataset (tables, images, segmentation masks, time series, hyperspectral images, graphs, user–item interactions) and returns the **Top-K PyTorch networks** that were trial-trained and honestly ranked against classical baselines, each network being a self-contained Python package (`model.py`, `train.py`, `config.yaml`, tests).

| Document | Contents | For |
|---|---|---|
| [user-guide.md](user-guide.md) | Installation, data formats, running each problem type, choosing the optimization objective, reading results, retraining, troubleshooting | users |
| [cli.md](cli.md) | Full reference of every command and option (generated from the code) | users |
| [architecture.md](architecture.md) | Architecture: pipeline, plugins, module zoo, search, package export | developers |
| [algorithms.md](algorithms.md) | Standard algorithms used (search, optimization objective, seed selection, proxies, hyperparameters), sources and measured results | advanced users, developers |
| [zoo.md](zoo.md) | Catalog of every zoo module (generated) | architecture designers |
| [ai-advisor.md](ai-advisor.md) | Optional AI connection: advisor (Claude Code, Codex, Gemini/Antigravity) (`--advisor`) | users who want AI involved |
| [ui.md](ui.md) | Dashboard (`dlnet ui`): five sections (Start, Designs, Lab, Files, Connect) to manage runs, models, jobs, logs, MCP server and AI clients; estimate before running (`dlnet plan`), light/dark, security | users who prefer a GUI |
| [lab.md](lab.md) | Training lab: trials, GPU and auto-installed PyTorch, Google Colab (sign-in, compute units), hyperparameter sweeps, reports through web / CLI / MCP, checklist for trying on a real GPU and Colab | users who do real training |
| [mcp-server.md](mcp-server.md) | DLNet as an MCP service over HTTP (`dlnet serve`): run the server, connect Claude Code / Codex / Antigravity, tools, jobs, security | users who drive DLNet with AI |

Related documents at the repo root: [`CHANGELOG.md`](../CHANGELOG.md) (changes by version), [`THIRD_PARTY.md`](../THIRD_PARTY.md) (module sources and results of checks against the original code), [`agent.md`](../agent.md) (plan, development rules, detailed measurements), [`skills/`](../skills/README.md) (workflows for human/AI developers).

## Update rules (summary, in full in `agent.md` §17)

- Every release: edit the affected pages, change the "Docs version" line above, and run `python scripts/gen_docs.py` to regenerate `cli.md` and `zoo.md`.
- `cli.md` and `zoo.md` are not edited by hand; the test `tests/test_docs.py` fails when they drift from the code.
