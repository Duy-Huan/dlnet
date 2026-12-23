# DLNet architecture

This document describes how DLNet is organized and which steps the data goes through. Algorithm details are in [algorithms.md](algorithms.md); usage is in [user-guide.md](user-guide.md).

## 1. The `dlnet design` pipeline

```mermaid
flowchart TD
    A[Data: CSV / npz / mat] --> B[Router picks a plugin<br/>plugins.route]
    B --> C[prepare: 60/20/20 split,<br/>normalize with TRAIN statistics]
    C --> D[profile + data card<br/>profile.py, datacard.py]
    C --> E[Classical baselines<br/>reference.py / plugin.reference]
    D --> F[Generate candidates<br/>model families + zoo presets + random samples]
    F --> G[Cost model: params, FLOPs, VRAM<br/>zoo/cost.py, --max-*]
    G --> H[Zero-cost proxy<br/>proxies.py, measure only]
    H --> I[Select / rank seeds: prior, meta kNN + portfolio,<br/>ZAP surrogate, optional AI advisor; seeds.py]
    I --> J[Search: successive halving<br/>or Hyperband, search.py]
    J --> K[Aging evolution on the zoo<br/>zoo/space.py]
    K --> L[Stage 2: multiple seeds / multiple splits]
    L --> M[Hyperparameter estimation<br/>hparams.py]
    M --> N[Rank by --objective<br/>objectives.py]
    N --> O[Export Top-K + leaderboard<br/>export.py]
    E --> O
```

The budget (`--budget`, seconds or epochs, `dlnet/clock.py`) is split as follows: at most 10% for proxies (counted from the start of the proxy step), the first 80% for search and evolution, the last 20% for hyperparameters. In successive halving each rung gets an equal share of the budget (any remainder carries over to the next rung); evolution runs only when enough budget is left for the children to reach 12 epochs; the budget left after search is used to bring the finalists to the same number of epochs (`equalize`), rerun the best finalist (`more_runs`), and then estimate hyperparameters (`--hparams`). A training run only starts when it is predicted to finish before the deadline of the stage (`search.Pace`: seconds per epoch measured on the trainer, or derived from FLOPs for candidates not yet trained; for an epoch budget it is exactly the number of epochs). If time runs out midway, DLNet still ranks whatever has finished and always has at least one result. `clock.stage()` records the seconds and epochs of each stage in the `budget` block of the leaderboard.

The installed program's GPU path (`dlnet/gpuenv.py`, `dlnet/handover.py`): `env setup` builds a virtual environment `~/.dlnet/gpu` with torch (the table of `envsetup.WHEEL_TABLE`) and the wheel of the same DLNet version; `packaging/entry.py` calls `handover.maybe()` before importing the CLI, which `execve`s into the environment when the marker `dlnet-gpu.json` has the running version (BUG-028).

In the installed (frozen) program `sys.executable` is `dlnet` itself, so DLNet never starts `sys.executable -m ...` or `-c ...` there: it uses `service.python()` (the program itself) or `run-script` (the bundled interpreter); a test sweeps `dlnet/**/*.py` for new uses (BUG-025).

Device (`--device`, `--amp`): `core.Trainer` puts the model on the device and copies the data there once per dataset (`Trainer.split`; for HSI it copies the whole cube and cuts patches on the GPU, `hsi_data.PatchStore.to`), uses autocast (bf16, or fp16 with `GradScaler`) and `channels_last` for images on CUDA. Hyperparameter estimation uses the trainer's device. The data card, proxies, surrogate, cost model (`meta` device) and classical baselines run on the CPU. The exported package has the same `core.py`, so `train.py --device/--amp` can also use the GPU.

The whole run sits inside `threads.limit(n)` (`--threads`): torch, OpenBLAS and the two OpenMP runtimes (torch, scikit-learn) are capped to the same number of threads, avoiding hangs when many processes compete for the CPU.

## 2. Code layout

| Path | Role |
|---|---|
| `dlnet/cli.py`, `cli_util.py`, `cli_tools.py`, `cli_schema.py` | `build_parser()` is the single source of every command and option; `cli_tools` holds the helper commands (welcome, quickstart, doctor, info, completion); `cli_schema` turns the parser into the dashboard forms |
| `dlnet/design_run.py` | The `design` pipeline itself (load, profile, reference, generate, seed selection, search, export); `cli.py` only parses and dispatches |
| `dlnet/plugins/`, `explore.py` (`dlnet advise`: dataset-to-method advice from the profile, the catalog and the meta vote), `doctor.py` (`dlnet doctor`, one report for the CLI, MCP and dashboard), `start.py` + `samples.py` (`dlnet start` with built-in samples per plugin), `plugins_cli.py` (`dlnet plugins`), `problem_spec.py` (the `problem_spec` profile entry), `leakage.py` | Everything that depends on the data type: `tabular.py`, `hsi.py`, `arrays.py` (image classification, segmentation, reconstruction; time series; graphs; recommender) |

Error reporting: every error a person can hit carries an id from `dlnet/errors.py` (cause and next step). `CliError` (CLI, exit code in `cli_util.py`) and `ServiceError` (MCP tools, dashboard) take `error_id=`; `tests/test_error_catalog.py` fails for a site without one. The modules copied into exported packages (`core.py`, `inference.py`, the `*_data.py` loaders) raise plain `SystemExit(message)` because they cannot import `dlnet`; the CLI maps those to `E-INPUT-INVALID`. A subprocess started by DLNet gets `cli_util.child_env()` (no bundle `LD_LIBRARY_PATH`), and a server run is stopped by SIGTERM like Ctrl-C (`cli_util.sigterm_as_interrupt`).
| `dlnet/core.py`, `array_data.py`, `hsi_data.py` | Load, split and normalize data; `Trainer` (AdamW, cosine, checkpoint selection by validation) |
| `dlnet/zoo/` | The module zoo and the architecture grammar (section 3) |
| `dlnet/toolbox/` (`registry.py`, `cli.py`, `hsi/` with `io.py`, `transform.py`, `spectral.py`, `unmixing.py`, `detect.py`) | Classical domain function toolboxes (pure NumPy/SciPy, separate from the trainable neural zoo): registry with `search`/`describe`, entry-point discovery (`dlnet.toolboxes`), CLI (`dlnet toolbox list\|doc\|search`), generated reference ([toolbox.md](toolbox.md)), and the first 13 HSI functions |
| `dlnet/vendor/` (`closure.py`, `ops.py`, `manifest.py`, `scan.py`, `bootstrap.py`, `cli.py`) | `dlnet vendor`: AST closure of a toolbox function, zoo block or standalone model (the approach of `standalone.py`), copied into a project's `lib/` with relative imports, `MANIFEST.json`, licence note and requirements; `add`, `sync`, `check`, `update` and the notebook bootstrap cells (experimental) |
| `dlnet/toolbox/` (`registry.py`, `cli.py`, `hsi/` with `io.py`, `transform.py`, `spectral.py`, `unmixing.py`, `detect.py`, `matching.py`, `enhance.py`, `segment.py`; MCP tool `dlnet_toolbox` in `mcp_tools_toolbox.py`) | Classical domain function toolboxes (pure NumPy/SciPy, separate from the trainable neural zoo): registry with `search`/`describe`, entry-point discovery (`dlnet.toolboxes`), CLI (`dlnet toolbox list\|doc\|search`), generated reference ([toolbox.md](toolbox.md)), and 23 HSI functions |
| `dlnet/paper/` (package: `card`, `official`, `package`, `compare`), `papers/` | Network cards from papers (YAML) → `graph` spec → package; fidelity levels A/B/C, `paper verify` compares against the original code |
| `dlnet/diagram.py`, `dlnet/notebook/` (`baselines.py`, `sync.py`, `template.py`, `runner.py`, `check.py`, `catalog.py`, `open_project.py`, `gitops_bridge.py`, `data_fetch.py`), `dlnet/example_cli.py`, `dlnet/examples_pkg/`, `dlnet/standalone.py` | SVG block diagram, Colab baseline notebooks (`baselines.py`), the example/notebook framework (`dlnet example` CLI, percent-script sync via optional `dlnet[notebook]`, `nbclient` runner, structure + `leakage.py` checker, packaged examples tree + `examples/INDEX.md` generator, external project opener that runs git init and creates or links the GitHub repository through `dlnet.gitops`), and the package's pure-PyTorch `model.py` |
| `dlnet/search.py` | Successive halving, Hyperband, multi-seed stage, run cache, diverse Top-K selection |
| `dlnet/objectives.py` | Optimization objectives: accuracy, params, flops, balanced (MnasNet), pareto (NSGA-II) |
| `dlnet/datacard.py`, `seeds.py`, `meta.py`, `surrogate.py` | Data features, seed selection, learning from earlier runs (kNN, portfolio, ZAP surrogate) |
| `dlnet/advisor.py` | Optional AI: advisor that calls an AI CLI ([ai-advisor.md](ai-advisor.md)) |
| `dlnet/mcp_schema.py`, `mcp_stdio.py`, `mcp_cli.py`, `mcp_clients.py`, `netutil.py` | Declarative tool definitions (JSON Schema 2020-12), the stdio transport (`dlnet mcp --stdio`), `dlnet mcp register <client>` and the client table, network helpers shared with `dlnet update` |
| `dlnet/mcp_http.py`, `mcp_server.py`, `mcp_schema.py` (tool schemas), `mcp_tools.py` + `mcp_tools_files.py`, `mcp_tools_lab.py`, `mcp_tools_explore.py`, `mcp_tools_skills.py`, `mcp_tools_example.py` (handlers; `mcp_tools_skills.py` serves `dlnet_skills` and `dlnet://skills/<name>`, `mcp_tools_example.py` serves `dlnet_example`), `mcp_util.py` (shared helpers), `service.py` | The `dlnet serve` MCP server: Streamable HTTP transport (authentication, sessions, SSE, file transfer), protocol layer (two MCP generations), isolated workspace and job queue ([mcp-server.md](mcp-server.md)) |
| `dlnet/skills/` (`__init__.py`, one `<name>/SKILL.md` per skill), `skills_cli.py` | The user skills (v2.7.0): short playbooks for AI agents, packaged as package data. `__init__.py` parses and lists them, `context_for(prompt, provider)` picks those whose triggers occur in a prompt (at most 3, 12,000 characters) for the chat runner, `client_dir` knows where claude, codex and agy look. `skills_cli.py` is `dlnet skills list / show / install / uninstall` (a `.dlnet-skill` marker keeps install from overwriting a skill someone else wrote). `tests/test_skills.py` ties every tool, `--option`, command and `E-` id named in a skill to the code. Not the developer playbooks of `skills/` at the repository root. |
| `dlnet/mcp_http.py`, `mcp_server.py`, `mcp_schema.py` (tool schemas), `mcp_tools.py` + `mcp_tools_files.py`, `mcp_tools_lab.py`, `mcp_tools_explore.py` (handlers), `mcp_util.py` (shared helpers), `service.py` | The `dlnet serve` MCP server: Streamable HTTP transport (authentication, sessions, SSE, file transfer), protocol layer (two MCP generations), 20 tools, isolated workspace and job queue ([mcp-server.md](mcp-server.md)) |
| `dlnet/chat/models.py`, `dlnet/chat/usage.py`, `dlnet/chat/handoff.py` (`dlnet/chat/__init__.py`) | chat building blocks (v2.7.0): live model pool (API, CLI, config, offline, TTL 300 s, source labels), usage-limit windows and per-session tokens of Claude/Codex/agy (unknown is `None`), handoff/fork/compact of a session on plain dicts; no HTTP and no process of an agent turn here ([ui.md](ui.md)) |
| `dlnet/ui_server.py` (HTTP handler) with `ui_state.py`, `ui_mcp.py`, `ui_app.py`, `ui_routes.py`, `ui_examples.py` (Examples page API: gallery, open, run, results), `ui_toolbox.py` (Toolbox page: function catalog, sample plots, SVG sanitiser), `example_runall.py` (the Run all job), `dlnet/ui/` (`index.html`, `app.js`, `app.css`, `i18n/en.json`) | optional web interface `dlnet ui` (v1.7): HTTP server on 127.0.0.1 only, per-session token, calls the same MCP tools (`mcp_tools.Service`); static plain-JavaScript page, English strings from `i18n/en.json`, colors via CSS variables for light/dark ([ui.md](ui.md)) |
| `dlnet/projects_service.py` | Service layer under the dashboard Projects pages (`/api/projects/*`): serves registered projects only, wraps `dlnet.gitops` (commit graph lane layout, hunk-level diff and revert, conflicts, branches, stash, versions, worktrees, GitHub card, project check), turns gitops errors into `ServiceError`s, never forces a push and offers no remote deletion; typed confirmations name the visibility ([ui.md](ui.md#projects)) |
| `dlnet/ide.py` | Optional local VS Code Server (`dlnet ide start|stop|status|url`): detects external `openvscode-server` or `code-server` on `PATH`, binds to `127.0.0.1` only with a mode-`0600` per-workspace token (`jobs/ide.token`, kept private), stops via process group, and returns Remote-SSH / Dev Containers guidance when neither binary exists; embedded by the dashboard Editor page (`#/editor`) with exact loopback `frame-src` CSP ([ui.md](ui.md)) |
| `dlnet/chat/` (`runner.py`, `store.py`, `mcp_wiring.py`, `permissions.py`, `cli.py`; `__init__.py` documents the API) | Chat sessions with the user's own agent CLI (v2.7.0): `store.py` keeps `<workspace>/chats/<uid>/{meta.json, messages.jsonl, events.jsonl, attachments/}` (create, list, rename, pin, delete, fork, one native session id per provider, last model, an offset-read event log); `runner.py` builds the argv of `claude`, `codex` and `agy` per permission level and effort, parses their output streams into normalized events (`start`, `notice`, `text`, `tool_call`, `tool_result`, `usage`, `error`, `done`) and runs one turn in a background thread (`start_turn` returns at once, `cancel_turn` kills the process group, resume of the native session falls back to a fresh one); `mcp_wiring.py` writes the throwaway per-turn MCP configuration with `dlnet mcp --stdio --workspace` (`mcp_clients.stdio_command`), never the user's client files; `permissions.py` maps the levels `ask` / `approve_safe` / `accept_edits` / `full` to the `readOnlyHint` / `destructiveHint` annotations of `mcp_schema`; `cli.py` is `dlnet chat`. `service.Workspace` write-protects `chats/` and keeps each `meta.json` private ([user-guide.md](user-guide.md#chat-with-an-agent-dlnet-chat)) |
| `dlnet/gitops/` (`repo.py`, `commit.py`, `branch.py`, `worktrees.py`, `resolve.py`, `versions.py`, `github.py`, `check.py`, `project.py`, `cli.py`) | Project repository management calling the user's `git` and `gh` via `cli_util.child_env()` (no tokens stored): status/diff/log/branches, selective commit, safety-checked push and backup-before-pull, branches and stash, git-ignored worktrees in `<repo>/.dlnet/worktree/<name>` with "newer edits elsewhere" detection, per-hunk conflict resolution (`mine`/`theirs`/`both`/`both-reversed`), version tags with non-destructive restore as a new commit, GitHub wrapper (public by default with `--private`, explicit visibility change, typed confirmation for delete/force-push), project health check (secrets, size limits, misplaced data, LFS hints, `.gitignore`), and CLI (`dlnet project|git|worktree|github|version`) ([user-guide.md](user-guide.md#projects-git-github-worktrees-and-versions)) |
| `dlnet/project/` (`template.py`, `skeleton.py`, `explog.py`, `manifest.py`, `runinfo.py`, `check.py`, `experiments.py`, `promote.py`) | Research project template behind `dlnet project new --dest/--git/--github`, `check`, `promote` and `exp new`: the generated layout (`skeleton.py` holds the file texts), the experiment log `experiments/LOG.md` (one machine-readable table), the data manifest with sha256 per file and the run record. `explog`, `manifest` and `runinfo` are stdlib-only (PyYAML for configs) and are copied verbatim into `src/<pkg>/lib/` of each project, so a generated project runs without DLNet; `check.py` adds the research rules on top of `gitops/check.py` ([user-guide.md](user-guide.md#research-project-dlnet-project-new---git)) |
| `dlnet/plan.py` | `dlnet plan` / tool `dlnet_plan`: estimates one `design` run (measures one training step per network, simulates successive halving against the budget) |
| `dlnet/stats.py`, `dlnet/latex.py` | compare papers with top-1: paired t-test over runs, Holm correction; `results.tex` table (booktabs) |
| `dlnet/toolbox/plot/` (`core.py`, `compare.py`, `diagnostics.py`, `run_data.py`, `cli.py`) | SVG-first, stdlib-only plotting and comparison toolbox (`Figure` with `.svg`, `.data()`, `.caption`, `.save()`, colour-blind-safe Okabe-Ito palette, light/dark CSS variables, no inline JS); Group 1 design comparison (using `dlnet/stats.py` and Demsar 2006 Friedman/Nemenyi), Group 2 classification diagnostics, and `dlnet plot list|show` |
| `dlnet/zoo/catalog.py` | The module catalog: one row per registered op (kinds, tags, source, licence, domains). `doc/zoo.md` is generated from it; `tests/test_zoo_catalog.py` is the composability gate (an op without metadata, failing `zoo.check` at two scales, or chaining with no neighbour fails the build). A source repo whose licence is in neither `LICENCES` nor `UNRECORDED` is a missing-metadata failure. `dlnet/zoo/reach.py` + `tests/test_zoo_reachability.py`: an op the grammar cannot pick by tag and no preset or family names fails (explicit short list `OUTSIDE_THE_GRAMMAR`), and two ops with one builder or equal kinds/space/source fail as duplicates |
| `dlnet/zoo/library.py` | The library plan (`PLAN`: source, licence, axis, status per candidate) and the library metrics; renders `doc/library-catalog.md` |
| `dlnet/zoo/ops_*.py` | Op families registered with `@op`: `ops_basic.py`, `ops_cnn.py`, `ops_seq.py`, `ops_vec.py`, `ops_graph.py`, `ops_gen.py`, `ops_sr.py`, `ops_hsi.py`, `ops_img.py`, `ops_domain.py`, `ops_graph2.py`, `ops_freq.py`, `ops_modern.py`, `ops_next.py` (+ `ops_next_mobile.py`), `ops_more.py` (+ `ops_more_fields.py`, `ops_more_img.py`), `ops_seq2.py`, `ops_v21.py`; `ops_prim_tensor.py` (tensor-network primitives split from `ops_prim.py`), `ops_paper.py` (primitives named by paper diagrams), `ops_hsisr_transformer.py` (HSI super-resolution transformer line: SwinIR RSTB, MST++ MSAB), `ops_hsisr_tensor.py` (tensor line: CP convolution, spectral subspace), `ops_text.py` (token embedding of the text plugin), `ops_deepinv.py` (DeepInverse DnCNN and DRUNet denoisers), `ops_tabm.py` (TabM-mini and TabM-packed ensembles), `ops_fla.py` (flash-linear-attention mixers: `gla_block`, `retention_block`, `hgrn2_block`, `gsa_block`, `rebased_block`, `linear_attn_block`), `ops_tensorly.py` (TensorLy-Torch layers: TT convolution `tt_conv`, tensor contraction layer `tcl`, tensor regression layer `tensor_regression` in CP / Tucker / TT form), `ops_pyg.py` (PyTorch Geometric layers on the dense adjacency: `cheb_conv`, `tag_conv`, `arma_conv`, `graph_conv`, `res_gated_graph_conv`, `transformer_conv`, `gated_graph_conv`, `ssg_conv`, `agnn_conv`, `le_conv`), `ops_inn.py` (`inn_coupling_block`, the CDDFuse invertible coupling written from the paper), `ops_hsisr_cst.py` (CST line: `cst_block`, `cst_stage`), `ops_hsisr_fusion.py` (fusion line: LR-HSI + HR-MSI blocks on a packed `[hsi | msi]` state, assembled by the `fusion_*` families), `ops_hsisr_hybrid.py` (hybrid line: unrolled proximal gradient with the blur + decimation operator), `ops_static.py` (the `static` card node: computations on the network's own tensors only). The versioned files (`ops_v18.py`, `ops_v21.py`) are historical names, not release gates |
| `dlnet/zoo/ops_prim.py` | (v1.8) primitive-layer library for paper cards and the importer: nearly all of `torch.nn` (conv / conv transpose per axis, all normalizations, activations, pooling, upsample, pad, embedding, LSTM / GRU) and tensor operations (reshape, permute, slice, select, chunk, reduce, operations with constants, fft); the `nd` kind for tensors that fit none of the existing kinds; nodes that merge several inputs (`add`, `sub`, `mul`, `div`, `concat`/`stack` along an axis, `matmul`, `attention`, `mha`, `einsum`, `linear_fn`, `conv_fn`); `param` (learnable parameter) and `static` (`StaticExpr`: a computation on weights only, such as a relative position bias table). Tag `primitive`: not picked by search |
| `dlnet/zoo/ops_lib.py` | (v1.8) layers of a library that published networks use as whole blocks: the shifted-window attention of Swin v1/v2, ported from torchvision |
| `dlnet/zoo/ops_v18.py` | (v1.8) efficient blocks for search, ported from timm and checked bit for bit: `pconv_block` (FasterNet), `gated_cnn_block` (MambaOut), `mobilevit_block`, `mobilevitv2_block`, `sdta_block` (EdgeNeXt) |
| `dlnet/paper_import/` (package: `layers`, `tracing`, `tables`, `static`, `graph`, `card`, `errors`) | (rewritten in v1.8) `torch.fx` + one real run: each node becomes a card line that records the original class name (`ref`); reused layers (`share`), merged/split batch axis, time-major tensors, large constants go to `.constants.npz`; (v1.8.1) tracing by real values when plain `torch.fx` fails (`_ConcreteTracer`), constants computed from sizes, in-place operations; `rebuild_check` / `copy_weights` (copies weights by layer name) are used by `paper verify` and `scripts/bench_import.py` |
| `dlnet/proxies.py`, `hparams.py`, `profile.py` | Zero-cost proxies; lr / batch / weight decay; intrinsic dimension |
| `dlnet/export.py`, `reference.py` | Output package, leaderboard, conclusion rules; classical baselines |
| `dlnet/ports.py` | (v2.10.0) the default ports in one place: dashboard 8780, MCP server 8781; `in_use`, `holder` and `busy_message` check a port before binding and name the program that holds it (no automatic fallback) |
| `dlnet/clock.py`, `threads.py`, `jsonsafe.py` | Budget clock and per-stage reporting; thread limits; standard JSON output (`NaN` → `null`) |
| `dlnet/mlflow_log.py`, `mlflow_cli.py` | MLflow tracking over REST with the standard library: `mlflow_log.py` is copied into every exported package next to `core.py` (never stops training: 3 s timeout, one warning, then off); `mlflow_cli.py` holds `<workspace>/mlflow.json`, `sync` and the design record |
| `dlnet/trials*.py`, `sweep*.py`, `report.py`, `envsetup.py`, `env_cli.py`, `colab*.py` | Training Lab: resumable trials, sweeps, reports, GPU scan and torch selection, Google Colab as a remote backend ([lab.md](lab.md)) |
| `dlnet/selfmanage.py`, `selfmanage_cli.py`, `manifest.py` | `dlnet update` / `dlnet uninstall`; hash manifest that stops a modified exported package from running |
| `dlnet/tensor.py`, `tensor_lora.py` | Tensor tools: unfoldings and CP / Tucker / TT decompositions with rank selection; tensor-factorised LoRA layers (`lora`, `tt`, `tr`, `kronecker`) |
| `dlnet/inference.py`, `zoo_model.py` | Templates that end up inside every exported package (`predict`, and `model.py` that rebuilds `config.yaml` with the zoo): self-contained, PyTorch only |
| `dlnet/hsi_sr_data.py` | Data of the hyperspectral super-resolution plugin (cube -> low/high-resolution tile pairs; `--task fusion`: also a simulated MSI, packed with the upsampled cube as `[hsi | msi]`, and `FusionTiles` for prediction); `dlnet/hsi_fusion_ref.py` is the classical low-rank fusion reference |
| `dlnet/unfold*.py`, `gan_*.py` | The `unfold` (LISTA) and `gan` (DCGAN) commands |
| `scripts/` | Checks against the original code (`verify_*.py`), measurements (`bench_*.py`), release, docs generation |

## 3. Module zoo

Every DLNet network is described by a JSON **spec** and built by `dlnet/zoo/core.py`.

- **Tensor kinds** (batch dimension not counted): `vec (D)`, `seq (T, D)`, `ser (C, T)`, `map (C, H, W)`, `vol (C, D, H, W)`, `graph (N, F+N)`, `ids (F)`.
- **Op**: a module with one input and one output, registered with `@op(name, kinds, kout, space, tags, source)`. `space` lists the valid parameter values; `tags` (`block`, `down`, `attn`, `stem`, `adapt`, ...) tell the grammar where the op may be placed. Catalog: [zoo.md](zoo.md).
- **Combinator**: `seq`, `res` (residual, with drop path), `par` (parallel branches: concat / sum / gate), `rep` (repeat), `moe` (mixture of experts: soft / top-k / product), `encdec` (multi-stage encoder + one of 11 segmentation decoders).
- **Static check**: `zoo.check(spec, kind, dims)` builds the network on the `meta` device (no memory cost) to infer shapes and the parameter count; an invalid spec is rejected before training.
- **Head**: `build_model` adds a classification / regression head (`cls`), a dense-prediction head (`dense`), or none (`none`).
- **Grammar** (`zoo/space.py`): samples random architectures of the correct kind, 9 mutations (change parameter, change op, insert, delete, wrap in residual, repeat, change width, turn into MoE, change decoder), crossover.
- **Presets** (`zoo/presets.py`): well-known architectures written as specs (ResNet, ResNeXt, DenseNet, MobileNet, EfficientNet, ConvNeXt, RegNet, Swin-like, ViT, GhostNet, RepVGG, PoolFormer, Res2Net, SKNet, ResNeSt, U-Net, Unet++, DeepLabV3+, ...).
- **Model families** (`zoo/families.py`): "configuration → spec" recipes for each domain (tabular, image, segmentation, timeseries, hsi, graph, recsys, reconstruction).
- **v1.4 additions** (`zoo/ops_more.py`): 21 modules that fill gaps found after auditing the zoo against timm, PyTorch Geometric, Time-Series-Library, FuxiCTR (linear / MLP time series, classic GNNs, CTR field interactions, Set Transformer, attention token pooling, the image blocks InceptionNeXt / FocalNet / PVTv2 / non-local / SimAM / BlurPool / GeM) and 13 families that use them; checked with `scripts/verify_more.py`.
- **Sources**: torchvision, timm, segmentation_models_pytorch, MONAI, rasbt/deeplearning-models, cortex, openrec, mamba; 63 blocks checked numerically against the original code ([THIRD_PARTY.md](../THIRD_PARTY.md)).

## 4. Plugins

`dlnet plugins` lists every plugin with its file formats, tasks, split unit and metrics ([plugins.md](plugins.md), generated from the registry). Every plugin must pass `tests/test_plugin_conformance.py`; `prepare` of every plugin also reports exact duplicates of training samples in validation or test (`dlnet/leakage.py`). A plugin (`dlnet/plugins/__init__.py: DomainPlugin`) implements: `detect` (confidence that the data belongs to it), `prepare`, `profile`, `generate` (model families), `zoo_input` (tensor kind for the zoo), `build_model`, `reference` (classical baseline with the same information), `reference_for` (a fair baseline for one configuration, for example PCA with the same code size for an autoencoder), the `train.py` template and the tests of the exported package.

| Plugin | Data | Main metric |
|---|---|---|
| `tabular` | CSV + `--target` | accuracy / balanced accuracy / RMSE |
| `hsi` | hyperspectral cube + ground truth (`.mat`, `.npz`, `.npy`) | OA, kappa |
| `image_classification` | `.npz`: `X (N,H,W[,C])`, `y (N,)` | accuracy |
| `image_segmentation` | `.npz`: `X`, mask `y (N,H,W)` | mIoU |
| `image_reconstruction` | `.npz`: `X` only | MSE, PSNR |
| `hsi_sr` | high-resolution hyperspectral cube (`.npz` with `hr`, or `.mat` / `.npy` with `--plugin hsi_sr`) | MPSNR; MSSIM, SAM, ERGAS |
| `timeseries` | `.npz`: `X (N,T[,C])`, `y` | accuracy / RMSE |
| `video` | `.npz`: `clip (N,T,H,W[,C])`, `y`, `video`; split by video, `vol` kind with time as depth | accuracy / RMSE |
| `pointset` | `.npz`: `points (N,P,D)`, `y`, `object`; split by object, permutation-invariant families | accuracy / RMSE |
| `text` | `.npz`: `text (N)` or `tokens (N,L)`, `y`, `document`; character vocabulary from the training documents, split by document | accuracy / RMSE |
| `anomaly` | `.npz`: `X` images, `anomaly (N,)` 0/1; autoencoder trained on normal images, stratified split | AUROC of reconstruction error |
| `forecasting` | `.npz`: `series (T[,C])`, `--lookback L --horizon H`; split in time order with a gap | RMSE (vs persistence) |
| `volume` | `.npz`: `vol (N,D,H,W[,C])`, `y (N)`, `subject (N)`; split by subject | accuracy / RMSE |
| `audio` | `.npz`: `wave (N,T[,C])`, `y (N)`, `recording (N)` (+ `sr`); split by recording | accuracy / RMSE |
| `graph` | `.npz`: `X (G,N,F)`, `A (G,N,N)`, `y (G)` | accuracy |
| `recsys` | `.npz`: integer `ids (N,F)`, `y` | RMSE / accuracy |

## 5. Output package

```
dlnet_out/
  leaderboard.md, leaderboard.json   ranking, baselines, conclusion, Pareto front, proxies, data card, budget
  baselines.ipynb                    Jupyter / Colab notebook: setup, data, diagram, training, comparison, reuse (dlnet/notebook.py)
  profile.json                       data profile
  reference/results.json             classical baselines
  top1_<family>/                     one standalone package per baseline
    model.py                          THE GENERATED NETWORK ITSELF, written in pure PyTorch (imports only torch): block code + the call that builds the network
    core.py  array_data.py            training loop and data construction (no dependency on DLNet)
    config.yaml                       spec, hyperparameters, how to rebuild the data
    architecture.svg                  paper-style block diagram drawn from the spec (dlnet/diagram.py)
    train.py                          full training: python train.py --data ...  -> model.pt, preprocess.json
    predict.py, inference.py          predict on a new file (original labels), export torch.export / ONNX
    report.md                         measurements, provenance, cost
    tests/test_model.py               shape check
```

**Standalone `model.py` (v1.0, `dlnet/standalone.py`).** Before v1.0, `model.py` was only `from zoo import build_model` together with a copy of the whole `zoo/` directory; the real network lived in the spec in `config.yaml`. Now `model.py` contains the source of exactly the layers the network uses (copied from `dlnet/zoo`, nothing extra) and a `build_model()` function that writes out the module tree as explicit constructor calls. How it is generated: build the network once while recording the `__init__` arguments of every module, rewrite the module tree as expressions, then follow the names to collect the sources. Before writing, the file is run and compared with the searched network: same parameter names and sizes, the same seed gives the same initial weights, the same output; the result is recorded in `report.md` ("identical"). A network that cannot be written this way keeps the old form (`model.py` + `zoo/`) and `report.md` states the reason. Old packages are converted with `python -m dlnet standalone <package directory>`; a trained `model.pt` can still be loaded because parameter names do not change. Limitation: an encoder–decoder segmentation network drags in the source of all 11 decoders (a file of about 750 lines).

A package has no weights right after export: the search result is the result of a short budget, so the package is retrained with `train.py`, which saves `model.pt` and `preprocess.json` (TRAIN normalization statistics, columns, classes; each data-building function writes a `preprocess` block). `inference.prepare_input` applies exactly those statistics to the new file.

Training recipe (`core.RECIPE`, `--recipe`): `modern` adds image augmentation (`Trainer._augment`: integer-pixel shifts and horizontal flips via one affine sampling operation on the device; segmentation masks are flipped together with the image) and label smoothing 0.1; `train_full` uses a 5 % linear warm-up and then cosine.

## 6. Evaluation principles

- Every fit step (normalization, PCA) uses only the train split; for HSI a block split is proposed to avoid leakage.
- Comparison against classical baselines with the same information; top-1 is recorded as "wins" only when it beats the best baseline on validation by more than the noise **and** beats every baseline on test by more than the sampling error of the test set.
- Only scores of models with the same number of epochs are compared (`search.equalize`, `search.final_order`); the noise of a single run is the sampling error of the validation set (`search.sampling_noise`).
- A candidate that raises an error or diverges (NaN/inf loss on every batch of an epoch, non-finite validation score) is dropped and recorded in `failed_candidates`, without stopping the run.
- Proxies and the seed-selection rule do not drop candidates without a measurement that justifies it (`agent.md` §16).

## 7. Testing

- Coverage **100 %** (since v1.9.0), measured over all tests: unit, regression, e2e, including CLI commands run in child processes (`coverage` with `patch = ["subprocess"]`). The CI job `coverage` fails below 100 %.
- `# pragma: no cover - <reason>` is only for lines CI cannot run: those that need a CUDA GPU (2 lines in `dlnet/core.py`) or run only on Windows (2 lines in `dlnet/service.py`).
- Regression tests (`pytest -m regression`): `tests/test_regression.py`, `test_regression_v18.py`, `test_regression_v19.py`. Each test fails on the code before the corresponding bug fix.
- Tests for refusal branches and fallback branches: `tests/test_cov_*.py`.
- **Run the same gates locally** (developer-facing, `scripts/ci_local.py`): `--quick`, the default, `--full` (all CI gates on Linux) and `--coverage`, which runs exactly the commands of the CI `coverage` job (`coverage run -m pytest -q -p no:cacheprovider`, `coverage combine`, `coverage report` with the 100 % floor for lines and branches; `coverage erase` first so old `.coverage.*` files are not combined). Add `--podman` to run any of them in the dev image. A branch reports `merge_ready` only when `--podman --full` and `--podman --coverage` are both green, and no second container may run on the same worktree while a gate runs.
- **The QA matrix** (`qa/matrix/`, run against the installed product): every flow in the inventory, every valid pair of axis values (now including the example, toolbox, plot, vendor, project, git, worktree, IDE and MLflow operations, failures such as a missing or signed-out `gh`, a git conflict, a hand-edited vendored file, no IDE or jupyter, a busy port and low memory), and ten user journeys (`J1`..`J9`, `J11`) each through every entry point that can drive them (CLI, dashboard, MCP). See `qa/matrix/README.md`.

HTTP servers (`ui_server.py`, `mcp_http.py`): an answer sent before the POST/PUT body was read goes through `netutil.settle_unread_body` (body up to 1 MiB read and dropped, else `Connection: close`), so a rejected request never corrupts the next one on a keep-alive connection.
