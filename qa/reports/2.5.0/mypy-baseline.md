# mypy baseline (2.5.0 line, measured 2026-12-15)

Command: `mypy` (configuration in `pyproject.toml`: `python_version = "3.10"`, `ignore_missing_imports = true`, no strict flags), mypy 2.4.1, `types-PyYAML`.

Result before any exemption: **197 errors in 38 of 107 checked source files**. The 69 other files are clean and stay clean: the gate (`mypy` in `ci.yml`, `scripts/ci_local.py --quick` and the release gate) fails on any error in a module that is not listed below.

The listed modules are exempt through `[[tool.mypy.overrides]] ignore_errors = true` in `pyproject.toml`. Tighten by fixing a module, then deleting it from that list and from this table (`tests/test_tooling_gates.py` fails when the two disagree).

| Module | Errors at baseline |
|---|---|
| `dlnet.ui_server` | 24 |
| `dlnet.mcp_clients` | 21 |
| `dlnet.mcp_http` | 20 |
| `dlnet.design_run` | 14 |
| `dlnet.paper_import.graph` | 11 |
| `dlnet.datacard` | 9 |
| `dlnet.array_data` | 8 |
| `dlnet.hsi_sr_data` | 8 |
| `dlnet.colab` | 7 |
| `dlnet.proxies` | 7 |
| `dlnet.service` | 7 |
| `dlnet.core` | 6 |
| `dlnet.gan_run` | 6 |
| `dlnet.cli_schema` | 5 |
| `dlnet.generate` | 4 |
| `dlnet.profile` | 4 |
| `dlnet.cli_util` | 3 |
| `dlnet.mcp_tools` | 3 |
| `dlnet.paper_import.card` | 3 |
| `dlnet.selfmanage` | 3 |
| `dlnet.unfold` | 3 |
| `dlnet.diagram` | 2 |
| `dlnet.mcp_server` | 2 |
| `dlnet.meta` | 2 |
| `dlnet.paper_import.tracing` | 2 |
| `dlnet.zoo.ops_prim` | 1 |
| `dlnet.cli` | 1 |
| `dlnet.mcp_tools_explore` | 5 |
| `dlnet.mcp_tools_files` | 5 |
| `dlnet.mcp_tools_lab` | 1 |
| `dlnet.ui_app` | 14 |
| `dlnet.ui_mcp` | 4 |
| `dlnet.zoo.ops_prim_tensor` | 56 |

Total: 197 at the 2.5.0 measurement, plus 87 in the modules added by the refactor merges (listed last).

shellcheck 0.10.0 over `packaging/linux/postinst`, `packaging/linux/prerm`, `packaging/macos/postinstall`, `scripts/hooks/pre-push` and `scripts/setup_env.sh`: 0 findings, so there is no exemption list for it.

Tightened since the baseline (annotation-only fixes, no behavior change; removed from the table above and from `pyproject.toml`): `dlnet.latex`, `dlnet.envsetup`, `dlnet.zoo.dense`, `dlnet.colab_runner`, `dlnet.search`, `dlnet.reference`, `dlnet.zoo.core`, `dlnet.zoo.ops_basic`, `dlnet.hparams`, `dlnet.sweep`, `dlnet.objectives`, `dlnet.unfold_run`, `dlnet.plugins.arrays` (1 error each). `dlnet.mcp_tools_lab` (1 error: `self.colab` is provided by another class) stays listed.
