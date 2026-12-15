---
name: audit-and-regression
description: Audit source code, turn every bug found into a regression test (red first, green after) and keep the test in CI.
triggers: audit, regression, test, bug, CI, review, flaky, coverage
---
# Audit and regression tests

1. **Audit by reading the code**, along the risk groups already seen in DLNet:
   - Data leakage (fitting on all data, imputing with global statistics, patches/windows touching another split).
   - Time budget (running out of time before there is a result, comparing different epoch counts).
   - Destructive operations (deleting the `--out` directory).
   - Empty or too-small splits, empty candidate lists (obscure IndexError).
   - An exported package that cannot run on its own, or that rebuilds different data than at search time.
2. **Write the test first and show it red**, then fix the code, then show it green. A test that is red because of its own bug (wrong fixture) is fixed in the test, not in the code.
3. Tests go in `tests/test_regression.py` (marker `regression`) with a docstring starting `Was: ...` describing the old bug. Tests that run the CLI and the exported package go in `tests/test_e2e.py` (marker `e2e`). Simulated data uses fixtures in `tests/conftest.py`, nothing is downloaded.
4. Besides bugs, also pin down rules that must not drift: the truth table of `verdict`, golden values (kappa, TTLinear formula, PatchStore), determinism of the split.
4b. **Coverage**: `coverage run -m pytest -q && coverage combine && coverage report` (configured in `pyproject.toml`, also counts CLI commands run in subprocesses; `fail_under` is a floor that may only be raised). Find modules/branches that never run and write tests for **results the user sees** (error messages, output files); do not write tests just to raise the number. Branches that can never run are deleted.
4c. **Tests independent of machine speed**: any test asserting quality after `design` must use an epoch budget (`--budget 240ep`), not seconds; a seconds budget is only for checking timeout behaviour.
5. Run exactly like CI: `ruff check . && ruff format --check . && python3 -m pytest -q -m "not e2e" -rs` then `python3 -m pytest -q -m e2e`. A skipped test is an error (CI fails on any skip).
6. Update `.github/README.md` if a required job or check is added, record findings in `agent.md` §9, then follow the `git-dev-main` skill. After pushing, check the Actions results.
