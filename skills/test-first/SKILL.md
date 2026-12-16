---
name: test-first
description: Write the test before the code (red, green, refactor) and prove the coverage of every change, line and branch.
triggers: test first, TDD, coverage, branch coverage, new feature, bug fix, refactor
---
# Test first, then code

Rule (`agent.md` section 10): **no production code is written before a failing test asks for it.**

1. **Red.** Write the test that states the behavior (new feature, bug, or the behavior a refactor must keep). Run it and watch it fail for the right reason. Commit it with the code, but write and run it first; a test that never failed proves nothing.
   - Bug fix: the test goes to `tests/test_regression.py` (marker `regression`).
   - New zoo module: shape + forward/backward test first (`module-zoo`).
   - Refactor: first pin the current behavior with characterization tests (outputs, JSON, state_dict keys, CLI text) where none exist; they must pass before and after the move.
2. **Green.** Write the smallest code that passes. No behavior without a test that would fail if it were removed.
3. **Refactor.** Clean up with the tests green; run the suite after each step.
4. **Prove the coverage of what you changed.**
   - The floor is 100% of `dlnet/` (`pyproject.toml`, enforced by the CI `coverage` job and by the release gate). A line that only a CUDA GPU or Windows can run is marked `# pragma: no cover - <reason>`; never to hide a missing test.
   - Check branches too, not only lines: `coverage run --branch -m pytest ...; coverage combine; coverage report --show-missing`. A new `if`/`except`/loop must have a test for each way out.
   - Assert behavior (return values, files, exit codes, messages), not just that the line ran. Tests that call code without asserting do not count.
   - Deterministic tests only: no sleeps for timing, no network, no real package-manager or home-directory access (see the fixtures in `tests/conftest.py`). A test that is flaky is a bug.
5. Put the result in the commit message: which test was red first, and the coverage of the touched files.

Checklist before the final mail or push: new/changed behavior has a test that failed before the change; `python scripts/ci_local.py --podman` (default gates) is green; coverage is 100% (lines) with no new uncovered branch in the files you touched.
